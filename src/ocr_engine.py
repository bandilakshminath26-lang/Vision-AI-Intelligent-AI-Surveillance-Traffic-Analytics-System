"""Automatic Number Plate OCR Engine using PaddleOCR (PP-OCRv4 ONNX) + Enhancement."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$")
_HSRP_SERIAL_RE = re.compile(r"^(?:AA|BB|AB)[0-9]{7,}$")
_NOISE_PLATE_TOKENS = {
    "IND",
    "ONI",
    "ONL",
    "SUZUKI",
    "HONDA",
    "HYUNDAI",
    "MARUTI",
    "TATA",
    "TOYOTA",
    "MAHINDRA",
    "HERO",
    "BAJAJ",
    "TVS",
    "ROYAL",
    "ENFIELD",
    "KIA",
    "SKODA",
    "FORD",
    "ASHOK",
    "LEYLAND",
    "EICHER",
    "BHARAT",
}


@dataclass
class OCRResult:
    """Structured OCR recognition result for a cropped license plate."""

    text: str
    raw_text: str
    confidence: float
    status: str  # "OK" | "LOW_CONFIDENCE" | "UNREADABLE" (backward-compatible)
    is_valid_indian_format: bool
    line_count: int = 0
    preprocessing_applied: List[str] = field(default_factory=list)
    enhanced_crop_bgr: Optional[np.ndarray] = None
    recognition_status: str = "Unreadable"  # "Confirmed" | "Uncertain" | "Unreadable"
    blur_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "confidence": round(float(self.confidence), 4),
            "status": self.status,
            "recognition_status": self.recognition_status,
            "blur_score": round(float(self.blur_score), 2),
            "is_valid_indian_format": bool(self.is_valid_indian_format),
            "line_count": int(self.line_count),
            "preprocessing_applied": list(self.preprocessing_applied),
        }


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact edit distance between two character sequences."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(gt: str, pred: str) -> float:
    """Character Error Rate = edit_distance(gt, pred) / max(1, len(gt))."""
    if not gt:
        return 0.0 if not pred else 1.0
    return levenshtein_distance(gt, pred) / float(len(gt))


class NumberPlateOCR:
    """Pretrained PP-OCRv4 recognition engine with Indian plate enhancement & ordering."""

    def __init__(
        self,
        min_confidence: float = 0.45,
        min_chars: int = 4,
        max_chars: int = 12,
        target_min_height: int = 112,
        max_plate_height: int = 200,
        enable_enhancement: bool = True,
        enable_deskew: bool = True,
        fast_mode: bool = True,
        early_exit_conf: float = 0.86,
        use_cls: Optional[bool] = None,
        direct_rec_only: bool = False,
        min_plate_height_px: int = 12,
        min_plate_width_px: int = 24,
        min_blur_variance: float = 6.0,
        intra_op_threads: int = 4,
        det_limit_side_len: int = 384,
        det_limit_type: str = "max",
        single_candidate_only: bool = False,
        backend: str = "rapidocr_ppocrv4",
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.min_chars = int(min_chars)
        self.max_chars = int(max_chars)
        self.target_min_height = int(target_min_height)
        self.max_plate_height = int(max_plate_height)
        self.enable_enhancement = bool(enable_enhancement)
        self.enable_deskew = bool(enable_deskew)
        self.fast_mode = bool(fast_mode)
        self.early_exit_conf = float(early_exit_conf)
        self.use_cls = (not self.fast_mode) if use_cls is None else bool(use_cls)
        self.direct_rec_only = bool(direct_rec_only)
        self.min_plate_height_px = int(min_plate_height_px)
        self.min_plate_width_px = int(min_plate_width_px)
        self.min_blur_variance = float(min_blur_variance)
        self.intra_op_threads = int(intra_op_threads)
        self.det_limit_side_len = int(det_limit_side_len)
        self.det_limit_type = str(det_limit_type)
        self.single_candidate_only = bool(single_candidate_only)
        self.backend = backend
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))

        if backend == "rapidocr_ppocrv4":
            ocr_kwargs = {
                "det_limit_side_len": self.det_limit_side_len,
                "det_limit_type": self.det_limit_type,
                "intra_op_num_threads": self.intra_op_threads,
                "inter_op_num_threads": 1,
            }
            try:
                self._engine = RapidOCR(**ocr_kwargs)
            except TypeError:
                self._engine = RapidOCR()
        elif backend == "paddleocr":
            from paddleocr import PaddleOCR  # Optional native PaddlePaddle backend on Colab

            self._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        else:
            raise ValueError(f"Unsupported OCR backend: {backend}")

    @staticmethod
    def _estimate_skew_angle(gray: np.ndarray) -> float:
        """Estimate gentle skew angle (degrees) via edge/threshold minAreaRect."""
        edges = cv2.Canny(gray, 50, 150)
        ys, xs = np.where(edges > 0)
        if len(xs) < 25:
            return 0.0
        pts = np.column_stack([xs, ys]).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        angle = rect[2]
        if angle < -45:
            angle += 90.0
        elif angle > 45:
            angle -= 90.0
        # Only correct moderate tilts (3..26 deg) so two-line square plates aren't rotated 90 deg
        if 3.0 <= abs(angle) <= 26.0:
            return float(angle)
        return 0.0

    def warmup(self) -> float:
        """Run realistic dummy OCR passes to warm up both DBNet text detector and CRNN recognizer."""
        import time

        t0 = time.perf_counter()
        for shape_hw in ((112, 320), (144, 280)):
            dummy = np.full((shape_hw[0], shape_hw[1], 3), 245, dtype=np.uint8)
            cv2.putText(dummy, "MH12AB1234", (18, 74), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 3, cv2.LINE_AA)
            if self.backend == "rapidocr_ppocrv4":
                self._engine(dummy, use_det=not self.direct_rec_only, use_cls=self.use_cls, use_rec=True)
            else:
                self._engine.ocr(dummy, cls=self.use_cls)
        return (time.perf_counter() - t0) * 1000.0

    def _resize_to_target_range(self, crop_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
        """Scale very tiny plates up (Lanczos4) and huge mega-crops down (AREA)."""
        h = crop_bgr.shape[0]
        if self.target_min_height > 0 and h < self.target_min_height:
            scale = min(4.0, max(1.5, self.target_min_height / float(max(h, 1))))
            resized = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            return resized, f"lanczos_upscale_{scale:.2f}x"
        if self.max_plate_height > 0 and h > self.max_plate_height:
            scale = self.max_plate_height / float(max(h, 1))
            resized = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            return resized, f"area_downscale_{scale:.2f}x"
        return crop_bgr, None

    def preprocess_crop(self, crop_bgr: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Apply scaling, optional deskew, CLAHE, unsharp sharpening, and border padding."""
        steps: List[str] = []
        img, scale_step = self._resize_to_target_range(crop_bgr)
        if scale_step:
            steps.append(scale_step)

        # 2. Gentle deskew / tilt correction when plate is visibly angled
        if self.enable_deskew:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            angle = self._estimate_skew_angle(gray)
            if abs(angle) >= 3.0:
                ch, cw = img.shape[:2]
                mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
                img = cv2.warpAffine(
                    img, mat, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                steps.append(f"deskew_{angle:+.1f}deg")

        # 3. Illumination normalization via LAB CLAHE + unsharp masking
        if self.enable_enhancement:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = self._clahe.apply(l_ch)
            img = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
            steps.append("lab_clahe")

            blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.1)
            img = cv2.addWeighted(img, 1.35, blurred, -0.35, 0)
            steps.append("unsharp_mask")

        # 4. Clean margin border so DBNet text detector captures outer boundary glyphs
        img = cv2.copyMakeBorder(img, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
        steps.append("replicate_border_18px")
        return img, steps

    @staticmethod
    def _clean_plate_text(text: str) -> str:
        """Normalize raw OCR output to uppercase [A-Z0-9] and strip fused HSRP 'IND' mark."""
        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
        if cleaned.startswith("IND") and len(cleaned) >= 11 and cleaned[3:5].isalpha() and cleaned[5:7].isdigit():
            cleaned = cleaned[3:]
        return cleaned

    def _extract_best_from_tokens(self, tokens: List[str]) -> str:
        """Choose the strongest Indian registration span from space-separated OCR tokens."""
        if not tokens:
            return ""
        if len(tokens) == 1:
            return self._clean_plate_text(tokens[0])

        best_cand = self._clean_plate_text("".join(tokens))
        best_score = -9.0
        n = len(tokens)
        spans: List[str] = []
        for i in range(n):
            for j in range(i + 1, min(n, i + 4) + 1):
                spans.append("".join(tokens[i:j]))
        full_join = "".join(tokens)
        if full_join not in spans:
            spans.append(full_join)

        for raw_cand in spans:
            cand = self._clean_plate_text(raw_cand)
            if not cand:
                continue
            valid_fmt = bool(INDIAN_PLATE_REGEX.match(cand))
            in_len = self.min_chars <= len(cand) <= self.max_chars
            ideal_len = 8 <= len(cand) <= 10
            score = (
                (2.0 if valid_fmt else 0.0)
                + (0.5 if in_len else -1.5)
                + (0.25 if ideal_len else 0.0)
                + 0.01 * min(len(cand), 10)
            )
            if score > best_score:
                best_score = score
                best_cand = cand
        return best_cand

    @staticmethod
    def _is_non_plate_token(cleaned: str) -> bool:
        return (not cleaned) or (cleaned in _NOISE_PLATE_TOKENS) or bool(_HSRP_SERIAL_RE.match(cleaned))

    @staticmethod
    def _sort_and_merge_boxes(boxes_and_texts: List[Tuple[np.ndarray, str, float]]) -> Tuple[str, float, int]:
        """Sort detected OCR spans top-to-bottom (row-grouped) then left-to-right."""
        if not boxes_and_texts:
            return "", 0.0, 0

        items = []
        fallback_items = []
        heights = []
        for poly, txt, conf in boxes_and_texts:
            cleaned = re.sub(r"[^A-Z0-9]", "", txt.upper())
            if not cleaned:
                continue
            pts = np.asarray(poly, dtype=np.float32)
            yc = float(np.mean(pts[:, 1]))
            xc = float(np.mean(pts[:, 0]))
            bh = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            heights.append(max(bh, 1.0))
            entry = (yc, xc, cleaned, float(conf))
            fallback_items.append(entry)
            if len(boxes_and_texts) > 1 and NumberPlateOCR._is_non_plate_token(cleaned):
                continue
            items.append(entry)

        if not items:
            items = fallback_items
        if not items:
            return "", 0.0, 0

        med_h = float(np.median(heights)) if heights else 20.0
        row_tol = 0.48 * med_h

        items.sort(key=lambda x: x[0])  # sort by y_center
        rows: List[List[Tuple[float, float, str, float]]] = []
        for item in items:
            if not rows or abs(item[0] - np.mean([r[0] for r in rows[-1]])) > row_tol:
                rows.append([item])
            else:
                rows[-1].append(item)

        ordered_tokens: List[str] = []
        confs: List[float] = []
        for row in rows:
            row.sort(key=lambda x: x[1])  # left-to-right within row
            for _, _, tok, c in row:
                ordered_tokens.append(tok)
                confs.append(c)

        merged_raw = " ".join(ordered_tokens)
        mean_conf = float(np.mean(confs)) if confs else 0.0
        return merged_raw, mean_conf, len(rows)

    def _run_rapidocr_candidate(self, img_bgr: np.ndarray) -> Tuple[str, float, int]:
        """Run RapidOCR det+rec (or direct rec) with fallback to direct CTC recognition."""
        if not self.direct_rec_only:
            res, _ = self._engine(img_bgr, use_det=True, use_cls=self.use_cls, use_rec=True)
            if res:
                parsed = [(np.asarray(r[0]), str(r[1]), float(r[2])) for r in res]
                raw_text, conf, n_rows = self._sort_and_merge_boxes(parsed)
                if self._clean_plate_text(raw_text):
                    return raw_text, conf, n_rows

        # Direct recognition on tight cropped plate (or fallback when DBNet returns empty)
        res_rec, _ = self._engine(img_bgr, use_det=False, use_cls=self.use_cls, use_rec=True)
        if res_rec:
            texts = []
            confs = []
            for r in res_rec:
                txt = str(r[0]) if len(r) == 2 else str(r[1])
                c = float(r[1]) if len(r) == 2 else float(r[2])
                cleaned = re.sub(r"[^A-Z0-9]", "", txt.upper())
                if cleaned and (len(res_rec) == 1 or not self._is_non_plate_token(cleaned)):
                    texts.append(cleaned)
                    confs.append(c)
            if texts:
                return " ".join(texts), float(np.mean(confs)), 1

        return "", 0.0, 0

    def _run_paddleocr_candidate(self, img_bgr: np.ndarray) -> Tuple[str, float, int]:
        res = self._engine.ocr(img_bgr, cls=self.use_cls)
        if res and res[0]:
            parsed = [(np.asarray(r[0]), str(r[1][0]), float(r[1][1])) for r in res[0]]
            return self._sort_and_merge_boxes(parsed)
        return "", 0.0, 0

    @staticmethod
    def classify_recognition_status(
        status: str,
        is_valid_indian_format: bool,
        confidence: float,
        clean_text: str,
    ) -> str:
        """Map internal OCR result onto Phase 5 taxonomy: Confirmed / Uncertain / Unreadable."""
        if not clean_text or status == "UNREADABLE":
            return "Unreadable"
        if status == "OK" and is_valid_indian_format and len(clean_text) >= 7 and confidence >= 0.70:
            return "Confirmed"
        return "Uncertain"

    def recognize(self, crop_bgr: np.ndarray) -> OCRResult:
        """Recognize text on a cropped number plate image without fabricating uncertain text."""
        if (
            crop_bgr is None
            or crop_bgr.size == 0
            or crop_bgr.shape[0] < self.min_plate_height_px
            or crop_bgr.shape[1] < self.min_plate_width_px
        ):
            return OCRResult(
                text="",
                raw_text="",
                confidence=0.0,
                status="UNREADABLE",
                recognition_status="Unreadable",
                blur_score=0.0,
                is_valid_indian_format=False,
                line_count=0,
                preprocessing_applied=["skipped_too_small"],
            )

        gray_q = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray_q, cv2.CV_64F).var())
        if self.fast_mode and self.min_blur_variance > 0 and blur_score < self.min_blur_variance:
            return OCRResult(
                text="",
                raw_text="",
                confidence=0.0,
                status="UNREADABLE",
                recognition_status="Unreadable",
                blur_score=blur_score,
                is_valid_indian_format=False,
                line_count=0,
                preprocessing_applied=["skipped_severely_blurry"],
            )

        if self.enable_enhancement:
            proc_img, steps = self.preprocess_crop(crop_bgr)
            if self.single_candidate_only:
                candidates = [("enhanced", proc_img, steps)]
            else:
                plain_up, plain_scale = self._resize_to_target_range(crop_bgr)
                plain_up = cv2.copyMakeBorder(plain_up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
                plain_steps = ([plain_scale] if plain_scale else []) + ["border_18px"]
                candidates = [("enhanced", proc_img, steps), ("upscaled_plain", plain_up, plain_steps)]
        else:
            raw_scaled, raw_step = self._resize_to_target_range(crop_bgr)
            candidates = [("raw", raw_scaled, [raw_step] if raw_step else ["raw_no_enhancement"])]
            proc_img = raw_scaled

        runner = self._run_rapidocr_candidate if self.backend == "rapidocr_ppocrv4" else self._run_paddleocr_candidate

        best_score = -1.0
        best_tuple = ("", "", 0.0, 0, ["none"])
        for cand_idx, (_, cand_img, cand_steps) in enumerate(candidates):
            raw_txt, conf, n_rows = runner(cand_img)
            tokens = [t for t in raw_txt.split() if t]
            clean_txt = self._extract_best_from_tokens(tokens) if tokens else self._clean_plate_text(raw_txt)
            if not clean_txt:
                continue
            valid_fmt = bool(INDIAN_PLATE_REGEX.match(clean_txt))
            score = conf + (0.12 if valid_fmt else 0.0) + (0.04 if self.min_chars <= len(clean_txt) <= self.max_chars else -0.2)
            if score > best_score:
                best_score = score
                best_tuple = (clean_txt, raw_txt, conf, n_rows, cand_steps)
            if self.fast_mode:
                # Early exit on confident valid plate, or skip duplicate 2nd DBNet pass once a readable token exists with decent conf
                if valid_fmt and conf >= self.early_exit_conf and self.min_chars <= len(clean_txt) <= self.max_chars:
                    break
                if cand_idx == 0 and valid_fmt and conf >= 0.72 and self.min_chars <= len(clean_txt) <= self.max_chars:
                    break

        clean_txt, raw_txt, conf, n_rows, used_steps = best_tuple
        if not clean_txt or len(clean_txt) < self.min_chars or len(clean_txt) > self.max_chars:
            return OCRResult(
                text="",
                raw_text=raw_txt,
                confidence=0.0 if not clean_txt else conf,
                status="UNREADABLE",
                recognition_status="Unreadable",
                blur_score=blur_score,
                is_valid_indian_format=False,
                line_count=n_rows,
                preprocessing_applied=used_steps,
                enhanced_crop_bgr=proc_img,
            )

        valid_fmt = bool(INDIAN_PLATE_REGEX.match(clean_txt))
        if conf < self.min_confidence:
            return OCRResult(
                text="",
                raw_text=raw_txt,
                confidence=conf,
                status="LOW_CONFIDENCE",
                recognition_status="Uncertain",
                blur_score=blur_score,
                is_valid_indian_format=valid_fmt,
                line_count=n_rows,
                preprocessing_applied=used_steps,
                enhanced_crop_bgr=proc_img,
            )

        rec_status = self.classify_recognition_status("OK", valid_fmt, conf, clean_txt)
        return OCRResult(
            text=clean_txt,
            raw_text=raw_txt,
            confidence=conf,
            status="OK",
            recognition_status=rec_status,
            blur_score=blur_score,
            is_valid_indian_format=valid_fmt,
            line_count=n_rows,
            preprocessing_applied=used_steps,
            enhanced_crop_bgr=proc_img,
        )

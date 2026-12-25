"""Automatic Number Plate OCR Engine using PaddleOCR (PP-OCRv4 ONNX) on OpenVINO / ORT + Validation."""

from __future__ import annotations

import logging
import re
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rapidocr_onnxruntime
from rapidocr_onnxruntime import RapidOCR


LOGGER = logging.getLogger(__name__)
_GAMMA_072_LUT = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)

INDIAN_STATE_CODES = frozenset({
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TN", "TR", "TS", "UA", "UK", "UP", "WB",
})
INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$")
INDIAN_STRICT_STANDARD_REGEX = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$")
BH_PLATE_REGEX = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")
_HSRP_SERIAL_RE = re.compile(r"^(?:AA|BB|AB)[0-9]{7,}$")
_DIGIT_FROM_ALPHA = {"O": "0", "Q": "0", "I": "1", "Z": "2", "S": "5", "B": "8"}
_ALPHA_FROM_DIGIT = {"0": "D", "1": "L", "2": "Z", "5": "S", "6": "G", "8": "B"}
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
    "AMTS",
    "BMTC",
    "BEST",
    "DTC",
    "KSRTC",
    "MSRTC",
    "TSRTC",
    "APSRTC",
    "TNSTC",
    "POLICE",
    "GOVT",
    "TAXI",
    "STOP",
}


def has_valid_indian_prefix(text: str) -> bool:
    """Return True if plate starts with an official Indian RTO state/UT code or BH series."""
    if not text or len(text) < 4:
        return False
    if BH_PLATE_REGEX.match(text):
        return True
    return text[:2] in INDIAN_STATE_CODES and bool(INDIAN_PLATE_REGEX.match(text))


def is_valid_indian_plate(text: str) -> bool:
    """Check whether normalized uppercase alphanumeric text matches Indian standard or BH series."""
    if not text:
        return False
    return bool(INDIAN_PLATE_REGEX.match(text) or BH_PLATE_REGEX.match(text))


def validate_and_repair_indian_plate(raw_clean: str) -> Tuple[str, bool, bool, str]:
    """Validate Indian registration text and apply strict positional confusion repair only when justified.

    Never alters `raw_clean` in place. Returns:
        (validated_text, is_valid_format, syntax_repaired, validation_reason)
    """
    if not raw_clean:
        return "", False, False, "empty"

    if BH_PLATE_REGEX.match(raw_clean):
        return raw_clean, True, False, "valid_bh_series"

    if INDIAN_STRICT_STANDARD_REGEX.match(raw_clean) and raw_clean[:2] in INDIAN_STATE_CODES:
        return raw_clean, True, False, "valid_standard_indian"

    # Attempt strict BH-series positional digit normalization (NN BH NNNN L{1,2})
    if len(raw_clean) in (9, 10) and raw_clean[2:4] == "BH" and raw_clean[-1].isalpha():
        yr_raw = raw_clean[:2]
        yr_fix = "".join(_DIGIT_FROM_ALPHA.get(c, c) for c in yr_raw)
        num_raw = raw_clean[4:8]
        num_fix = "".join(_DIGIT_FROM_ALPHA.get(c, c) for c in num_raw)
        sfx_raw = raw_clean[8:]
        sfx_fix = "".join(_ALPHA_FROM_DIGIT.get(c, c) for c in sfx_raw)
        cand_bh = f"{yr_fix}BH{num_fix}{sfx_fix}"
        if BH_PLATE_REGEX.match(cand_bh) and cand_bh != raw_clean:
            return cand_bh, True, True, "positional_bh_repair"

    # Positional state-plate syntax repair (SS DD L{1,2} NNNN): only if state prefix is already official!
    if len(raw_clean) in (9, 10) and raw_clean[:2] in INDIAN_STATE_CODES:
        st = raw_clean[:2]
        rto = "".join(_DIGIT_FROM_ALPHA.get(c, c) for c in raw_clean[2:4])
        series = "".join(_ALPHA_FROM_DIGIT.get(c, c) for c in raw_clean[4:-4])
        tail = "".join(_DIGIT_FROM_ALPHA.get(c, c) for c in raw_clean[-4:])
        cand = f"{st}{rto}{series}{tail}"
        if INDIAN_STRICT_STANDARD_REGEX.match(cand) and cand != raw_clean:
            return cand, True, True, "positional_standard_repair"

    if INDIAN_PLATE_REGEX.match(raw_clean):
        reason = "valid_indian_regex_official_state" if raw_clean[:2] in INDIAN_STATE_CODES else "valid_indian_regex_generic"
        return raw_clean, True, False, reason

    return raw_clean, False, False, "non_standard_format"


class _BoundedDetPreProcess:
    """Wrapper around RapidOCR DetPreProcess that honors det_limit_side_len when limit_type == 'max'.

    In rapidocr-onnxruntime 1.4.4, TextDetector.get_preprocess() ignores configured limit_side_len
    whenever limit_type == 'max' and forces 960/1500/2000px caps, causing wide plates to overflow
    OpenVINO static GPU buckets into silent CPU fallbacks. When preserve_aspect=True (active with
    compiled OpenVINO static buckets), downscaling preserves the exact aspect ratio and lets
    _OpenVINOOCRSessAdapter zero-pad into mod-32 GPU buckets and crop output back cleanly.
    """

    def __init__(
        self,
        inner_op: Any,
        max_side: int,
        preserve_aspect: bool = False,
    ) -> None:
        self.inner = inner_op
        self.preserve_aspect = bool(preserve_aspect)
        self.max_side = max(32, int(max_side)) if self.preserve_aspect else max(32, (int(max_side) // 32) * 32)
        self._tls = threading.local()

        # Precompute direct float32 normalization LUT / coefficients (avoids float64 promotion in DetPreProcess.normalize)
        mean_arr = np.asarray(getattr(inner_op, "mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(1, 1, 3)
        std_arr = np.asarray(getattr(inner_op, "std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(1, 1, 3)
        scale_f32 = np.float32(getattr(inner_op, "scale", 1.0 / 255.0))
        self._alpha_f32 = (scale_f32 / std_arr).astype(np.float32)
        self._beta_f32 = (-mean_arr / std_arr).astype(np.float32)
        self._uniform_ch = bool(np.allclose(mean_arr, mean_arr[0, 0, 0]) and np.allclose(std_arr, std_arr[0, 0, 0]))
        self._norm_lut_f32 = ((np.arange(256, dtype=np.float32) * scale_f32 - mean_arr[0, 0, 0]) / std_arr[0, 0, 0]).astype(np.float32)

    @property
    def last_input_hw(self) -> Optional[Tuple[int, int]]:
        return getattr(self._tls, "last_input_hw", None)

    @last_input_hw.setter
    def last_input_hw(self, val: Optional[Tuple[int, int]]) -> None:
        self._tls.last_input_hw = val

    @property
    def last_output_hw(self) -> Optional[Tuple[int, int]]:
        return getattr(self._tls, "last_output_hw", None)

    @last_output_hw.setter
    def last_output_hw(self, val: Optional[Tuple[int, int]]) -> None:
        self._tls.last_output_hw = val

    @property
    def last_aspect_distortion_pct(self) -> float:
        return float(getattr(self._tls, "last_aspect_distortion_pct", 0.0))

    @last_aspect_distortion_pct.setter
    def last_aspect_distortion_pct(self, val: float) -> None:
        self._tls.last_aspect_distortion_pct = float(val)

    def __call__(self, img: np.ndarray) -> Optional[np.ndarray]:
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            return None
        self.last_input_hw = (int(h), int(w))

        if self.preserve_aspect:
            if max(h, w) > self.max_side:
                ratio = float(self.max_side) / float(max(h, w))
                rh = min(self.max_side, max(16, int(round(h * ratio))))
                rw = min(self.max_side, max(16, int(round(w * ratio))))
                resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
            elif h < 16 or w < 16:
                rh = min(self.max_side, max(16, int(h)))
                rw = min(self.max_side, max(16, int(w)))
                resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
            else:
                rh, rw = int(h), int(w)
                resized = img
        else:
            if max(h, w) > self.max_side:
                ratio = float(self.max_side) / float(max(h, w))
                interp = cv2.INTER_AREA
            else:
                ratio = 1.0
                interp = cv2.INTER_LINEAR
            rh = min(self.max_side, max(32, int(round((h * ratio) / 32.0) * 32)))
            rw = min(self.max_side, max(32, int(round((w * ratio) / 32.0) * 32)))
            resized = cv2.resize(img, (rw, rh), interpolation=interp)

        in_ar = float(w) / float(max(1, h))
        out_ar = float(rw) / float(max(1, rh))
        self.last_output_hw = (int(rh), int(rw))
        self.last_aspect_distortion_pct = round(abs(out_ar - in_ar) / max(1e-6, in_ar) * 100.0, 3)

        if resized.dtype == np.uint8 and self._uniform_ch:
            normed = self._norm_lut_f32[resized]
        else:
            normed = resized.astype(np.float32)
            normed *= self._alpha_f32
            normed += self._beta_f32
        trans = normed.transpose((2, 0, 1))
        return np.ascontiguousarray(trans[np.newaxis, ...], dtype=np.float32)


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _skip_proto_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _read_onnx_metadata_props(onnx_path: Path) -> Dict[str, str]:
    """Read ONNX ModelProto.metadata_props (field 14) without importing or initializing ORT."""
    data = Path(onnx_path).read_bytes()
    props: Dict[str, str] = {}
    pos = 0
    n = len(data)
    while pos < n:
        tag, pos = _read_varint(data, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 14 and wire_type == 2:
            entry_len, pos = _read_varint(data, pos)
            end = pos + entry_len
            k = ""
            v = ""
            ep = pos
            while ep < end:
                etag, ep = _read_varint(data, ep)
                efield = etag >> 3
                ewire = etag & 0x07
                if efield in (1, 2) and ewire == 2:
                    slen, ep = _read_varint(data, ep)
                    sval = data[ep : ep + slen].decode("utf-8")
                    ep += slen
                    if efield == 1:
                        k = sval
                    else:
                        v = sval
                else:
                    ep = _skip_proto_field(data, ep, ewire)
            props[k] = v
            pos = end
        else:
            pos = _skip_proto_field(data, pos, wire_type)
    return props


def _extract_onnx_character_list(
    onnx_path: Path,
    ov_model: Optional[Any] = None,
    key: str = "character",
) -> Optional[List[str]]:
    """Extract PP-OCR character dictionary from OpenVINO model metadata or ONNX metadata_props without ORT."""
    if ov_model is not None:
        try:
            rt_info = ov_model.get_rt_info()
            if "framework" in rt_info:
                fw_info = rt_info["framework"]
                if key in fw_info:
                    raw = fw_info[key]
                    val = getattr(raw, "value", raw)
                    if hasattr(val, "astype"):
                        val = val.astype(str)
                    raw_str = str(val)
                    if raw_str:
                        return raw_str.splitlines()
        except Exception:
            pass
    try:
        meta_props = _read_onnx_metadata_props(onnx_path)
        if key in meta_props:
            return meta_props[key].splitlines()
    except Exception:
        pass
    return None


class _OpenVINOOCRSessAdapter:
    """Thread-safe OpenVINO execution wrapper matching RapidOCR's session call interface."""

    def __init__(
        self,
        onnx_path: Path,
        device: str = "CPU",
        precision_hint: str = "f16",
        static_buckets: Optional[List[Tuple[int, ...]]] = None,
        is_rec: bool = False,
        cache_dir: Optional[Path] = None,
        core: Optional[Any] = None,
        allow_cpu_fallback: bool = True,
        extract_char_dict: bool = False,
    ) -> None:
        self._closed = False
        self._infer_lock = threading.RLock()
        self._tls = threading.local()
        self._reqs: Dict[Any, Any] = {}
        self._cpu_fb_req = None
        self.core = None
        self.onnx_path = Path(onnx_path)
        self.device = str(device).upper()
        self.is_rec = is_rec
        self.static_buckets = list(static_buckets or [])
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.exec_devices: List[str] = []
        self.active_precision: str = "float32"
        self.rec_character_list: Optional[List[str]] = None

        # Per-call & cumulative execution telemetry (never mask CPU fallbacks as GPU)
        self._warmup_mode: bool = False
        self.warmup_calls: int = 0
        self.gpu_bucket_calls: int = 0
        self.cpu_fallback_calls: int = 0
        self.ov_cpu_calls: int = 0
        self.failed_calls: int = 0
        self.rec_slice_calls: int = 0
        self.last_call_backend: str = "uninitialized"
        self.last_call_device: str = self.device
        self.last_bucket_shape: Optional[Tuple[int, ...]] = None
        self.last_input_shape: Optional[Tuple[int, ...]] = None
        self.bucket_call_counts: Dict[str, int] = {}
        self.warmup_bucket_call_counts: Dict[str, int] = {}
        self.rec_slice_bucket_counts: Dict[str, int] = {}
        self.warmup_rec_slice_bucket_counts: Dict[str, int] = {}
        self.rejected_shapes: List[Dict[str, Any]] = []
        self.last_rejection_reason: Optional[str] = None

        import openvino as ov

        self.core = core if core is not None else ov.Core()

        if cache_dir is not None and self.device.startswith("GPU"):
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.core.set_property({"CACHE_DIR": str(cache_dir)})

        cfg: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if self.device.startswith("GPU"):
            cfg["INFERENCE_PRECISION_HINT"] = precision_hint

        if not self.static_buckets:
            model = self.core.read_model(str(onnx_path))
            if (self.is_rec or extract_char_dict) and self.rec_character_list is None:
                self.rec_character_list = _extract_onnx_character_list(self.onnx_path, ov_model=model)
            compiled = self.core.compile_model(model, self.device, cfg)
            self._reqs["dynamic"] = compiled.create_infer_request()
            self.exec_devices = [str(d) for d in np.atleast_1d(compiled.get_property("EXECUTION_DEVICES"))]
            try:
                self.active_precision = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
            except Exception:
                pass
        else:
            for sh in self.static_buckets:
                model = self.core.read_model(str(onnx_path))
                if (self.is_rec or extract_char_dict) and self.rec_character_list is None:
                    self.rec_character_list = _extract_onnx_character_list(self.onnx_path, ov_model=model)
                model.reshape({model.inputs[0].any_name: list(sh)})
                compiled = self.core.compile_model(model, self.device, cfg)
                self._reqs[tuple(sh)] = compiled.create_infer_request()
                devs = [str(d) for d in np.atleast_1d(compiled.get_property("EXECUTION_DEVICES"))]
                for d in devs:
                    if d not in self.exec_devices:
                        self.exec_devices.append(d)
                try:
                    self.active_precision = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
                except Exception:
                    pass
            # Lazy CPU fallback compiled only if an unexpected non-bucketed shape arrives at runtime
            self._cpu_fb_req = None

    def have_key(self, key: str = "character") -> bool:
        if key == "character":
            return bool(self.rec_character_list)
        try:
            return key in _read_onnx_metadata_props(self.onnx_path)
        except Exception:
            return False

    def get_character_list(self, key: str = "character") -> List[str]:
        if key == "character" and self.rec_character_list:
            return list(self.rec_character_list)
        chars = _extract_onnx_character_list(self.onnx_path, ov_model=None, key=key)
        if not chars:
            raise KeyError(f"Character metadata key '{key}' not found in {self.onnx_path}")
        return chars

    def set_warmup_mode(self, enabled: bool) -> None:
        with self._infer_lock:
            self._warmup_mode = bool(enabled)

    def _record_bucket_hit(self, bucket: Tuple[int, ...]) -> None:
        key = "x".join(str(v) for v in bucket)
        target_map = self.warmup_bucket_call_counts if self._warmup_mode else self.bucket_call_counts
        target_map[key] = target_map.get(key, 0) + 1

    def _record_slice_bucket_hit(self, bucket: Tuple[int, ...]) -> None:
        key = "x".join(str(v) for v in bucket)
        if self._warmup_mode:
            self.warmup_rec_slice_bucket_counts[key] = self.warmup_rec_slice_bucket_counts.get(key, 0) + 1
        else:
            self.rec_slice_bucket_counts[key] = self.rec_slice_bucket_counts.get(key, 0) + 1
            self.rec_slice_calls += 1

    def _record_rejected_shape(self, shape: Tuple[int, ...], reason: str) -> None:
        self.last_rejection_reason = reason
        if len(self.rejected_shapes) >= 50:
            self.rejected_shapes.pop(0)
        self.rejected_shapes.append({
            "input_shape": list(shape),
            "static_buckets": [list(b) for b in self.static_buckets],
            "reason": reason,
        })

    def _get_cpu_fallback_req(self):
        if self._cpu_fb_req is None:
            fb_model = self.core.read_model(str(self.onnx_path))
            self._cpu_fb_req = self.core.compile_model(
                fb_model, "CPU", {"PERFORMANCE_HINT": "LATENCY"}
            ).create_infer_request()
        return self._cpu_fb_req

    @property
    def is_running_on_gpu(self) -> bool:
        return any(d.upper().startswith("GPU") for d in self.exec_devices)

    def _prec_tag(self) -> str:
        return "FP16" if "16" in self.active_precision.lower() else "FP32"

    def _gpu_dev_label(self, bucket: Optional[Tuple[int, ...]] = None) -> str:
        devs = ",".join(self.exec_devices) if self.exec_devices else self.device
        btxt = f" bucket={'x'.join(str(v) for v in bucket[2:])}" if bucket else ""
        return f"OpenVINO {devs} {self._prec_tag()}{btxt}"

    @property
    def is_closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Deterministically release owned OpenVINO InferRequests and Core references."""
        with self._infer_lock:
            if self._closed:
                return
            self._closed = True
            self._reqs.clear()
            self._cpu_fb_req = None
            self.core = None

    def get_thread_counters(self) -> Tuple[int, int, int, int]:
        """Return calling thread's cumulative (gpu, cpu_fallback, ov_cpu, failed) adapter calls."""
        return (
            int(getattr(self._tls, "gpu_bucket_calls", 0)),
            int(getattr(self._tls, "cpu_fallback_calls", 0)),
            int(getattr(self._tls, "ov_cpu_calls", 0)),
            int(getattr(self._tls, "failed_calls", 0)),
        )

    def get_thread_last_shapes(self) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]:
        """Return calling thread's last (input_shape, bucket_shape)."""
        return (
            getattr(self._tls, "last_input_shape", self.last_input_shape),
            getattr(self._tls, "last_bucket_shape", self.last_bucket_shape),
        )

    def _bump_thread_stat(self, field: str, input_shape: Tuple[int, ...], bucket_shape: Optional[Tuple[int, ...]]) -> None:
        setattr(self._tls, field, int(getattr(self._tls, field, 0)) + 1)
        self._tls.last_input_shape = input_shape
        self._tls.last_bucket_shape = bucket_shape

    def __call__(self, x: np.ndarray) -> List[np.ndarray]:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        with self._infer_lock:
            if self._closed:
                raise RuntimeError("Cannot run OpenVINO OCR inference on a closed session adapter.")
            cur_input_shape = tuple(int(v) for v in arr.shape)
            self.last_input_shape = cur_input_shape
            self._tls.last_input_shape = cur_input_shape
            try:
                if not self.static_buckets:
                    out = next(iter(self._reqs["dynamic"].infer({0: arr}).values()))
                    if self._warmup_mode:
                        self.warmup_calls += 1
                    elif self.is_running_on_gpu:
                        self.gpu_bucket_calls += 1
                        self._bump_thread_stat("gpu_bucket_calls", cur_input_shape, None)
                    else:
                        self.ov_cpu_calls += 1
                        self._bump_thread_stat("ov_cpu_calls", cur_input_shape, None)
                    if self.is_running_on_gpu:
                        self.last_call_backend = "openvino_gpu"
                        self.last_call_device = self._gpu_dev_label()
                    else:
                        self.last_call_backend = "openvino_cpu"
                        self.last_call_device = "OpenVINO CPU"
                    self.last_bucket_shape = None
                    return [np.asarray(out)]

                n, _, h, w = arr.shape
                if self.is_rec:
                    outs = []
                    t_lens = []
                    used_fb = False
                    used_gpu = False
                    last_bkt: Optional[Tuple[int, ...]] = None
                    for i in range(n):
                        sub = arr[i : i + 1]
                        chosen = next((tuple(sh) for sh in self.static_buckets if sh[2] == h and sh[3] >= w), None)
                        if chosen is not None:
                            pad = np.zeros(chosen, dtype=np.float32)
                            pad[:, :, :h, :w] = sub
                            out = np.asarray(next(iter(self._reqs[chosen].infer({0: pad}).values())))
                            t_slice = max(1, int(round(out.shape[1] * (w / float(chosen[3])))))
                            outs.append(out[:, :t_slice, :])
                            t_lens.append(t_slice)
                            last_bkt = chosen
                            self._record_slice_bucket_hit(chosen)
                            if self.is_running_on_gpu:
                                used_gpu = True
                        elif self.device.startswith("GPU") and self.allow_cpu_fallback:
                            self._record_rejected_shape(sub.shape, "off_bucket_rec_cpu_fallback")
                            out = np.asarray(next(iter(self._get_cpu_fallback_req().infer({0: sub}).values())))
                            outs.append(out)
                            t_lens.append(out.shape[1])
                            used_fb = True
                        else:
                            reason = f"Unsupported CRNN input shape {tuple(int(v) for v in sub.shape)} outside static buckets {self.static_buckets} under strict GPU mode"
                            self._record_rejected_shape(sub.shape, reason)
                            raise ValueError(reason)
                    if not used_fb and last_bkt is not None:
                        self._record_bucket_hit(last_bkt)
                    if used_fb:
                        if self._warmup_mode:
                            self.warmup_calls += 1
                        else:
                            self.cpu_fallback_calls += 1
                            self._bump_thread_stat("cpu_fallback_calls", cur_input_shape, None)
                        self.last_call_backend = "openvino_cpu_fallback"
                        self.last_call_device = f"OpenVINO CPU (off-bucket fallback {self.last_input_shape})"
                        self.last_bucket_shape = None
                    elif used_gpu:
                        if self._warmup_mode:
                            self.warmup_calls += 1
                        else:
                            self.gpu_bucket_calls += 1
                            self._bump_thread_stat("gpu_bucket_calls", cur_input_shape, last_bkt)
                        self.last_call_backend = "openvino_gpu"
                        self.last_call_device = self._gpu_dev_label(last_bkt)
                        self.last_bucket_shape = last_bkt
                    else:
                        if self._warmup_mode:
                            self.warmup_calls += 1
                        else:
                            self.ov_cpu_calls += 1
                            self._bump_thread_stat("ov_cpu_calls", cur_input_shape, last_bkt)
                        self.last_call_backend = "openvino_cpu"
                        self.last_call_device = "OpenVINO CPU"
                        self.last_bucket_shape = last_bkt
                    if len(outs) == 1:
                        return [outs[0]]
                    max_t = max(t_lens)
                    padded = [np.pad(o, ((0, 0), (0, max_t - o.shape[1]), (0, 0))) if o.shape[1] < max_t else o for o in outs]
                    return [np.concatenate(padded, axis=0)]

                chosen = next((tuple(sh) for sh in self.static_buckets if sh[2] >= h and sh[3] >= w), None)
                if chosen is not None and n == 1:
                    pad = np.zeros(chosen, dtype=np.float32)
                    pad[:, :, :h, :w] = arr
                    out = np.asarray(next(iter(self._reqs[chosen].infer({0: pad}).values())))
                    self._record_bucket_hit(chosen)
                    if self.is_running_on_gpu:
                        if self._warmup_mode:
                            self.warmup_calls += 1
                        else:
                            self.gpu_bucket_calls += 1
                            self._bump_thread_stat("gpu_bucket_calls", cur_input_shape, chosen)
                        self.last_call_backend = "openvino_gpu"
                        self.last_call_device = self._gpu_dev_label(chosen)
                    else:
                        if self._warmup_mode:
                            self.warmup_calls += 1
                        else:
                            self.ov_cpu_calls += 1
                            self._bump_thread_stat("ov_cpu_calls", cur_input_shape, chosen)
                        self.last_call_backend = "openvino_cpu"
                        self.last_call_device = "OpenVINO CPU"
                    self.last_bucket_shape = chosen
                    return [out[:, :, :h, :w]]
                if self.device.startswith("GPU") and self.allow_cpu_fallback:
                    self._record_rejected_shape(arr.shape, "off_bucket_det_cpu_fallback")
                    if h % 32 != 0 or w % 32 != 0:
                        mh = max(32, ((h + 31) // 32) * 32)
                        mw = max(32, ((w + 31) // 32) * 32)
                        fb_in = np.zeros((n, arr.shape[1], mh, mw), dtype=np.float32)
                        fb_in[:, :, :h, :w] = arr
                        out = np.asarray(next(iter(self._get_cpu_fallback_req().infer({0: fb_in}).values())))[:, :, :h, :w]
                    else:
                        out = np.asarray(next(iter(self._get_cpu_fallback_req().infer({0: arr}).values())))
                    if self._warmup_mode:
                        self.warmup_calls += 1
                    else:
                        self.cpu_fallback_calls += 1
                        self._bump_thread_stat("cpu_fallback_calls", cur_input_shape, None)
                    self.last_call_backend = "openvino_cpu_fallback"
                    self.last_call_device = f"OpenVINO CPU (off-bucket fallback {self.last_input_shape})"
                    self.last_bucket_shape = None
                    return [out]
                reason = f"Unsupported DBNet input shape {tuple(int(v) for v in arr.shape)} outside static buckets {self.static_buckets} under strict GPU mode"
                self._record_rejected_shape(arr.shape, reason)
                raise ValueError(reason)
            except Exception:
                self.failed_calls += 1
                self._bump_thread_stat("failed_calls", cur_input_shape, None)
                self.last_call_backend = "failed"
                self.last_call_device = "FAILED"
                self.last_bucket_shape = None
                raise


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
    normalized_text: str = ""
    syntax_repaired: bool = False
    validation_reason: str = ""
    retry_count: int = 0
    execution_backend: str = "unknown"
    execution_device: str = ""
    det_backend: str = ""
    rec_backend: str = ""
    used_cpu_fallback: bool = False
    preprocessing_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "confidence": round(float(self.confidence), 4),
            "status": self.status,
            "recognition_status": self.recognition_status,
            "blur_score": round(float(self.blur_score), 2),
            "is_valid_indian_format": bool(self.is_valid_indian_format),
            "syntax_repaired": bool(self.syntax_repaired),
            "validation_reason": self.validation_reason,
            "line_count": int(self.line_count),
            "retry_count": int(self.retry_count),
            "execution_backend": self.execution_backend,
            "execution_device": self.execution_device,
            "det_backend": self.det_backend,
            "rec_backend": self.rec_backend,
            "used_cpu_fallback": bool(self.used_cpu_fallback),
            "preprocessing_applied": list(self.preprocessing_applied),
            "preprocessing_metadata": dict(self.preprocessing_metadata),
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
        intra_op_threads: int = 2,
        det_limit_side_len: int = 416,
        det_limit_type: str = "max",
        upscale_max_width: int = 284,
        single_candidate_only: bool = False,
        backend: str = "rapidocr_ppocrv4",
        ocr_runtime: str = "auto",
        enable_unsharp: bool = False,
        ov_probe: Optional[Dict[str, Any]] = None,
        strict_gpu: bool = False,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.min_chars = int(min_chars)
        self.max_chars = int(max_chars)
        self.target_min_height = int(target_min_height)
        self.max_plate_height = int(max_plate_height)
        self.enable_enhancement = bool(enable_enhancement)
        self.enable_deskew = bool(enable_deskew)
        self.enable_unsharp = bool(enable_unsharp)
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
        self.upscale_max_width = max(64, int(upscale_max_width))
        self.single_candidate_only = bool(single_candidate_only)
        self.backend = backend
        self.requested_ocr_runtime = str(ocr_runtime or "auto").lower().strip()
        self.strict_gpu = bool(strict_gpu)
        self.execution_device_label = "CPU (ONNX Runtime CPUExecutionProvider)"
        self.last_execution_device = self.execution_device_label
        self.last_execution_backend = "uninitialized"
        self.ocr_running_on_gpu = False
        self.fallback_used = False
        self.fallback_count = 0
        self.fallback_reason: Optional[str] = None
        self.det_gpu_calls = 0
        self.det_cpu_calls = 0
        self.det_cpu_fallback_calls = 0
        self.rec_gpu_calls = 0
        self.rec_cpu_calls = 0
        self.rec_cpu_fallback_calls = 0
        self.ort_cpu_calls = 0
        self.failed_calls = 0
        self.warmup_calls = 0
        self._closed = False
        self._closing = False
        self._active_calls = 0
        self._lifecycle_cond = threading.Condition()
        self._stats_lock = threading.Lock()
        self._ov_det_adapter: Optional[_OpenVINOOCRSessAdapter] = None
        self._ov_rec_adapter: Optional[_OpenVINOOCRSessAdapter] = None
        self._ov_cls_adapter: Optional[_OpenVINOOCRSessAdapter] = None
        self._det_preprocess_op: Optional[_BoundedDetPreProcess] = None
        self._engine: Any = None
        self._closed_bucket_snapshot: Dict[str, Any] = {}
        self.rejected_shapes: List[Dict[str, Any]] = []
        self._clahe_tls = threading.local()
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._ocr_kwargs: Dict[str, Any] = {}

        if backend == "rapidocr_ppocrv4":
            self._ocr_kwargs = {
                "det_limit_side_len": self.det_limit_side_len,
                "det_limit_type": self.det_limit_type,
                "intra_op_num_threads": self.intra_op_threads,
                "inter_op_num_threads": 1,
            }
            self._init_accelerated_sessions(ov_probe=ov_probe)
            self._install_bounded_det_preprocess()
            self.last_execution_device = self.execution_device_label
        elif backend == "paddleocr":
            from paddleocr import PaddleOCR  # Optional native PaddlePaddle backend on Colab

            self._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            self.execution_device_label = "PaddleOCR (Default Device)"
        else:
            raise ValueError(f"Unsupported OCR backend: {backend}")

    def _install_bounded_det_preprocess(self) -> None:
        """Honor det_limit_side_len when limit_type == 'max' cleanly inside RapidOCR TextDetector."""
        if self.backend != "rapidocr_ppocrv4" or self.det_limit_type != "max":
            return
        td = getattr(getattr(self, "_engine", None), "text_det", None)
        if td is None:
            return
        from rapidocr_onnxruntime.ch_ppocr_det.utils import DetPreProcess

        det_ad = getattr(self, "_ov_det_adapter", None)
        preserve_aspect = bool(det_ad is not None and det_ad.static_buckets)
        max_side = max(32, int(self.det_limit_side_len)) if preserve_aspect else max(32, (int(self.det_limit_side_len) // 32) * 32)
        op = _BoundedDetPreProcess(
            DetPreProcess(max_side, "max", td.mean, td.std),
            max_side=max_side,
            preserve_aspect=preserve_aspect,
        )
        self._det_preprocess_op = op

        def _bounded_get_preprocess(_max_wh: int):
            return op

        td.get_preprocess = _bounded_get_preprocess

    def _build_ort_rapidocr(self) -> RapidOCR:
        """Construct native RapidOCR with ONNX Runtime CPU sessions (only when needed)."""
        try:
            return RapidOCR(**self._ocr_kwargs)
        except TypeError:
            return RapidOCR()

    def _build_openvino_rapidocr(
        self,
        ov_det: _OpenVINOOCRSessAdapter,
        ov_rec: _OpenVINOOCRSessAdapter,
        ov_cls: Optional[_OpenVINOOCRSessAdapter] = None,
    ) -> RapidOCR:
        """Assemble RapidOCR pipeline skeleton backed solely by OpenVINO adapters (zero ORT sessions)."""
        from rapidocr_onnxruntime.cal_rec_boxes import CalRecBoxes
        from rapidocr_onnxruntime.ch_ppocr_cls import TextClassifier
        from rapidocr_onnxruntime.ch_ppocr_cls.utils import ClsPostProcess
        from rapidocr_onnxruntime.ch_ppocr_det import TextDetector
        from rapidocr_onnxruntime.ch_ppocr_det.utils import DBPostProcess
        from rapidocr_onnxruntime.ch_ppocr_rec import TextRecognizer
        from rapidocr_onnxruntime.ch_ppocr_rec.utils import CTCLabelDecode
        from rapidocr_onnxruntime.main import DEFAULT_CFG_PATH
        from rapidocr_onnxruntime.utils import LoadImage, UpdateParameters, read_yaml, update_model_path

        config = read_yaml(DEFAULT_CFG_PATH)
        config = update_model_path(config)
        if self._ocr_kwargs:
            try:
                config = UpdateParameters()(config, **self._ocr_kwargs)
            except TypeError:
                pass

        global_config = config["Global"]
        eng = RapidOCR.__new__(RapidOCR)
        eng.print_verbose = global_config["print_verbose"]
        eng.text_score = global_config["text_score"]
        eng.min_height = global_config["min_height"]
        eng.width_height_ratio = global_config["width_height_ratio"]
        eng.use_det = global_config["use_det"]
        eng.use_cls = bool(self.use_cls)
        eng.use_rec = global_config["use_rec"]
        eng.load_img = LoadImage()
        eng.max_side_len = global_config["max_side_len"]
        eng.min_side_len = global_config["min_side_len"]
        eng.cal_rec_boxes = CalRecBoxes()

        det_cfg = config["Det"]
        text_det = object.__new__(TextDetector)
        text_det.limit_side_len = det_cfg.get("limit_side_len")
        text_det.limit_type = det_cfg.get("limit_type")
        text_det.mean = det_cfg.get("mean")
        text_det.std = det_cfg.get("std")
        text_det.preprocess_op = None
        text_det.postprocess_op = DBPostProcess(
            thresh=det_cfg.get("thresh", 0.3),
            box_thresh=det_cfg.get("box_thresh", 0.5),
            max_candidates=det_cfg.get("max_candidates", 1000),
            unclip_ratio=det_cfg.get("unclip_ratio", 1.6),
            use_dilation=det_cfg.get("use_dilation", True),
            score_mode=det_cfg.get("score_mode", "fast"),
        )
        text_det.infer = ov_det
        eng.text_det = text_det

        if ov_cls is not None:
            cls_cfg = config["Cls"]
            text_cls = object.__new__(TextClassifier)
            text_cls.cls_image_shape = cls_cfg["cls_image_shape"]
            text_cls.cls_batch_num = cls_cfg["cls_batch_num"]
            text_cls.cls_thresh = cls_cfg["cls_thresh"]
            text_cls.postprocess_op = ClsPostProcess(cls_cfg["label_list"])
            text_cls.infer = ov_cls
            eng.text_cls = text_cls
        else:
            eng.text_cls = None

        rec_cfg = config["Rec"]
        text_rec = object.__new__(TextRecognizer)
        text_rec.session = ov_rec
        character = ov_rec.get_character_list() if ov_rec.have_key() else None
        character_path = rec_cfg.get("rec_keys_path", None)
        text_rec.postprocess_op = CTCLabelDecode(
            character=character,
            character_path=character_path,
        )
        text_rec.rec_batch_num = rec_cfg["rec_batch_num"]
        text_rec.rec_image_shape = rec_cfg["rec_img_shape"]
        eng.text_rec = text_rec

        return eng

    def _init_accelerated_sessions(self, ov_probe: Optional[Dict[str, Any]] = None) -> None:
        """Initialize OpenVINO CPU/GPU OCR without allocating ORT sessions, or fall back cleanly to ORT CPU."""
        rt = self.requested_ocr_runtime
        if rt == "ort_cpu":
            self._engine = self._build_ort_rapidocr()
            self.execution_device_label = "CPU (ONNX Runtime CPUExecutionProvider)"
            self.ocr_running_on_gpu = False
            return

        if rt == "ort_cuda":
            provs = list(ort.get_available_providers()) if ort is not None else []
            if "CUDAExecutionProvider" in provs:
                try:
                    cuda_kwargs = dict(self._ocr_kwargs)
                    cuda_kwargs.update({"det_use_cuda": True, "rec_use_cuda": True, "cls_use_cuda": bool(self.use_cls)})
                    eng = RapidOCR(**cuda_kwargs)
                    det_provs = list(getattr(getattr(getattr(eng, "text_det", None), "infer", None), "session", None).get_providers()) if hasattr(getattr(getattr(getattr(eng, "text_det", None), "infer", None), "session", None), "get_providers") else []
                    on_cuda = "CUDAExecutionProvider" in det_provs
                    if not on_cuda and self.strict_gpu:
                        raise RuntimeError(f"ORT CUDAExecutionProvider requested for OCR, but active providers are {det_provs}.")
                    self._engine = eng
                    self.ocr_running_on_gpu = bool(on_cuda)
                    self.execution_device_label = (
                        "NVIDIA CUDA (ONNX Runtime CUDAExecutionProvider)"
                        if on_cuda
                        else "CPU (ONNX Runtime CPUExecutionProvider)"
                    )
                    if not on_cuda:
                        self.fallback_used = True
                        self.fallback_count += 1
                        self.fallback_reason = "ORT CUDAExecutionProvider unavailable at session creation; using ORT CPU."
                    return
                except Exception as exc:
                    if self.strict_gpu:
                        raise RuntimeError(f"NVIDIA CUDA OCR initialization failed under strict_gpu=True: {exc}") from exc
                    self.fallback_used = True
                    self.fallback_count += 1
                    self.fallback_reason = f"ORT CUDA init failed ({exc}); using ORT CPU."
            else:
                if self.strict_gpu:
                    raise RuntimeError("ORT CUDAExecutionProvider requested for OCR under strict_gpu=True, but provider is unavailable.")
                self.fallback_used = True
                self.fallback_count += 1
                self.fallback_reason = "CUDAExecutionProvider not installed for OCR; using ORT CPU."
            self._engine = self._build_ort_rapidocr()
            self.execution_device_label = "CPU (ONNX Runtime CPUExecutionProvider)"
            self.ocr_running_on_gpu = False
            return

        if ov_probe is None:
            from .accel_backend import probe_openvino_devices

            ov_probe = probe_openvino_devices()

        gpu_avail = bool(ov_probe.get("intel_gpu_available"))
        ov_ok = bool(ov_probe.get("openvino_installed"))
        if not ov_ok:
            if self.strict_gpu and rt in ("ov_gpu", "auto"):
                raise RuntimeError("Intel GPU requested for OCR under strict_gpu=True mode, but OpenVINO is unavailable.")
            if rt != "ort_cpu":
                self.fallback_used = rt in ("ov_gpu", "ov_cpu")
                if self.fallback_used:
                    self.fallback_count += 1
                self.fallback_reason = "OpenVINO not installed for OCR; using ONNX Runtime CPU."
            self._engine = self._build_ort_rapidocr()
            return

        if rt == "auto":
            if self.strict_gpu and not gpu_avail:
                raise RuntimeError("Intel GPU required under strict_gpu=True mode (ocr_runtime='auto'), but OpenVINO GPU is unavailable.")
            target = "GPU" if gpu_avail else "CPU"
        elif rt == "ov_gpu":
            if self.strict_gpu and not gpu_avail:
                raise RuntimeError("Intel GPU requested for OCR under strict INTEL_GPU mode, but OpenVINO GPU is unavailable.")
            target = "GPU" if gpu_avail else "CPU"
            if not gpu_avail:
                self.fallback_used = True
                self.fallback_count += 1
                self.fallback_reason = "Intel GPU unavailable for OCR; fell back to OpenVINO CPU."
        elif rt == "ov_cpu":
            target = "CPU"
        else:
            raise ValueError(f"Unsupported ocr_runtime '{self.requested_ocr_runtime}'.")

        pkg_models = Path(rapidocr_onnxruntime.__file__).parent / "models"
        det_onnx = pkg_models / "ch_PP-OCRv4_det_infer.onnx"
        rec_onnx = pkg_models / "ch_PP-OCRv4_rec_infer.onnx"
        cls_onnx = pkg_models / "ch_ppocr_mobile_v2.0_cls_infer.onnx"
        if not (det_onnx.exists() and rec_onnx.exists() and (not self.use_cls or cls_onnx.exists())):
            if self.strict_gpu and (target == "GPU" or rt in ("ov_gpu", "auto")):
                raise RuntimeError("RapidOCR ONNX models missing; cannot initialize OpenVINO GPU OCR.")
            self.fallback_used = True
            self.fallback_count += 1
            self.fallback_reason = "RapidOCR ONNX models missing; using default ONNX Runtime CPU."
            self._engine = self._build_ort_rapidocr()
            return

        cache_dir = Path(tempfile.gettempdir()) / "visionguard_ov_ocr_cache"
        det_buckets = None
        rec_buckets = None
        if target == "GPU":
            det_buckets = [(1, 3, 192, 352), (1, 3, 352, 352)]
            if self.det_limit_side_len > 352:
                det_buckets.append((1, 3, 416, 416))
            rec_buckets = [(1, 3, 48, 320), (1, 3, 48, 480)]

        created_adapters: List[_OpenVINOOCRSessAdapter] = []
        shared_core: Any = None
        ov_det: Optional[_OpenVINOOCRSessAdapter] = None
        ov_rec: Optional[_OpenVINOOCRSessAdapter] = None
        ov_cls: Optional[_OpenVINOOCRSessAdapter] = None
        try:
            import openvino as ov

            shared_core = ov.Core()
            # Keep DBNet text detection in FP32 on Intel GPU to preserve thin boundary strokes (e.g. 'F' vs '6'),
            # while CRNN sequence recognition runs safely in FP16 for high GPU throughput.
            ov_det = _OpenVINOOCRSessAdapter(
                det_onnx,
                device=target,
                precision_hint="f32",
                static_buckets=det_buckets,
                is_rec=False,
                cache_dir=cache_dir,
                core=shared_core,
                allow_cpu_fallback=(not self.strict_gpu),
            )
            created_adapters.append(ov_det)
            ov_rec = _OpenVINOOCRSessAdapter(
                rec_onnx,
                device=target,
                precision_hint="f16" if target == "GPU" else "f32",
                static_buckets=rec_buckets,
                is_rec=True,
                cache_dir=cache_dir,
                core=shared_core,
                allow_cpu_fallback=(not self.strict_gpu),
                extract_char_dict=True,
            )
            created_adapters.append(ov_rec)
            if self.use_cls:
                ov_cls = _OpenVINOOCRSessAdapter(
                    cls_onnx,
                    device=target,
                    precision_hint="f16" if target == "GPU" else "f32",
                    static_buckets=None,
                    is_rec=False,
                    cache_dir=cache_dir,
                    core=shared_core,
                    allow_cpu_fallback=(not self.strict_gpu),
                )
                created_adapters.append(ov_cls)
            self._engine = self._build_openvino_rapidocr(ov_det=ov_det, ov_rec=ov_rec, ov_cls=ov_cls)
            self._ov_det_adapter = ov_det
            self._ov_rec_adapter = ov_rec
            self._ov_cls_adapter = ov_cls
            on_gpu = (
                ov_det.is_running_on_gpu
                and ov_rec.is_running_on_gpu
                and (ov_cls is None or ov_cls.is_running_on_gpu)
            )
            self.ocr_running_on_gpu = bool(on_gpu)
            if on_gpu:
                det_p = "FP16" if "16" in ov_det.active_precision.lower() else "FP32"
                rec_p = "FP16" if "16" in ov_rec.active_precision.lower() else "FP32"
                prec_label = rec_p if det_p == rec_p else f"{det_p}/{rec_p}"
                cls_devs = ov_cls.exec_devices if ov_cls is not None else []
                devs = sorted(set(ov_det.exec_devices + ov_rec.exec_devices + cls_devs))
                self.execution_device_label = f"OpenVINO {','.join(devs)} {prec_label} (PP-OCRv4)"
            else:
                if self.strict_gpu and target == "GPU":
                    raise RuntimeError(
                        f"Strict INTEL_GPU mode requires GPU execution for OCR, but OpenVINO compiled on "
                        f"det={ov_det.exec_devices}, rec={ov_rec.exec_devices}."
                    )
                self.execution_device_label = "OpenVINO CPU (PP-OCRv4)"
                if target == "GPU":
                    self.fallback_used = True
                    self.fallback_count += 1
                    self.fallback_reason = "OCR OpenVINO compiled on CPU instead of GPU."
        except Exception as exc:
            for ad in created_adapters:
                ad.close()
            created_adapters.clear()
            ov_det = None
            ov_rec = None
            ov_cls = None
            shared_core = None
            self._ov_det_adapter = None
            self._ov_rec_adapter = None
            self._ov_cls_adapter = None
            if self.strict_gpu and (target == "GPU" or rt in ("ov_gpu", "auto")):
                raise RuntimeError(f"Intel GPU OCR initialization failed under strict_gpu=True mode: {exc}") from exc
            LOGGER.warning("OpenVINO OCR initialization failed (%s); falling back to ORT CPU.", exc)
            self.fallback_used = True
            self.fallback_count += 1
            self.fallback_reason = f"OpenVINO OCR init fallback ({exc}); using ONNX Runtime CPU."
            self.ocr_running_on_gpu = False
            self.execution_device_label = "CPU (ONNX Runtime CPUExecutionProvider)"
            self._engine = self._build_ort_rapidocr()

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

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _begin_active_call(self, op_name: str = "recognize") -> None:
        with self._lifecycle_cond:
            if self._closed or self._closing:
                raise RuntimeError(f"Cannot execute NumberPlateOCR.{op_name}() after close().")
            self._active_calls += 1

    def _end_active_call(self) -> None:
        with self._lifecycle_cond:
            if self._active_calls > 0:
                self._active_calls -= 1
            if self._active_calls == 0:
                self._lifecycle_cond.notify_all()

    def close(self) -> None:
        """Deterministically release OpenVINO OCR adapters, RapidOCR handles, and CLAHE state."""
        with self._lifecycle_cond:
            if self._closed:
                return
            self._closing = True
            while self._active_calls > 0:
                self._lifecycle_cond.wait()
            if self._closed:
                return
            try:
                det_ad = self._ov_det_adapter
                rec_ad = self._ov_rec_adapter
                cls_ad = self._ov_cls_adapter
                eng = self._engine
                self._closed_bucket_snapshot = {
                    "cls_loaded": bool(getattr(eng, "text_cls", None) is not None) if eng is not None else False,
                    "det_static_buckets": [list(b) for b in det_ad.static_buckets] if det_ad else [],
                    "det_bucket_counts": dict(det_ad.bucket_call_counts) if det_ad else {},
                    "warmup_det_bucket_counts": dict(det_ad.warmup_bucket_call_counts) if det_ad else {},
                    "rec_static_buckets": [list(b) for b in rec_ad.static_buckets] if rec_ad else [],
                    "rec_bucket_counts": dict(rec_ad.bucket_call_counts) if rec_ad else {},
                    "warmup_rec_bucket_counts": dict(rec_ad.warmup_bucket_call_counts) if rec_ad else {},
                    "rec_slice_bucket_counts": dict(rec_ad.rec_slice_bucket_counts) if rec_ad else {},
                    "rec_slice_calls": int(rec_ad.rec_slice_calls) if rec_ad else 0,
                    "warmup_rec_slice_bucket_counts": dict(rec_ad.warmup_rec_slice_bucket_counts) if rec_ad else {},
                    "warmup_calls": int(self.warmup_calls),
                }
                if eng is not None:
                    td = getattr(eng, "text_det", None)
                    if td is not None:
                        td.infer = None
                        td.preprocess_op = None
                        td.get_preprocess = None
                    tc = getattr(eng, "text_cls", None)
                    if tc is not None:
                        tc.infer = None
                    tr = getattr(eng, "text_rec", None)
                    if tr is not None:
                        tr.session = None
                for ad in (det_ad, rec_ad, cls_ad):
                    if ad is not None:
                        ad.close()
            finally:
                self._ov_det_adapter = None
                self._ov_rec_adapter = None
                self._ov_cls_adapter = None
                self._engine = None
                self._det_preprocess_op = None
                self._clahe = None
                self._clahe_tls = threading.local()
                self._closed = True
                self._closing = False
                self._lifecycle_cond.notify_all()

    def __enter__(self) -> "NumberPlateOCR":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _get_clahe(self) -> Any:
        """Return a thread-local CLAHE instance so concurrent preprocessing shares no C++ workspace."""
        clahe = getattr(self._clahe_tls, "clahe", None)
        if clahe is None:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            self._clahe_tls.clahe = clahe
        return clahe

    def warmup(self) -> float:
        """Run realistic dummy OCR passes to warm up all DBNet and CRNN static buckets."""
        import time

        self._begin_active_call("warmup")
        adapters = [ad for ad in (self._ov_det_adapter, self._ov_rec_adapter, self._ov_cls_adapter) if ad is not None]
        for ad in adapters:
            ad.set_warmup_mode(True)
        try:
            t0 = time.perf_counter()
            shapes = ((112, 320), (240, 280), (112, 440)) if self.ocr_running_on_gpu else ((112, 320), (144, 280))
            for shape_hw in shapes:
                dummy = np.full((shape_hw[0], shape_hw[1], 3), 245, dtype=np.uint8)
                cv2.putText(dummy, "MH12AB1234", (18, max(54, shape_hw[0] // 2)), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 3, cv2.LINE_AA)
                if self.backend == "rapidocr_ppocrv4":
                    self._engine(dummy, use_det=not self.direct_rec_only, use_cls=self.use_cls, use_rec=True)
                else:
                    self._engine.ocr(dummy, cls=self.use_cls)
                with self._stats_lock:
                    self.warmup_calls += 1
            return (time.perf_counter() - t0) * 1000.0
        finally:
            for ad in adapters:
                ad.set_warmup_mode(False)
            self._end_active_call()

    def _resize_to_target_range(self, crop_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
        """Scale tiny plates up cleanly up to upscale_max_width (284px default) without over-upscaling noisy strokes, and shrink tall crops > max_plate_height."""
        h, w = crop_bgr.shape[:2]
        up_cap = min(self.upscale_max_width, max(64, self.det_limit_side_len - 36)) if self.det_limit_side_len > 64 else self.upscale_max_width
        max_upscaled_w = max(w, up_cap)
        if self.target_min_height > 0 and h < self.target_min_height and w < max_upscaled_w:
            scale_h = max(1.5, self.target_min_height / float(max(h, 1)))
            scale_cap = max_upscaled_w / float(max(w, 1))
            scale = min(4.0, scale_h, scale_cap)
            if scale >= 1.15:
                resized = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
                return resized, f"lanczos_upscale_{scale:.2f}x"
        if self.max_plate_height > 0 and h > self.max_plate_height:
            scale = self.max_plate_height / float(max(h, 1))
            resized = cv2.resize(crop_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            return resized, f"area_downscale_{scale:.2f}x"
        return crop_bgr, None

    def preprocess_crop(
        self,
        crop_bgr: np.ndarray,
        precomputed_gray: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Apply scaling, optional deskew, mild CLAHE contrast, optional unsharp, and border padding."""
        steps: List[str] = []
        img, scale_step = self._resize_to_target_range(crop_bgr)
        if scale_step:
            steps.append(scale_step)
            gray_for_skew = None
        else:
            gray_for_skew = precomputed_gray

        # 2. Gentle deskew / tilt correction when plate is visibly angled
        if self.enable_deskew:
            gray = gray_for_skew if gray_for_skew is not None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            angle = self._estimate_skew_angle(gray)
            if abs(angle) >= 3.0:
                ch, cw = img.shape[:2]
                mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
                img = cv2.warpAffine(
                    img, mat, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                steps.append(f"deskew_{angle:+.1f}deg")

        # 3. Illumination normalization via mild LAB CLAHE (+ optional unsharp if explicitly requested)
        if self.enable_enhancement:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = self._get_clahe().apply(l_ch)
            img = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
            steps.append("lab_clahe")

            if self.enable_unsharp:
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
            cand_val, valid_fmt, _, _ = validate_and_repair_indian_plate(cand)
            official_state = has_valid_indian_prefix(cand_val)
            in_len = self.min_chars <= len(cand_val) <= self.max_chars
            ideal_len = 8 <= len(cand_val) <= 10
            score = (
                (2.0 if valid_fmt else 0.0)
                + (0.35 if official_state else 0.0)
                + (0.5 if in_len else -1.5)
                + (0.25 if ideal_len else 0.0)
                + 0.01 * min(len(cand_val), 10)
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

    def _fallback_to_ort_cpu(self, reason: str) -> None:
        """Restore native RapidOCR ORT CPU sessions safely if OpenVINO OCR fails at runtime."""
        if self.backend != "rapidocr_ppocrv4":
            return
        for ad in (self._ov_det_adapter, self._ov_rec_adapter, self._ov_cls_adapter):
            if ad is not None:
                ad.close()
        self._engine = self._build_ort_rapidocr()
        self._ov_det_adapter = None
        self._ov_rec_adapter = None
        self._ov_cls_adapter = None
        self._install_bounded_det_preprocess()
        self.ocr_running_on_gpu = False
        self.fallback_used = True
        self.fallback_count += 1
        self.fallback_reason = reason
        self.execution_device_label = "CPU (ONNX Runtime CPUExecutionProvider)"
        self.last_execution_device = self.execution_device_label
        self.last_execution_backend = "ort_cpu"

    def get_execution_stats(self) -> Dict[str, Any]:
        """Return cumulative and last-call OCR backend/bucket/fallback execution counters."""
        with self._stats_lock:
            det_tot = self.det_gpu_calls + self.det_cpu_calls + self.ort_cpu_calls
            rec_tot = self.rec_gpu_calls + self.rec_cpu_calls + self.ort_cpu_calls
            snap = self._closed_bucket_snapshot if self._closed else {}
            cls_loaded = (
                bool(snap.get("cls_loaded", False))
                if self._closed
                else bool(getattr(getattr(self, "_engine", None), "text_cls", None) is not None)
            )
            det_buckets = (
                [list(b) for b in self._ov_det_adapter.static_buckets]
                if self._ov_det_adapter
                else list(snap.get("det_static_buckets", []))
            )
            det_counts = (
                dict(self._ov_det_adapter.bucket_call_counts)
                if self._ov_det_adapter
                else dict(snap.get("det_bucket_counts", {}))
            )
            rec_buckets = (
                [list(b) for b in self._ov_rec_adapter.static_buckets]
                if self._ov_rec_adapter
                else list(snap.get("rec_static_buckets", []))
            )
            rec_counts = (
                dict(self._ov_rec_adapter.bucket_call_counts)
                if self._ov_rec_adapter
                else dict(snap.get("rec_bucket_counts", {}))
            )
            warmup_det_counts = (
                dict(self._ov_det_adapter.warmup_bucket_call_counts)
                if self._ov_det_adapter
                else dict(snap.get("warmup_det_bucket_counts", {}))
            )
            warmup_rec_counts = (
                dict(self._ov_rec_adapter.warmup_bucket_call_counts)
                if self._ov_rec_adapter
                else dict(snap.get("warmup_rec_bucket_counts", {}))
            )
            rec_slice_counts = (
                dict(self._ov_rec_adapter.rec_slice_bucket_counts)
                if self._ov_rec_adapter
                else dict(snap.get("rec_slice_bucket_counts", {}))
            )
            rec_slice_calls = (
                int(self._ov_rec_adapter.rec_slice_calls)
                if self._ov_rec_adapter
                else int(snap.get("rec_slice_calls", 0))
            )
            warmup_rec_slice_counts = (
                dict(self._ov_rec_adapter.warmup_rec_slice_bucket_counts)
                if self._ov_rec_adapter
                else dict(snap.get("warmup_rec_slice_bucket_counts", {}))
            )
            return {
                "requested_ocr_runtime": self.requested_ocr_runtime,
                "strict_gpu": self.strict_gpu,
                "ocr_running_on_gpu": bool(self.ocr_running_on_gpu),
                "cls_enabled": bool(self.use_cls),
                "cls_loaded": cls_loaded,
                "det_limit_side_len": self.det_limit_side_len,
                "upscale_max_width": self.upscale_max_width,
                "max_plate_height": self.max_plate_height,
                "preserve_aspect": bool(self._det_preprocess_op.preserve_aspect) if self._det_preprocess_op else False,
                "execution_device_label": self.execution_device_label,
                "last_execution_backend": self.last_execution_backend,
                "last_execution_device": self.last_execution_device,
                "warmup_calls": int(self.warmup_calls),
                "det_warmup_bucket_counts": warmup_det_counts,
                "rec_warmup_bucket_counts": warmup_rec_counts,
                "warmup_rec_slice_bucket_counts": warmup_rec_slice_counts,
                "det_gpu_calls": self.det_gpu_calls,
                "det_cpu_calls": self.det_cpu_calls,
                "det_cpu_fallback_calls": self.det_cpu_fallback_calls,
                "det_gpu_coverage_pct": round(100.0 * self.det_gpu_calls / max(1, det_tot), 2) if det_tot > 0 else None,
                "det_static_buckets": det_buckets,
                "det_bucket_counts": det_counts,
                "rec_gpu_calls": self.rec_gpu_calls,
                "rec_batch_calls": rec_tot,
                "rec_slice_calls": rec_slice_calls,
                "rec_cpu_calls": self.rec_cpu_calls,
                "rec_cpu_fallback_calls": self.rec_cpu_fallback_calls,
                "rec_gpu_coverage_pct": round(100.0 * self.rec_gpu_calls / max(1, rec_tot), 2) if rec_tot > 0 else None,
                "rec_static_buckets": rec_buckets,
                "rec_bucket_counts": rec_counts,
                "rec_slice_bucket_counts": rec_slice_counts,
                "ort_cpu_calls": self.ort_cpu_calls,
                "failed_calls": self.failed_calls,
                "rejected_shapes_count": len(self.rejected_shapes),
                "rejected_shapes": list(self.rejected_shapes[-10:]),
                "fallback_used": self.fallback_used,
                "fallback_count": self.fallback_count,
                "fallback_reason": self.fallback_reason,
            }

    def _build_retry_candidate(self, crop_bgr: np.ndarray, mean_luma: float) -> Tuple[str, np.ndarray, List[str]]:
        """Lazily construct the secondary retry candidate only when Pass-0 does not early-exit."""
        plain_up, plain_scale = self._resize_to_target_range(crop_bgr)
        if mean_luma < 85.0:
            # Mild bright gamma lift only on dark plates as fallback retry candidate (exact uint8 LUT parity)
            lifted = cv2.LUT(plain_up, _GAMMA_072_LUT)
            lifted = cv2.copyMakeBorder(lifted, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
            plain_steps = ([plain_scale] if plain_scale else []) + ["dark_gamma_0.72", "border_18px"]
            return "dark_gamma_retry", lifted, plain_steps
        plain_up = cv2.copyMakeBorder(plain_up, 18, 18, 18, 18, cv2.BORDER_REPLICATE)
        plain_steps = ([plain_scale] if plain_scale else []) + ["border_18px"]
        return "upscaled_plain", plain_up, plain_steps

    def recognize(self, crop_bgr: np.ndarray) -> OCRResult:
        """Recognize text on a cropped number plate image without fabricating uncertain text."""
        self._begin_active_call("recognize")
        try:
            return self._recognize_impl(crop_bgr)
        finally:
            self._end_active_call()

    def _recognize_impl(self, crop_bgr: np.ndarray) -> OCRResult:
        if (
            crop_bgr is None
            or crop_bgr.size == 0
            or crop_bgr.shape[0] < self.min_plate_height_px
            or crop_bgr.shape[1] < self.min_plate_width_px
        ):
            return OCRResult(
                text="",
                raw_text="",
                normalized_text="",
                confidence=0.0,
                status="UNREADABLE",
                recognition_status="Unreadable",
                blur_score=0.0,
                is_valid_indian_format=False,
                validation_reason="skipped_too_small",
                line_count=0,
                execution_backend="skipped",
                execution_device="Skipped (Too Small)",
                preprocessing_applied=["skipped_too_small"],
            )

        gray_q = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray_q, cv2.CV_32F)
        _, stddev = cv2.meanStdDev(lap)
        blur_score = float(stddev[0, 0] ** 2)
        mean_luma = float(cv2.mean(gray_q)[0])
        if self.fast_mode and self.min_blur_variance > 0 and blur_score < self.min_blur_variance:
            return OCRResult(
                text="",
                raw_text="",
                normalized_text="",
                confidence=0.0,
                status="UNREADABLE",
                recognition_status="Unreadable",
                blur_score=blur_score,
                is_valid_indian_format=False,
                validation_reason="skipped_severely_blurry",
                line_count=0,
                execution_backend="skipped",
                execution_device="Skipped (Severely Blurry)",
                preprocessing_applied=["skipped_severely_blurry"],
            )

        if self.enable_enhancement:
            gray_ro = gray_q.view()
            gray_ro.setflags(write=False)
            proc_img, steps = self.preprocess_crop(crop_bgr, precomputed_gray=gray_ro)
            max_candidates = 1 if self.single_candidate_only else 2
        else:
            raw_scaled, raw_step = self._resize_to_target_range(crop_bgr)
            proc_img = raw_scaled
            steps = [raw_step] if raw_step else ["raw_no_enhancement"]
            max_candidates = 1

        runner = self._run_rapidocr_candidate if self.backend == "rapidocr_ppocrv4" else self._run_paddleocr_candidate

        det_ad_pre = self._ov_det_adapter
        rec_ad_pre = self._ov_rec_adapter
        d0 = det_ad_pre.get_thread_counters() if det_ad_pre is not None else (0, 0, 0, 0)
        r0 = rec_ad_pre.get_thread_counters() if rec_ad_pre is not None else (0, 0, 0, 0)
        ort_fb_triggered = False

        best_score = -1.0
        best_tuple = ("", "", "", 0.0, 0, ["none"], False, False, "empty")
        passes_run = 0
        pass_debug_meta: List[Dict[str, Any]] = []
        orig_crop_hw = [int(crop_bgr.shape[0]), int(crop_bgr.shape[1])]
        for cand_idx in range(max_candidates):
            if cand_idx == 0:
                cand_name = "enhanced" if self.enable_enhancement else "raw"
                cand_img, cand_steps = proc_img, steps
            else:
                cand_name, cand_img, cand_steps = self._build_retry_candidate(crop_bgr, mean_luma)
            try:
                raw_txt, conf, n_rows = runner(cand_img)
            except Exception as exc:
                det_ad_cur_e = self._ov_det_adapter
                rec_ad_cur_e = self._ov_rec_adapter
                d_in_sh, _ = det_ad_cur_e.get_thread_last_shapes() if det_ad_cur_e else (None, None)
                r_in_sh, _ = rec_ad_cur_e.get_thread_last_shapes() if rec_ad_cur_e else (None, None)
                rej_record = {
                    "orig_crop_hw": orig_crop_hw,
                    "preprocessed_hw": [int(cand_img.shape[0]), int(cand_img.shape[1])],
                    "det_last_input_shape": list(d_in_sh) if d_in_sh else None,
                    "rec_last_input_shape": list(r_in_sh) if r_in_sh else None,
                    "reason": str(exc),
                }
                with self._stats_lock:
                    if len(self.rejected_shapes) >= 50:
                        self.rejected_shapes.pop(0)
                    self.rejected_shapes.append(rej_record)
                if self.backend == "rapidocr_ppocrv4" and (
                    "OpenVINO" in self.execution_device_label or self.ocr_running_on_gpu
                ):
                    if self.strict_gpu and (self.ocr_running_on_gpu or self.requested_ocr_runtime in ("ov_gpu", "auto")):
                        with self._stats_lock:
                            self.failed_calls += 1
                            self.last_execution_backend = "failed"
                            self.last_execution_device = "FAILED"
                            self.fallback_reason = str(exc)
                        raise RuntimeError(f"Intel GPU OCR execution failed under strict_gpu=True mode: {exc}") from exc
                    with self._stats_lock:
                        self._fallback_to_ort_cpu(f"OCR runtime fallback ({exc})")
                    ort_fb_triggered = True
                    raw_txt, conf, n_rows = runner(cand_img)
                else:
                    with self._stats_lock:
                        self.failed_calls += 1
                        self.last_execution_backend = "failed"
                        self.last_execution_device = "FAILED"
                    raise
            passes_run += 1
            pre_op_ref = self._det_preprocess_op
            det_ad_p = self._ov_det_adapter
            rec_ad_p = self._ov_rec_adapter
            d_in_sh, d_bkt_sh = det_ad_p.get_thread_last_shapes() if det_ad_p else (None, None)
            r_in_sh, r_bkt_sh = rec_ad_p.get_thread_last_shapes() if rec_ad_p else (None, None)
            pass_debug_meta.append({
                "pass_idx": cand_idx,
                "candidate": cand_name,
                "preprocessed_hw": [int(cand_img.shape[0]), int(cand_img.shape[1])],
                "det_input_hw": list(pre_op_ref.last_output_hw) if pre_op_ref and pre_op_ref.last_output_hw else None,
                "det_aspect_distortion_pct": pre_op_ref.last_aspect_distortion_pct if pre_op_ref else None,
                "det_tensor_shape": list(d_in_sh) if d_in_sh else None,
                "det_bucket_shape": list(d_bkt_sh) if d_bkt_sh else None,
                "rec_tensor_shape": list(r_in_sh) if r_in_sh else None,
                "rec_bucket_shape": list(r_bkt_sh) if r_bkt_sh else None,
            })
            tokens = [t for t in raw_txt.split() if t]
            norm_txt = self._extract_best_from_tokens(tokens) if tokens else self._clean_plate_text(raw_txt)
            if not norm_txt:
                continue
            final_txt, valid_fmt, syntax_repaired, val_reason = validate_and_repair_indian_plate(norm_txt)
            official_state = has_valid_indian_prefix(final_txt)
            # Slight confidence adjustment if positional repair was applied so raw reads rank cleanly
            eff_conf = conf * (0.96 if syntax_repaired else 1.0)
            score = (
                eff_conf
                + (0.12 if valid_fmt else 0.0)
                + (0.08 if official_state else 0.0)
                + (0.04 if self.min_chars <= len(final_txt) <= self.max_chars else -0.2)
            )
            steps_used = list(cand_steps) + ([val_reason] if syntax_repaired else [])
            if score > best_score:
                best_score = score
                best_tuple = (
                    final_txt,
                    raw_txt,
                    norm_txt,
                    conf,
                    n_rows,
                    steps_used,
                    valid_fmt,
                    syntax_repaired,
                    val_reason,
                )
            if self.fast_mode and not syntax_repaired:
                # Early exit on clean confident valid Indian plate without wasting a 2nd DBNet+CRNN pass
                if valid_fmt and official_state and conf >= 0.72 and self.min_chars <= len(final_txt) <= self.max_chars:
                    break
                if valid_fmt and conf >= self.early_exit_conf and self.min_chars <= len(final_txt) <= self.max_chars:
                    break

        clean_txt, raw_txt, norm_txt, conf, n_rows, used_steps, valid_fmt, syntax_repaired, val_reason = best_tuple
        retries = max(0, passes_run - 1)

        det_ad_cur = self._ov_det_adapter
        rec_ad_cur = self._ov_rec_adapter
        if not ort_fb_triggered and det_ad_cur is not None:
            d1 = det_ad_cur.get_thread_counters()
            d_gpu, d_cfb, d_ocpu, d_fail = d1[0] - d0[0], d1[1] - d0[1], d1[2] - d0[2], d1[3] - d0[3]
        else:
            d_gpu, d_cfb, d_ocpu, d_fail = 0, 0, 0, 0
        if not ort_fb_triggered and rec_ad_cur is not None:
            r1 = rec_ad_cur.get_thread_counters()
            r_gpu, r_cfb, r_ocpu, r_fail = r1[0] - r0[0], r1[1] - r0[1], r1[2] - r0[2], r1[3] - r0[3]
        else:
            r_gpu, r_cfb, r_ocpu, r_fail = 0, 0, 0, 0

        det_b = (
            "openvino_gpu" if d_gpu > 0 and d_cfb == 0
            else ("openvino_cpu_fallback" if d_cfb > 0
                  else ("openvino_cpu" if d_ocpu > 0 else ("ort_cpu" if self.backend == "rapidocr_ppocrv4" else self.backend)))
        )
        rec_b = (
            "openvino_gpu" if r_gpu > 0 and r_cfb == 0
            else ("openvino_cpu_fallback" if r_cfb > 0
                  else ("openvino_cpu" if r_ocpu > 0 else ("ort_cpu" if self.backend == "rapidocr_ppocrv4" else self.backend)))
        )
        used_cpu_fb_call = bool(ort_fb_triggered or d_cfb > 0 or r_cfb > 0)
        with self._stats_lock:
            self.det_gpu_calls += d_gpu
            self.det_cpu_fallback_calls += d_cfb
            self.det_cpu_calls += d_cfb + d_ocpu
            self.rec_gpu_calls += r_gpu
            self.rec_cpu_fallback_calls += r_cfb
            self.rec_cpu_calls += r_cfb + r_ocpu
            self.failed_calls += d_fail + r_fail

            if ort_fb_triggered:
                exec_backend = "ort_cpu"
                exec_device = "CPU (ONNX Runtime CPUExecutionProvider)"
            elif d_cfb > 0 or r_cfb > 0:
                exec_backend = "mixed_gpu_cpu" if (d_gpu > 0 or r_gpu > 0) else "openvino_cpu_fallback"
                exec_device = f"OpenVINO CPU Off-Bucket Fallback (det={det_b}, rec={rec_b})"
                self.fallback_used = True
                self.fallback_count += 1
                self.fallback_reason = (
                    f"Off-bucket CPU fallback invoked (det_cpu={d_cfb}, rec_cpu={r_cfb}; total det_fb={self.det_cpu_fallback_calls}, rec_fb={self.rec_cpu_fallback_calls})."
                )
                if "Off-Bucket" not in self.execution_device_label:
                    self.execution_device_label = f"{self.execution_device_label} + CPU Off-Bucket Fallback"
            elif d_gpu > 0 or r_gpu > 0:
                exec_backend = "openvino_gpu"
                exec_device = self.execution_device_label
            elif d_ocpu > 0 or r_ocpu > 0:
                exec_backend = "openvino_cpu"
                exec_device = "OpenVINO CPU (PP-OCRv4)"
            elif self._ov_det_adapter is None and self._ov_rec_adapter is None:
                self.ort_cpu_calls += 1
                exec_backend = "ort_cpu" if self.backend == "rapidocr_ppocrv4" else self.backend
                exec_device = self.execution_device_label
            else:
                exec_backend = "skipped"
                exec_device = self.execution_device_label
            self.last_execution_backend = exec_backend
            self.last_execution_device = exec_device
        prep_meta = {
            "orig_crop_hw": orig_crop_hw,
            "det_limit_side_len": self.det_limit_side_len,
            "upscale_max_width": self.upscale_max_width,
            "max_plate_height": self.max_plate_height,
            "preserve_aspect": bool(self._det_preprocess_op.preserve_aspect) if self._det_preprocess_op else False,
            "passes": pass_debug_meta,
        }

        if not clean_txt or len(clean_txt) < self.min_chars or len(clean_txt) > self.max_chars:
            return OCRResult(
                text="",
                raw_text=raw_txt,
                normalized_text=norm_txt,
                confidence=0.0 if not clean_txt else conf,
                status="UNREADABLE",
                recognition_status="Unreadable",
                blur_score=blur_score,
                is_valid_indian_format=False,
                syntax_repaired=syntax_repaired,
                validation_reason="length_out_of_range" if clean_txt else val_reason,
                line_count=n_rows,
                retry_count=retries,
                execution_backend=exec_backend,
                execution_device=exec_device,
                det_backend=det_b,
                rec_backend=rec_b,
                used_cpu_fallback=used_cpu_fb_call,
                preprocessing_applied=used_steps,
                preprocessing_metadata=prep_meta,
                enhanced_crop_bgr=proc_img,
            )

        if conf < self.min_confidence:
            return OCRResult(
                text="",
                raw_text=raw_txt,
                normalized_text=norm_txt,
                confidence=conf,
                status="LOW_CONFIDENCE",
                recognition_status="Uncertain",
                blur_score=blur_score,
                is_valid_indian_format=valid_fmt,
                syntax_repaired=syntax_repaired,
                validation_reason="below_min_confidence",
                line_count=n_rows,
                retry_count=retries,
                execution_backend=exec_backend,
                execution_device=exec_device,
                det_backend=det_b,
                rec_backend=rec_b,
                used_cpu_fallback=used_cpu_fb_call,
                preprocessing_applied=used_steps,
                preprocessing_metadata=prep_meta,
                enhanced_crop_bgr=proc_img,
            )

        rec_status = self.classify_recognition_status("OK", valid_fmt, conf, clean_txt)
        return OCRResult(
            text=clean_txt,
            raw_text=raw_txt,
            normalized_text=norm_txt,
            confidence=conf,
            status="OK",
            recognition_status=rec_status,
            blur_score=blur_score,
            is_valid_indian_format=valid_fmt,
            syntax_repaired=syntax_repaired,
            validation_reason=val_reason,
            line_count=n_rows,
            retry_count=retries,
            execution_backend=exec_backend,
            execution_device=exec_device,
            det_backend=det_b,
            rec_backend=rec_b,
            used_cpu_fallback=used_cpu_fb_call,
            preprocessing_applied=used_steps,
            preprocessing_metadata=prep_meta,
            enhanced_crop_bgr=proc_img,
        )

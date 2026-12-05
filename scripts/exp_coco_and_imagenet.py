"""Experiments for Model 1 (COCO General Object Detection) and Dataset B (ImageNet-1K 500-class subset)."""

from __future__ import annotations

import json
import random
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.object_detector import ObjectDetector  # noqa: E402


COCO_DIR = ROOT / "datasets" / "coco"
IMAGENET_500_DIR = ROOT / "datasets" / "imagenet" / "imagenet500_val_sample"
IMAGENET_VEH_DIR = ROOT / "datasets" / "imagenet" / "imagenet_vehicles_23"
METRICS_DIR = ROOT / "results" / "metrics"
MODELS_OBJ_DIR = ROOT / "models" / "object_detection"


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    return dest


def prepare_coco_val_subset(target_images: int = 400, seed: int = 42) -> Path:
    """Download Ultralytics COCO 2017 labels + a stratified 400-image val2017 subset covering all 80 classes."""
    val_sub_dir = COCO_DIR / "coco2017_val_stratified"
    yaml_path = val_sub_dir / "data.yaml"
    if yaml_path.exists() and len(list((val_sub_dir / "images" / "val").glob("*.jpg"))) >= target_images:
        return yaml_path

    labels_zip = COCO_DIR / "coco2017labels.zip"
    if not labels_zip.exists():
        print("  Downloading coco2017labels.zip (48.6 MB)...")
        _download_file(
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip",
            labels_zip,
        )

    # Read val2017 labels directly from zip in memory (avoids extracting 118k train2017 label files)
    val_label_map: dict[str, str] = {}
    with zipfile.ZipFile(labels_zip, "r") as z:
        for member in z.namelist():
            if member.startswith("coco/labels/val2017/") and member.endswith(".txt"):
                stem = Path(member).stem
                val_label_map[stem] = z.read(member).decode("utf-8")

    all_stems = sorted(val_label_map.keys())
    # Stratify so all 80 classes (especially vehicle + traffic + person classes) are well represented
    cls_to_stems = {c: [] for c in range(80)}
    for stem in all_stems:
        lines = val_label_map[stem].strip().splitlines()
        present = {int(l.split()[0]) for l in lines if l.strip()}
        for c in present:
            cls_to_stems[c].append(stem)

    rng = random.Random(seed)
    chosen = set()
    for c in range(80):
        cands = list(cls_to_stems[c])
        rng.shuffle(cands)
        for stem in cands[:5]:
            chosen.add(stem)
    remaining = [s for s in all_stems if s not in chosen]
    rng.shuffle(remaining)
    for s in remaining:
        if len(chosen) >= target_images:
            break
        chosen.add(s)

    img_out = val_sub_dir / "images" / "val"
    lbl_out = val_sub_dir / "labels" / "val"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    chosen_list = sorted(chosen)
    print(f"  Downloading {len(chosen_list)} stratified COCO val2017 images (parallel)...")

    def _fetch_one(stem: str):
        dst_img = img_out / f"{stem}.jpg"
        dst_lbl = lbl_out / f"{stem}.txt"
        if dst_img.exists() and dst_img.stat().st_size > 1000:
            dst_lbl.write_text(val_label_map[stem], encoding="utf-8")
            return True
        url = f"http://images.cocodataset.org/val2017/{stem}.jpg"
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=20)
                if r.status_code == 200 and len(r.content) > 1000:
                    dst_img.write_bytes(r.content)
                    dst_lbl.write_text(val_label_map[stem], encoding="utf-8")
                    return True
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return False

    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch_one, s) for s in chosen_list]
        for fut in as_completed(futs):
            if fut.result():
                ok_cnt += 1
    print(f"  Downloaded {ok_cnt}/{len(chosen_list)} COCO val2017 images.")

    # Read official 80 COCO class names from Ultralytics
    from ultralytics.cfg import get_cfg  # noqa: F401
    import ultralytics

    coco_names_yaml = yaml.safe_load(
        (Path(ultralytics.__file__).parent / "cfg" / "datasets" / "coco.yaml").read_text(encoding="utf-8")
    )["names"]

    data_cfg = {
        "path": str(val_sub_dir.resolve()),
        "train": "images/val",
        "val": "images/val",
        "nc": 80,
        "names": coco_names_yaml,
    }
    yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def run_coco_benchmark() -> dict:
    """Evaluate COCO-pretrained YOLO nano, small, and medium on stratified COCO val2017."""
    print("\n=== EXPERIMENT 1: COCO 2017 80-Class Object Detection Benchmark ===")
    out_json = METRICS_DIR / "coco_eval.json"
    if out_json.exists():
        print("  -> coco_eval.json already exists, skipping re-evaluation.")
        return json.loads(out_json.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        torch.set_num_threads(min(8, max(1, (torch.get_num_threads() or 8))))
    MODELS_OBJ_DIR.mkdir(parents=True, exist_ok=True)
    coco_yaml = prepare_coco_val_subset(target_images=400, seed=42)

    sample_imgs = sorted((COCO_DIR / "coco2017_val_stratified" / "images" / "val").glob("*.jpg"))
    sample_bgr = cv2.imread(str(sample_imgs[0]))

    model_specs = [
        ("yolo11n", "yolo11n.pt"),
        ("yolo11s", "yolo11s.pt"),
        ("yolo11m", "yolo11m.pt"),
    ]
    eval_batch = 16 if torch.cuda.is_available() else 4
    results = []
    for tag, weights in model_specs:
        print(f"  Evaluating {tag} ({weights}) on COCO val2017-400 (batch={eval_batch})...")
        det = ObjectDetector(model_path=weights, device="auto", imgsz=640)
        # Save weight copy cleanly under models/object_detection/
        dst_w = MODELS_OBJ_DIR / weights
        if Path(weights).exists() and not dst_w.exists():
            dst_w.write_bytes(Path(weights).read_bytes())

        val_res = det.evaluate_coco(coco_yaml, split="val", imgsz=640, batch=eval_batch)
        lat_res = det.benchmark_latency(sample_bgr, warmup=2, runs=10)
        # Parameter count & GFLOPs summary
        n_params = sum(p.numel() for p in det.model.model.parameters())
        entry = {
            "model_tag": tag,
            "weights": weights,
            "parameters_millions": round(n_params / 1e6, 2),
            "precision": round(val_res["precision"], 4),
            "recall": round(val_res["recall"], 4),
            "map50": round(val_res["map50"], 4),
            "map50_95": round(val_res["map50_95"], 4),
            "latency_ms": lat_res["mean_latency_ms"],
            "fps": lat_res["fps"],
            "per_class": val_res["per_class"],
            "speed_ms": val_res["speed_ms"],
        }
        print(
            f"    -> mAP@50={entry['map50']:.4f}, mAP@50-95={entry['map50_95']:.4f}, "
            f"P={entry['precision']:.4f}, R={entry['recall']:.4f}, "
            f"Latency={entry['latency_ms']} ms ({entry['fps']} FPS)"
        )
        results.append(entry)

    payload = {
        "dataset": "COCO 2017 Stratified Validation Subset (400 images across all 80 classes)",
        "num_eval_images": len(sample_imgs),
        "device": "cpu (local Windows benchmark; Colab T4 GPU config documented in notebook)",
        "models": results,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / "coco_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_imagenet_experiments() -> dict:
    """Run ImageNet-1K 500-class zero-shot eval + 23-class road-vehicle transfer learning."""
    print("\n=== EXPERIMENT 2: ImageNet-1K (Classes 00500-00999) Classification & Transfer Learning ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        torch.set_num_threads(min(8, max(1, (torch.get_num_threads() or 8))))

    # Part A: Zero-shot evaluation on 2,000 images (4 per class across all 500 classes 00500..00999)
    manifest = json.loads((IMAGENET_500_DIR / "manifest.json").read_text(encoding="utf-8"))
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    class _ManifestDS(torch.utils.data.Dataset):
        def __init__(self, items, root_dir, tf):
            self.items = items
            self.root_dir = Path(root_dir)
            self.tf = tf

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            rec = self.items[idx]
            im = Image.open(self.root_dir / rec["rel_path"]).convert("RGB")
            return self.tf(im), int(rec["imagenet1k_idx"])

    ds500 = _ManifestDS(manifest, IMAGENET_500_DIR, eval_tf)
    loader500 = DataLoader(ds500, batch_size=32, shuffle=False, num_workers=0)

    zeroshot_results = []
    for m_name, builder in [
        ("MobileNetV3-Large (IMAGENET1K_V2)", lambda: models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)),
        ("ResNet-50 (IMAGENET1K_V2)", lambda: models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)),
    ]:
        print(f"  Zero-shot ImageNet-500 evaluation: {m_name} on {len(ds500)} images...")
        net = builder().to(device).eval()
        top1_correct = 0
        top5_correct = 0
        total = 0
        t0 = time.perf_counter()
        with torch.no_grad():
            for xb, yb in loader500:
                xb, yb = xb.to(device), yb.to(device)
                logits = net(xb)
                _, top5 = logits.topk(5, dim=1)
                top1_correct += int((top5[:, 0] == yb).sum().item())
                top5_correct += int((top5 == yb.unsqueeze(1)).any(dim=1).sum().item())
                total += yb.size(0)
        elapsed = time.perf_counter() - t0
        rec = {
            "model": m_name,
            "num_classes_evaluated": 500,
            "num_images": total,
            "top1_accuracy": round(top1_correct / total, 4),
            "top5_accuracy": round(top5_correct / total, 4),
            "elapsed_sec": round(elapsed, 2),
            "throughput_imgs_per_sec": round(total / elapsed, 2),
        }
        print(f"    -> Top-1={rec['top1_accuracy']:.4f}, Top-5={rec['top5_accuracy']:.4f}, {rec['throughput_imgs_per_sec']} img/s")
        zeroshot_results.append(rec)

    # Part B: Fine-grained 23-class road-vehicle & traffic transfer learning (MobileNetV3-Large)
    print("\n  Fine-tuning MobileNetV3-Large on 23 Road-Vehicle & Traffic Classes from ImageNet...")
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds_train = datasets.ImageFolder(IMAGENET_VEH_DIR / "train", transform=train_tf)
    ds_val = datasets.ImageFolder(IMAGENET_VEH_DIR / "val", transform=eval_tf)
    ds_test = datasets.ImageFolder(IMAGENET_VEH_DIR / "test", transform=eval_tf)

    tl_train = DataLoader(ds_train, batch_size=16, shuffle=True, num_workers=0)
    tl_val = DataLoader(ds_val, batch_size=32, shuffle=False, num_workers=0)
    tl_test = DataLoader(ds_test, batch_size=32, shuffle=False, num_workers=0)

    net_ft = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    # Freeze early feature blocks; fine-tune last 3 inverted residual blocks + classifier head
    for param in net_ft.features[:-3].parameters():
        param.requires_grad = False
    in_feats = net_ft.classifier[-1].in_features
    net_ft.classifier[-1] = nn.Linear(in_feats, len(ds_train.classes))
    net_ft = net_ft.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, net_ft.parameters()), lr=5e-4, weight_decay=1e-4)
    epochs = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_val_acc = -1.0
    best_ckpt = MODELS_OBJ_DIR / "imagenet_vehicle23_mobilenetv3.pt"

    for ep in range(1, epochs + 1):
        net_ft.train()
        tr_loss, tr_ok, tr_tot = 0.0, 0, 0
        t_ep = time.perf_counter()
        for xb, yb in tl_train:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = net_ft(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * yb.size(0)
            tr_ok += int((out.argmax(1) == yb).sum().item())
            tr_tot += yb.size(0)
        scheduler.step()

        net_ft.eval()
        va_loss, va_ok, va_tot = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in tl_val:
                xb, yb = xb.to(device), yb.to(device)
                out = net_ft(xb)
                loss = criterion(out, yb)
                va_loss += float(loss.item()) * yb.size(0)
                va_ok += int((out.argmax(1) == yb).sum().item())
                va_tot += yb.size(0)

        va_acc = va_ok / va_tot
        ep_row = {
            "epoch": ep,
            "train_loss": round(tr_loss / tr_tot, 4),
            "train_acc": round(tr_ok / tr_tot, 4),
            "val_loss": round(va_loss / va_tot, 4),
            "val_acc": round(va_acc, 4),
            "epoch_sec": round(time.perf_counter() - t_ep, 2),
        }
        history.append(ep_row)
        print(f"    Epoch {ep}/{epochs}: train_acc={ep_row['train_acc']:.4f}, val_acc={ep_row['val_acc']:.4f}, val_loss={ep_row['val_loss']:.4f}")
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({"model_state": net_ft.state_dict(), "classes": ds_train.classes}, best_ckpt)

    # Final evaluation on untouched test split
    ckpt = torch.load(best_ckpt, map_location=device)
    net_ft.load_state_dict(ckpt["model_state"])
    net_ft.eval()
    y_true, y_pred = [], []
    top5_ok = 0
    with torch.no_grad():
        for xb, yb in tl_test:
            xb = xb.to(device)
            logits = net_ft(xb).cpu()
            _, top5 = logits.topk(5, dim=1)
            top5_ok += int((top5 == yb.unsqueeze(1)).any(dim=1).sum().item())
            y_true.extend(yb.numpy().tolist())
            y_pred.extend(logits.argmax(1).numpy().tolist())

    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    test_acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    cm = confusion_matrix(y_true, y_pred).tolist()
    per_cls = classification_report(y_true, y_pred, target_names=ds_train.classes, output_dict=True, zero_division=0)

    print(f"    -> Untouched Vehicle-23 Test Top-1={test_acc:.4f}, Top-5={top5_ok/len(y_true):.4f}, Macro-F1={f1_mac:.4f}")

    payload = {
        "zero_shot_500_class_benchmark": zeroshot_results,
        "transfer_learning_23_vehicle_classes": {
            "backbone": "MobileNetV3-Large (IMAGENET1K_V2)",
            "num_classes": len(ds_train.classes),
            "classes": ds_train.classes,
            "train_images": len(ds_train),
            "val_images": len(ds_val),
            "test_images": len(ds_test),
            "epochs": epochs,
            "best_val_acc": round(best_val_acc, 4),
            "test_top1_acc": round(test_acc, 4),
            "test_top5_acc": round(top5_ok / len(y_true), 4),
            "test_macro_precision": round(float(p_mac), 4),
            "test_macro_recall": round(float(r_mac), 4),
            "test_macro_f1": round(float(f1_mac), 4),
            "history": history,
            "confusion_matrix": cm,
            "per_class_report": per_cls,
            "checkpoint": str(best_ckpt.relative_to(ROOT)),
        },
    }
    (METRICS_DIR / "imagenet_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_coco_benchmark()
    run_imagenet_experiments()

# VisionGuard AI — Public Model Distribution Plan & Manifest

Status: **Planned (Publication Paused Pending Phase E Remediation Review)**  
Machine-readable manifest: [`local_engine/model_manifest.json`](../local_engine/model_manifest.json)

## 1. Repository & Hosting Audit

Before publishing any public Local Engine release assets or frontend download links, the repository remotes were audited:

| Remote | Repository URL | Unauthenticated HTTP Check | Releases | Status |
| :--- | :--- | :--- | :--- | :--- |
| `origin` | `https://github.com/bandilakshminath26-lang/Vision-AI-Intelligent-AI-Surveillance-Traffic-Analytics-System` | HTTP `200` (Public) | `0` (`[]`) | Ready for public GitHub Releases |
| `visionguard` | `https://github.com/bandilakshminath26-lang/visionguard-intelligent-surveillance` | HTTP `404` (Private or missing) | N/A | **Blocker if linked publicly** |

**Rule observed in this phase:** No GitHub Releases were published, no releases were uploaded, and no placeholder download URLs were fabricated into [`frontend/`](../frontend/) or [`local_engine/model_manifest.json`](../local_engine/model_manifest.json).

**Recommended hosting strategy (zero cloud hosting cost):**
1. Resolve the `visionguard` remote visibility or standardize public visitors on `origin`.
2. Attach two immutable assets to a tagged GitHub Release on that public repository (single-file limit on GitHub Releases is 2 GiB, whereas the entire 14-file production model set is **~194.32 MiB**):
   - `visionguard-local-engine-source.zip` (excludes `.venv*`, `datasets/`, `evaluation/`, `results/`, `.env*`, `*.db`, and experimental models).
   - `visionguard-production-models-v1.tar.gz` + `SHA256SUMS.txt` containing ONLY the curated runtime models listed in Section 2 below.
3. Mirror or fallback-fetch `UVH-26-MV-YOLOv11-S.pt` directly from Hugging Face (`iisc-aim/UVH-26`), which `scripts/verify_cloud_models.py --download-uvh26` already supports.

---

## 2. Exact Runtime Model Inventory & SHA-256 Checksums

All byte counts and SHA-256 digests were computed directly from verified local production files without regenerating or overwriting any weights.

### 2.1 Mandatory Core Production Models (9 files — 107,476,883 bytes / ~102.50 MiB)

| Relative Path | Size (Bytes) | SHA-256 | Role & Source / License |
| :--- | ---: | :--- | :--- |
| `models/object_detection/yolo26n.pt` | 5,544,453 | `9B09CC8BF347F0FC8A5F7657480587F25DB09B34BF33B0652110FB03A8AD4FEF` | General object/person PyTorch weights (`AGPL-3.0`, Ultralytics) |
| `models/object_detection/yolo26n_640_openvino_model/yolo26n.xml` | 364,755 | `71CA8586C3C14DA217D26B6732BD2D57852325A497E4026271955E65ED1B71CB` | Balanced YOLO26n OpenVINO FP16 IR graph (`AGPL-3.0` derivative) |
| `models/object_detection/yolo26n_640_openvino_model/yolo26n.bin` | 9,736,752 | `88E7BD3CDFA8D1859C5A4DED9364CF520916ACEEC482266031B42D4F53657F37` | Balanced YOLO26n OpenVINO FP16 IR weights (`AGPL-3.0` derivative) |
| `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt` | 57,142,241 | `12DBEB8F6FA207D19446FA652FC4313359FBEC267027C8C01641004DCF1D0150` | Indian 14-class vehicle detector ([Hugging Face `iisc-aim/UVH-26`](https://huggingface.co/iisc-aim/UVH-26/resolve/main/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt), `Apache-2.0`; runs via `ultralytics` `AGPL-3.0`) |
| `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S_640_openvino_model/UVH-26-MV-YOLOv11-S.xml` | 413,510 | `2F7D9C2ECB5B9E32CA7A02D58A496A0F244D39F4D6F7C39176B8884F063C8AFB` | UVH-26 OpenVINO FP16 IR graph (`Apache-2.0` derivative) |
| `models/uvh26/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S_640_openvino_model/UVH-26-MV-YOLOv11-S.bin` | 18,887,184 | `3C28707E55510BD43783EE05AF78B7EA0CD956500B2C679B21BC0803C681AFCE` | UVH-26 OpenVINO FP16 IR weights (`Apache-2.0` derivative) |
| `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best.pt` | 5,422,341 | `1363BB933F18DC5E5F18322F69870B85229CDEB79903905EAB6A4965B3FD7321` | Production ANPR plate detector PyTorch checkpoint (project-trained; runs via `ultralytics` `AGPL-3.0`) |
| `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best_416_openvino_model/best.xml` | 363,895 | `7342A8C514A1A3445263B8FAC76AD3F11671713AB36264E44840DD92E18DDEEF` | Production ANPR OpenVINO FP16 IR graph (project-owned) |
| `models/number_plate/experiments/exp5_yolo26n_416_sgd/weights/best_416_openvino_model/best.bin` | 9,601,752 | `04458810D9F148A94060F27B705E3ABB507E71A68381D6D8067E9558A785C646` | Production ANPR OpenVINO FP16 IR weights (project-owned) |

### 2.2 Optional Enhanced Production Models (5 files — 96,284,280 bytes / ~91.82 MiB)

| Relative Path | Size (Bytes) | SHA-256 | Role & Source / License |
| :--- | ---: | :--- | :--- |
| `models/object_detection/yolo26s.pt` | 20,422,725 | `646F8BC3FE0A656803D95C294F7852321748CB29D13466A1AF8862E2DB384A1B` | High-Accuracy preset general detector (`AGPL-3.0`, Ultralytics) |
| `models/object_detection/yolo26s_640_openvino_model/yolo26s.xml` | 365,501 | `C4639D28F898C2ADCB562D84932D825CE655E49739F22E2D4FB92834A9E94BDB` | YOLO26s OpenVINO FP16 IR graph (`AGPL-3.0` derivative) |
| `models/object_detection/yolo26s_640_openvino_model/yolo26s.bin` | 38,085,584 | `BDA4C7CF861FA477B22BC40E061B92A7D1FC9C88961D0D1A1961935B4E76BB6A` | YOLO26s OpenVINO FP16 IR weights (`AGPL-3.0` derivative) |
| `models/number_plate/best.pt` | 20,275,333 | `5AF05BED92129D9A81FC75893C55618457C8D4C5C3FA35FB243D6517AD7456AE` | Secondary / Accuracy ANPR fallback detector (project-owned) |
| `models/object_detection/imagenet_vehicle23_mobilenetv3.pt` | 17,135,137 | `EFAC65F947426DAE3E88C04B2B4343F4D9FFF43CEDACEE1F957F606C36EFC31D` | Fine-grained 23-class MobileNetV3 attribute CNN (`['classes', 'model_state']`; ImageNet-subset trained — verify commercial rights if redistributing commercially) |

### 2.3 Pip-Bundled OCR Runtime Models (`rapidocr-onnxruntime>=1.3.0`, `Apache-2.0`)

Automatically installed inside `site-packages/rapidocr_onnxruntime/models/` (16,189,007 bytes total); OpenVINO converts them into FP16 IR locally on first GPU init without extra downloads:

| Filename | Size (Bytes) | SHA-256 |
| :--- | ---: | :--- |
| `ch_PP-OCRv4_det_infer.onnx` | 4,745,517 | `D2A7720D45A54257208B1E13E36A8479894CB74155A5EFE29462512D42F49DA9` |
| `ch_PP-OCRv4_rec_infer.onnx` | 10,857,958 | `48FC40F24F6D2A207A2B1091D3437EB3CC3EB6B676DC3EF9C37384005483683B` |
| `ch_ppocr_mobile_v2.0_cls_infer.onnx` | 585,532 | `E47ACEDF663230F8863FF1AB0E64DD2D82B838FCEB5957146DAB185A89D6215C` |

---

## 3. Licensing & Compliance Summary

| Component | Package / Source | License | Redistribution / Commercial Implication |
| :--- | :--- | :--- | :--- |
| Local Engine YOLO runtime | `ultralytics 8.4.226` | **AGPL-3.0** | Distributing the Local Engine triggers AGPL-3.0 source availability obligations for combined works unless an Ultralytics Enterprise license is held. |
| UVH-26 Vehicle Weights | `iisc-aim/UVH-26` | **Apache-2.0** | Permissive weight redistribution with attribution. |
| PP-OCRv4 Runtime | `rapidocr-onnxruntime 1.4.4` | **Apache-2.0** | Permissive redistribution with attribution. |
| Intel Inference Engine | `openvino 2026.5.0` | **Apache-2.0** | Permissive redistribution with attribution. |
| ONNX / PyTorch Runtime | `onnxruntime 1.32.0`, `torch`, `torchvision` | **MIT / BSD / Apache-2.0** | Standard open-source attribution. |
| Custom 23-Class CNN | `imagenet_vehicle23_mobilenetv3.pt` | ImageNet-subset derived | No embedded commercial license metadata; mark research/non-commercial unless ImageNet subset licensing is cleared. |

---

## 4. Explicit Public Bundle Exclusions

The following directories and file classes **must never be bundled** into public Vercel builds, Local Engine archives, or public model downloads:

- `evaluation/` (including frozen Phase 6 ground truth and all **71** integrity-protected artifacts in `FINAL_INTEGRITY_MANIFEST.json`)
- `datasets/` (uploaded user media, COCO/ImageNet/ANPR datasets, `private_storage`)
- `models/benchmarks/` and superseded ANPR training runs (`exp1`–`exp4`, `exp6`)
- `results/` (rendered videos, metrics plots, temporary captures)
- `.venv/`, `.venv*/`, `*.db`, `.env*`, cloud credentials (`SUPABASE_SERVICE_ROLE_KEY`, `R2_*`)

Note: Root [`.vercelignore`](../.vercelignore) already excludes `models/`, `datasets/`, `evaluation/`, `results/`, `local_engine/`, `frontend/node_modules/`, and `frontend/dist/`, and [`.gitignore`](../.gitignore) excludes binary weights (`*.pt`, `*.onnx`, `*.bin`, `*.xml`).

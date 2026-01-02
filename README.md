# MobileNetV3 Detection (YOLOv8 Labels)

This repository provides three detection pipelines built on TorchVision:

- **Faster R-CNN + MobileNetV3-FPN** (baseline CPU-friendly pipeline with multi-scale support)
- **SSDLite + MobileNetV3 (QAT → ONNX(Q/DQ) → TensorRT INT8)** for high-throughput GPU inference
- **RetinaNet + MobileNetV3 (QAT → ONNX)** for deployment via ONNXRuntime/OpenVINO

Chinese documentation: [`README.zh-CN.md`](README.zh-CN.md).

## Project Layout

- [`mnv3/`](mnv3/) - Faster R-CNN + MobileNetV3-{Large|Small}-FPN training/eval/infer
- [`qat_trt/`](qat_trt/) - QAT + ONNX(Q/DQ) + TensorRT INT8 (SSDLite/RetinaNet)
- [`docs/`](docs/) - community docs
- [`README.zh-CN.md`](README.zh-CN.md) - Chinese top-level guide

## Requirements

Baseline:
- Python 3.8+
- PyTorch 1.10+
- torchvision

```bash
pip install torch torchvision
```

Optional:
- `pycocotools` for mAP evaluation
- `onnxruntime-gpu` for ORT CUDA inference
- `tensorrt` + `pycuda` for TRT

## Dataset Format (YOLOv8)

```
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Label format (per line):

```
class cx cy w h
```

- normalized coords in [0, 1]
- class id starts from 0

Multi-class note:
- YOLO labels must be in [0, K-1]
- use `--num_classes K` in training
- dataset loader adds +1 internally, so final labels are [1, K] and 0 is background

Single-class note (Faster R-CNN):
- keep labels as 0
- use `--num_classes 2` (background + 1 class)

## Quick Start (Faster R-CNN + MobileNetV3)

```bash
export PYTHONPATH=mnv3/src
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --backbone large \
  --img_size 640 \
  --epochs 50 \
  --batch_size 4 \
  --output_dir ./det_checkpoints
```

Backbone:
- `--backbone large` (default)
- `--backbone small` (lighter)

Freeze BN (recommended for small batch / multi-scale):

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --freeze_bn \
  --output_dir ./det_checkpoints
```

Multi-scale:

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --img_size 640 \
  --multi_scale --ms_min 480 --ms_max 800 --ms_step 32 \
  --epochs 50 \
  --batch_size 4 \
  --output_dir ./det_checkpoints
```

More details (mAP, inference, ONNX/ORT/OpenVINO):
- [`mnv3/README.md`](mnv3/README.md)
- [`mnv3/README.zh-CN.md`](mnv3/README.zh-CN.md)

## QAT + TRT Pipelines

### SSDLite (TRT INT8, fixed 320)

- QAT → ONNX(Q/DQ) → TRT INT8
- SSDLite320 is fixed at 320, keep `--img_size 320`
- Use RAW ONNX export and run NMS in Python for TRT stability

Guides:
- [`qat_trt/ssdlite/README.md`](qat_trt/ssdlite/README.md)
- [`qat_trt/ssdlite/README.zh-CN.md`](qat_trt/ssdlite/README.zh-CN.md)

### RetinaNet (ONNX only)

- QAT → ONNX (deployment via ORT/OpenVINO)
- TensorRT engine build is unstable on 10.14 (known internal errors)

Guides:
- [`qat_trt/retinanet/README.md`](qat_trt/retinanet/README.md)
- [`qat_trt/retinanet/README.zh-CN.md`](qat_trt/retinanet/README.zh-CN.md)

## Training Tips (Baseline)

Healthy loss range (fixed 640, Freeze BN, stable training):
- train_loss: 0.15 ~ 0.25
- val_loss: 0.20 ~ 0.35

Multi-scale fine-tune strategy:
1) Stage 1: fixed 640, Freeze BN, train to converge
2) Stage 2: fixed 640, Freeze BN, stabilize
3) Stage 3: multi-scale (480-800), lower LR fine-tune

Rule of thumb:
- small batch + multi-scale + BN = instability
- fix with Freeze BN + single-scale convergence, then multi-scale

## Known Issues

- **RetinaNet + TRT** on 10.14 often fails during engine build; use ORT/OpenVINO or SSDLite TRT.
- **SSDLite320** is fixed input size; using 640 will cause incorrect boxes unless the model is rebuilt.
- **ORT CUDA** requires CUDA 12 + cuDNN 9; CUDA 13 users should use CPU ORT or install CUDA 12 runtime libs.

## License

MIT License. See [`LICENSE`](LICENSE).

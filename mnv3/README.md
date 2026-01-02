# Faster R-CNN + MobileNetV3 

This directory contains the Faster R-CNN + MobileNetV3-Large-FPN pipeline using
YOLOv8 labels, with multi-scale training support.

## Project Layout

- `scripts/`：train/eval/infer entrypoints
- `src/mnv3_det/`：dataset, transforms, utilities

## Requirements

- Python 3.8+
- PyTorch 1.10+
- torchvision

```bash
pip install torch torchvision
```

## Setup

```bash
export PYTHONPATH=mnv3/src
```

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

Create directories:

```bash
mkdir -p dataset/images/train dataset/images/val dataset/labels/train dataset/labels/val
```

Label line format:
```
class cx cy w h
```
- normalized coords in [0, 1]
- class id starts from 0

## Model Architecture

The pipeline uses TorchVision Faster R-CNN with a MobileNetV3 backbone and FPN:

```
Input (3xHxW)
  -> MobileNetV3-{Large|Small} backbone
  -> FPN (multi-scale features)
  -> RPN (region proposals)
  -> ROIAlign
  -> Box Head (classification + bbox regression)
Outputs: boxes, scores, labels
```

## Train

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --epochs 50 \
  --batch_size 4 \
  --output_dir ./det_checkpoints
```

Backbone options:
- `--backbone large` (default): MobileNetV3-Large-FPN
- `--backbone small`: MobileNetV3-Small-FPN (lighter, lower accuracy)

Multi-scale training:

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --multi_scale --ms_min 480 --ms_max 800 --ms_step 32 \
  --epochs 50 \
  --batch_size 4 \
  --output_dir ./det_checkpoints
```

Freeze BN (recommended for small batch / multi-scale):

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --backbone large \
  --freeze_bn
```

Early stopping:

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --early_stop_patience 10 \
  --early_stop_min_delta 1e-4
```

## Evaluate (mAP)

Requires `pycocotools`:

```bash
pip install pycocotools
```

```bash
python mnv3/scripts/eval.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --checkpoint ./det_checkpoints/model_last.pth \
  --split val
```

## Inference

```bash
python mnv3/scripts/infer.py \
  --input /path/to/image_or_dir \
  --output_dir ./det_outputs \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --checkpoint ./det_checkpoints/model_last.pth
```

Notes:
- Multi-scale is enabled via `--multi_scale`.

## Export ONNX

```bash
python mnv3/scripts/export_onnx.py \
  --checkpoint ./det_checkpoints/model_last.pth \
  --output ./mnv3/fasterrcnn_mnv3.onnx \
  --num_classes 1 \
  --backbone large \
  --img_size 640
```

Fixed-size outputs (static):

```bash
python mnv3/scripts/export_onnx.py \
  --checkpoint ./det_checkpoints/model_last.pth \
  --output ./mnv3/fasterrcnn_mnv3_topk100.onnx \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --topk 100
```

For dynamic axes export (experimental):

```bash
python mnv3/scripts/export_onnx.py \
  --checkpoint ./det_checkpoints/model_last.pth \
  --output ./mnv3/fasterrcnn_mnv3_dynamic.onnx \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --dynamic
```

## ONNXRuntime (CUDA) Inference

Requires `onnxruntime-gpu`:

```bash
pip install onnxruntime-gpu
```

Notes:
- ONNXRuntime GPU currently expects CUDA 12 + cuDNN 9. If you are on CUDA 13, you will see errors like `libcublasLt.so.12 not found`.
- In that case, either install CUDA 12 runtime libraries, or use CPU-only ORT (`pip install onnxruntime`).

```bash
python mnv3/scripts/infer_onnxruntime.py \
  --model ./mnv3/fasterrcnn_mnv3.onnx \
  --input /path/to/image_or_dir \
  --output_dir ./onnx_outputs \
  --img_size 640
```

## OpenVINO Inference

```bash
pip install openvino
```

```bash
python mnv3/scripts/infer_openvino.py \
  --model ./mnv3/fasterrcnn_mnv3.onnx \
  --input /path/to/image_or_dir \
  --output_dir ./openvino_outputs \
  --img_size 640 \
  --device CPU
```

## Training Tips

Healthy loss range (fixed 640, Freeze BN, after convergence):
- train_loss: 0.15 ~ 0.25
- val_loss: 0.20 ~ 0.35 (slightly higher than train is normal)

Multi-scale fine-tune strategy (recommended):
1) Stage 1: fixed 640, Freeze BN, train to converge
2) Stage 2: fixed 640, Freeze BN, continue to stabilize
3) Stage 3: enable multi-scale (480-800), lower LR for fine-tuning

Rule of thumb:
- small batch + multi-scale + BN = instability
- fix it with Freeze BN + single-scale convergence, then multi-scale fine-tune

# RetinaNet + MobileNetV3 QAT

This path trains RetinaNet with QAT and exports ONNX. In our tests, TensorRT
engine build for RetinaNet was not stable, so TRT commands are removed here.
Use ONNXRuntime or OpenVINO for inference if you need deployment.

中文说明见 `README.zh-CN.md`。

## Network Architecture

This pipeline uses TorchVision RetinaNet + MobileNetV3-FPN:

```
Input (3xHxW)
  -> MobileNetV3 backbone
  -> FPN (multi-scale features)
  -> RetinaNet heads (classification + bbox regression)
  -> AnchorGenerator
  -> Decode + NMS / postprocess
Outputs: boxes, scores, labels
```

## Train (QAT)

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --img_size 640 \
  --epochs 50 \
  --batch_size 8 \
  --output_dir ./qat_trt/retinanet/checkpoints
```

Freeze BN:

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --freeze_bn
```

Early stopping:

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --early_stop_patience 10 \
  --early_stop_min_delta 1e-4
```

## Export ONNX (Q/DQ)

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/export_onnx.py \
  --checkpoint ./qat_trt/retinanet/checkpoints/model_last.pth \
  --output ./qat_trt/retinanet/retinanet_qat_topk100.onnx \
  --num_classes 1 \
  --img_size 640 \
  --topk 100
```

## Export ONNX (Float, Recommended)

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/export_onnx.py \
  --checkpoint ./qat_trt/retinanet/checkpoints/model_last.pth \
  --output ./qat_trt/retinanet/retinanet_fp32.onnx \
  --num_classes 1 \
  --img_size 640 \
  --topk 100 \
  --float_export
```

## Inference (ONNXRuntime)

```bash
pip install onnxruntime-gpu
```

```bash
export PYTHONPATH=mnv3/src:.
python mnv3/scripts/infer_onnxruntime.py \
  --model ./qat_trt/retinanet/retinanet_fp32.onnx \
  --input /path/to/image_or_dir \
  --output_dir ./qat_trt/retinanet/onnx_outputs \
  --img_size 640 \
  --device cpu
```

## Notes / Known Issues

- RetinaNet + TensorRT 10.14 was not stable in our tests (internal builder errors).
  Use ONNXRuntime or OpenVINO instead, or switch to the SSDLite TRT pipeline.
- If ORT CUDA fails with `libcublasLt.so.12 not found`, your environment is missing
  CUDA 12 + cuDNN 9 runtime libs; use CPU ORT (`pip install onnxruntime`) instead.
- `--input /path/to/image_or_dir` is a placeholder and must be replaced.
- ONNXRuntime GPU currently targets CUDA 12 + cuDNN 9. If you are on CUDA 13,
  use the CPU build or install CUDA 12 runtime libs.
- Labels: RetinaNet expects 0-based labels. Our dataset loader is 1-based for
  Faster R-CNN; the training script offsets labels internally.
- `mobilenet_backbone` missing in torchvision will fall back to a single-feature
  backbone (lower accuracy).

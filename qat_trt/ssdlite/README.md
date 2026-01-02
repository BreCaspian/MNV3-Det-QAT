# SSDLite + MobileNetV3 QAT -> ONNX -> TRT

This pipeline keeps the current CPU multi-scale version intact and adds a QAT path
for TRT INT8 inference on GPU. Input size is fixed (SSDLite320 uses 320).

中文说明见 `README.zh-CN.md`。

## Network Architecture

This pipeline uses TorchVision SSDLite + MobileNetV3-Large:

```
Input (3x320x320)
  -> MobileNetV3-Large backbone (feature extractor)
  -> SSDLite extra feature blocks
  -> SSD heads (classification + bbox regression)
  -> DefaultBoxGenerator (anchors)
  -> NMS / postprocess
Outputs: boxes, scores, labels
```

Notes:
- RAW export (`--raw`) outputs `cls_logits / bbox_regression / anchors` only, and
  NMS runs in Python.

## Train (QAT)

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --weights none \
  --img_size 320 \
  --epochs 50 \
  --batch_size 8 \
  --output_dir ./qat_trt/ssdlite/checkpoints
```

Freeze BN:

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --weights none \
  --freeze_bn
```

Early stopping:

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --weights none \
  --early_stop_patience 10 \
  --early_stop_min_delta 1e-4
```

Resume (model only, ignore optimizer state):

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --weights none \
  --resume ./qat_trt/ssdlite/checkpoints/model_last.pth \
  --resume_model_only
```

## Export ONNX (Q/DQ)

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/export_onnx.py \
  --checkpoint ./qat_trt/ssdlite/checkpoints/model_last.pth \
  --output ./qat_trt/ssdlite/ssdlite_qat.onnx \
  --num_classes 2 \
  --weights none \
  --img_size 320
```

## Export ONNX (RAW, no NMS, TRT-friendly)

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/export_onnx.py \
  --checkpoint ./qat_trt/ssdlite/checkpoints/model_last.pth \
  --output ./qat_trt/ssdlite/ssdlite_qat_raw.onnx \
  --num_classes 2 \
  --weights none \
  --img_size 320 \
  --raw
```

## Build TRT Engine (INT8)

Example with `trtexec`:

```bash
trtexec \
  --onnx=./qat_trt/ssdlite/ssdlite_qat_raw.onnx \
  --saveEngine=./qat_trt/ssdlite/ssdlite_qat_int8.engine \
  --fp16 --int8
```

## TRT Inference

Requires `pycuda`:

```bash
pip install pycuda
```

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/trt_infer.py \
  --engine ./qat_trt/ssdlite/ssdlite_qat_int8.engine \
  --input /path/to/image_or_dir \
  --img_size 320 \
  --output_dir ./qat_trt/ssdlite/trt_outputs
```

## TRT mAP Evaluation

Requires `pycuda` and `pycocotools`:

```bash
pip install pycuda pycocotools
```

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/trt_eval.py \
  --engine ./qat_trt/ssdlite/ssdlite_qat_int8.engine \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --img_size 320
```

Notes:
- YOLO labels are `0..K-1`. This dataset adds `+1`, so pass `--num_classes K+1`
  (single-class example above uses `2`).
- If you set `--weights default`, `num_classes` must be `91` (COCO). For custom
  classes, use `--weights none`.
- If you change `--freeze_bn`, batch size, or optimizer settings, use
  `--resume_model_only` to avoid optimizer state mismatches.
- TRT prefers the RAW export (`--raw`) so that NMS runs in Python. The postprocess
  ONNX often fails to build in TRT due to data-dependent shapes.
- SSDLite320 has a fixed internal size (320). Using `--img_size 640` will produce
  incorrect box coordinates. Keep `--img_size 320` unless you rework the model.
- For maximum performance, keep input size fixed and avoid dynamic shapes.

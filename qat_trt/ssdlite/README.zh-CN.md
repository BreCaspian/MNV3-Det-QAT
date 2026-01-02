# SSDLite + MobileNetV3 QAT -> ONNX -> TRT

该链路面向 TRT INT8 推理，输入尺寸固定（SSDLite320 固定 320）。

## 网络架构

本流程使用 TorchVision 的 SSDLite + MobileNetV3-Large：

```
Input (3x320x320)
  -> MobileNetV3-Large backbone (feature extractor)
  -> SSDLite extra feature blocks
  -> SSD heads (classification + bbox regression)
  -> DefaultBoxGenerator (anchors)
  -> NMS / postprocess
Outputs: boxes, scores, labels
```

说明：
- RAW 导出（`--raw`）只输出 `cls_logits / bbox_regression / anchors`，NMS 在 Python 端完成。

## 训练（QAT）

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

冻结 BN：

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --weights none \
  --freeze_bn
```

早停策略：

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --weights none \
  --early_stop_patience 10 \
  --early_stop_min_delta 1e-4
```

仅加载模型继续训练（忽略优化器状态）：

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --weights none \
  --resume ./qat_trt/ssdlite/checkpoints/model_last.pth \
  --resume_model_only
```

## 导出 ONNX（Q/DQ）

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/ssdlite/export_onnx.py \
  --checkpoint ./qat_trt/ssdlite/checkpoints/model_last.pth \
  --output ./qat_trt/ssdlite/ssdlite_qat.onnx \
  --num_classes 2 \
  --weights none \
  --img_size 320
```

## 导出 ONNX（RAW，无 NMS，TRT 友好）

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

## 构建 TRT 引擎（INT8）

```bash
trtexec \
  --onnx=./qat_trt/ssdlite/ssdlite_qat_raw.onnx \
  --saveEngine=./qat_trt/ssdlite/ssdlite_qat_int8.engine \
  --fp16 --int8
```

## TRT 推理

需要 `pycuda`：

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

## TRT mAP 评估

需要 `pycuda` 和 `pycocotools`：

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

说明：
- YOLO 标签为 `0..K-1`。数据集会自动 `+1`，因此请传入 `--num_classes K+1`
  （单类别示例为 `2`）。
- 如果使用 `--weights default`，`num_classes` 必须为 `91`（COCO）。自定义类别请用
  `--weights none`。
- 若更改了 `--freeze_bn`、batch size 或优化器设置，请使用 `--resume_model_only`
  避免优化器状态不匹配报错。
- TRT 推荐使用 RAW 导出（`--raw`），NMS 放到 Python 端。带后处理的 ONNX
  在 TRT 中常因 data-dependent shape 构建失败。
- SSDLite320 内部固定 320，使用 `--img_size 640` 会导致框坐标错误。
  若需 640，必须重建模型结构与 anchors。
- 为最大化性能，建议固定输入尺寸并避免动态 shape。

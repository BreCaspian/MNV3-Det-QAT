# RetinaNet + MobileNetV3 QAT

该链路用于 RetinaNet 的 QAT 训练和 ONNX 导出。我们在实际测试中发现
RetinaNet 的 TensorRT 引擎构建不稳定，因此本文档不再提供 TRT 命令。
如需部署，请使用 ONNXRuntime 或 OpenVINO，或改用 SSDLite 的 TRT 路线。

## 网络架构

本流程使用 TorchVision 的 RetinaNet + MobileNetV3-FPN：

```
Input (3xHxW)
  -> MobileNetV3 backbone
  -> FPN (multi-scale features)
  -> RetinaNet heads (classification + bbox regression)
  -> AnchorGenerator
  -> Decode + NMS / postprocess
Outputs: boxes, scores, labels
```

## 训练（QAT）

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

冻结 BN：

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --freeze_bn
```

早停策略：

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/train_qat.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --early_stop_patience 10 \
  --early_stop_min_delta 1e-4
```

## 导出 ONNX（Q/DQ）

```bash
export PYTHONPATH=mnv3/src:.
python qat_trt/retinanet/export_onnx.py \
  --checkpoint ./qat_trt/retinanet/checkpoints/model_last.pth \
  --output ./qat_trt/retinanet/retinanet_qat_topk100.onnx \
  --num_classes 1 \
  --img_size 640 \
  --topk 100
```

## 导出 ONNX（浮点图，推荐部署）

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

## 推理（ONNXRuntime）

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

## 注意事项与常见问题

- RetinaNet + TensorRT 10.14 在测试中经常构建失败（内部错误）。建议使用
  ONNXRuntime 或 OpenVINO，或改用 SSDLite 的 TRT 路线。
- 如果 ORT CUDA 报错 `libcublasLt.so.12 not found`，说明当前环境缺少 CUDA 12 +
  cuDNN 9 运行库；可改用 CPU 版 ORT（`pip install onnxruntime`）。
- `--input /path/to/image_or_dir` 是占位路径，需替换为实际图片或目录。
- RetinaNet 期望 0-based 标签。当前训练脚本会自动将数据集标签转为 0-based。
- 若 torchvision 不包含 `mobilenet_backbone`，会退化为单层特征 backbone（精度下降）。
- ONNXRuntime GPU 依赖 CUDA 12 + cuDNN 9；CUDA 13 环境建议使用 CPU 版 ORT
  或安装 CUDA 12 运行库。

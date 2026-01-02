# Faster R-CNN + MobileNetV3

本目录提供 Faster R-CNN + MobileNetV3-Large-FPN 的训练、评估与推理流程，
支持多尺度训练，使用 YOLOv8 标注格式。

## 目录结构

- `scripts/`：训练/评估/推理入口
- `src/mnv3_det/`：数据集、增广、工具

## 环境依赖

- Python 3.8+
- PyTorch 1.10+
- torchvision

```bash
pip install torch torchvision
```

## 环境配置

```bash
export PYTHONPATH=mnv3/src
```

## 数据格式（YOLOv8）

```
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

创建目录：

```bash
mkdir -p dataset/images/train dataset/images/val dataset/labels/train dataset/labels/val
```

标注格式（每行）：
```
class cx cy w h
```
- 坐标归一化到 [0, 1]
- 类别 id 从 0 开始

单类别特别注意：
- YOLO 标签应为 0
- Faster R-CNN 需要 background 类，请将 `--num_classes` 设为 `2`

## 网络架构

本流程使用 TorchVision 的 Faster R-CNN + MobileNetV3 + FPN：

```
Input (3xHxW)
  -> MobileNetV3-{Large|Small} backbone
  -> FPN (multi-scale features)
  -> RPN (region proposals)
  -> ROIAlign
  -> Box Head (classification + bbox regression)
Outputs: boxes, scores, labels
```

## 训练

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

Backbone 选择：
- `--backbone large`（默认）：MobileNetV3-Large-FPN
- `--backbone small`：MobileNetV3-Small-FPN（更轻量，精度略低）

多尺度训练：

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

冻结 BN（小 batch / 多尺度推荐）：

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --backbone large \
  --freeze_bn
```

早停策略：

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --backbone large \
  --early_stop_patience 10 \
  --early_stop_min_delta 1e-4
```

## 评估（mAP）

需要 `pycocotools`：

```bash
pip install pycocotools
```

```bash
python mnv3/scripts/eval.py \
  --data_root /path/to/dataset \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --checkpoint ./det_checkpoints/model_last.pth
```

## 推理

```bash
python mnv3/scripts/infer.py \
  --input /path/to/image_or_dir \
  --output_dir ./det_outputs \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --checkpoint ./det_checkpoints/model_last.pth
```

说明：
- 多尺度通过 `--multi_scale` 开启。

## 导出 ONNX

```bash
python mnv3/scripts/export_onnx.py \
  --checkpoint ./det_checkpoints/model_last.pth \
  --output ./mnv3/fasterrcnn_mnv3.onnx \
  --num_classes 1 \
  --backbone large \
  --img_size 640
```

固定输出（静态）：

```bash
python mnv3/scripts/export_onnx.py \
  --checkpoint ./det_checkpoints/model_last.pth \
  --output ./mnv3/fasterrcnn_mnv3_topk100.onnx \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --topk 100
```

动态轴导出（实验性）：

```bash
python mnv3/scripts/export_onnx.py \
  --checkpoint ./det_checkpoints/model_last.pth \
  --output ./mnv3/fasterrcnn_mnv3_dynamic.onnx \
  --num_classes 1 \
  --backbone large \
  --img_size 640 \
  --dynamic
```

## ONNXRuntime（CUDA）推理

需要 `onnxruntime-gpu`：

```bash
pip install onnxruntime-gpu
```

说明：
- ONNXRuntime GPU 目前要求 CUDA 12 + cuDNN 9，如果你是 CUDA 13，会报 `libcublasLt.so.12 not found`。
- 解决办法：安装 CUDA 12 运行库，或改用 CPU 版 ORT（`pip install onnxruntime`）。

```bash
python mnv3/scripts/infer_onnxruntime.py \
  --model ./mnv3/fasterrcnn_mnv3.onnx \
  --input /path/to/image_or_dir \
  --output_dir ./onnx_outputs \
  --img_size 640
```

## OpenVINO 推理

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

## 训练建议

参考的健康区间（固定 640、冻结 BN、正常收敛后）：
- train_loss：0.15 ~ 0.25
- val_loss：0.20 ~ 0.35（略高于 train 属正常）

多尺度微调策略（推荐）：
1) 阶段 1：固定 640，冻结 BN，训练到收敛
2) 阶段 2：固定 640，冻结 BN，继续稳定
3) 阶段 3：开启多尺度（480–800），降低 LR 做微调

经验法则：
- 小 batch + 多尺度 + BN = 容易震荡
- 解决：冻结 BN + 先单尺度收敛，再多尺度微调

# MobileNetV3 Detection

本仓库提供三中检测网络（均基于 TorchVision）：

- **Faster R-CNN + MobileNetV3-FPN**（基础版，适合 CPU 训练与多尺度）
- **SSDLite + MobileNetV3（QAT → ONNX(Q/DQ) → TensorRT INT8）**（GPU 高吞吐）
- **RetinaNet + MobileNetV3（QAT → ONNX）**（推荐 ORT/OpenVINO 部署）

英文说明见 [`README.md`](README.md)。

## 项目结构

- [`mnv3/`](mnv3/)：Faster R-CNN + MobileNetV3-{Large|Small}-FPN 训练/评估/推理
- [`qat_trt/`](qat_trt/)：QAT + ONNX(Q/DQ) + TRT（SSDLite/RetinaNet）
- [`docs/`](docs/)：社区规范文档
- [`README.md`](README.md)：英文说明

## 环境依赖

基础依赖：
- Python 3.8+
- PyTorch 1.10+
- torchvision

```bash
pip install torch torchvision
```

可选依赖：
- `pycocotools`：mAP 评估
- `onnxruntime-gpu`：ORT CUDA 推理
- `tensorrt` + `pycuda`：TRT 推理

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

标注格式（每行）：

```
class cx cy w h
```

- 坐标归一化到 [0, 1]
- 类别 id 从 0 开始

多类别说明：
- YOLO 标注必须是 0 ~ K-1
- 训练参数为 `--num_classes K`
- 数据集内部会 +1，因此最终标签范围为 1 ~ K，0 保留为背景

单类别说明（Faster R-CNN）：
- 标签保持 0
- 训练时 `--num_classes 2`（背景 + 1 类）

## 快速开始（Faster R-CNN + MobileNetV3）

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

Backbone：
- `--backbone large`（默认）
- `--backbone small`（更轻量）

冻结 BN（小 batch / 多尺度推荐）：

```bash
python mnv3/scripts/train.py \
  --data_root /path/to/dataset \
  --num_classes 2 \
  --freeze_bn \
  --output_dir ./det_checkpoints
```

多尺度训练：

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

更多细节（mAP、推理、ONNX/ORT/OpenVINO）：
- [`mnv3/README.zh-CN.md`](mnv3/README.zh-CN.md)
- [`mnv3/README.md`](mnv3/README.md)

## QAT + TRT Pipelines

### SSDLite（TRT INT8，固定 320）

- QAT → ONNX(Q/DQ) → TRT INT8
- SSDLite320 固定输入 320，保持 `--img_size 320`
- TRT 推荐 RAW 导出，NMS 放到 Python 端

指南：
- [`qat_trt/ssdlite/README.zh-CN.md`](qat_trt/ssdlite/README.zh-CN.md)
- [`qat_trt/ssdlite/README.md`](qat_trt/ssdlite/README.md)

### RetinaNet（仅 ONNX）

- QAT → ONNX（推荐 ORT/OpenVINO 部署）
- TRT 10.14 上构建不稳定（内部错误）

指南：
- [`qat_trt/retinanet/README.zh-CN.md`](qat_trt/retinanet/README.zh-CN.md)
- [`qat_trt/retinanet/README.md`](qat_trt/retinanet/README.md)

## 训练建议（基础版）

参考健康区间（固定 640、冻结 BN、正常收敛后）：
- train_loss：0.15 ~ 0.25
- val_loss：0.20 ~ 0.35

多尺度微调策略：
1) 阶段 1：固定 640，冻结 BN，训练到收敛
2) 阶段 2：固定 640，冻结 BN，继续稳定
3) 阶段 3：开启多尺度（480–800），降低 LR 微调

经验法则：
- 小 batch + 多尺度 + BN = 震荡
- 先单尺度收敛，再多尺度微调

## 已知问题

- **RetinaNet + TRT** 在 10.14 上经常构建失败，建议用 ORT/OpenVINO 或 SSDLite TRT。
- **SSDLite320** 固定 320，使用 640 会导致框坐标错误（除非重建模型结构）。
- **ORT CUDA** 依赖 CUDA 12 + cuDNN 9；CUDA 13 环境建议使用 CPU 版 ORT
  或安装 CUDA 12 运行库。

## License

MIT License，详见 [`LICENSE`](LICENSE)。

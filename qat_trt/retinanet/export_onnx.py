import argparse
import os
from collections import OrderedDict

import torch
from torch import nn
from torch.ao.quantization import disable_observer
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large
from torchvision.models.detection import RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator

from qat_trt.common import get_device, prepare_backbone_qat


def get_args():
    parser = argparse.ArgumentParser("Export RetinaNet QAT model to ONNX (Q/DQ)")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--num_classes", required=True, type=int)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--weights", default="none", choices=["default", "none"], type=str)
    parser.add_argument("--qat_backend", default="fbgemm", choices=["fbgemm", "qnnpack"], type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--dynamic", action="store_true", help="enable dynamic axes export")
    parser.add_argument("--topk", default=0, type=int, help="if >0, export fixed-size outputs")
    parser.add_argument("--float_export", action="store_true", help="export float model (strip Q/DQ)")
    return parser.parse_args()


class SingleFeatureBackbone(nn.Module):
    def __init__(self, body: nn.Module, out_channels: int):
        super().__init__()
        self.body = body
        self.out_channels = out_channels

    def forward(self, x):
        x = self.body(x)
        return OrderedDict([("0", x)])


def build_backbone(weights: str) -> nn.Module:
    if weights == "default":
        w = MobileNet_V3_Large_Weights.DEFAULT
    else:
        w = None

    try:
        from torchvision.models.detection.backbone_utils import mobilenet_backbone

        return mobilenet_backbone("mobilenet_v3_large", weights=w, fpn=True)
    except Exception:
        base = mobilenet_v3_large(weights=w)
        body = base.features
        return SingleFeatureBackbone(body, out_channels=960)


def _infer_num_feature_maps(backbone: nn.Module) -> int:
    if isinstance(backbone, SingleFeatureBackbone):
        return 1
    if hasattr(backbone, "fpn"):
        num_maps = len(backbone.fpn.inner_blocks)
        if backbone.fpn.extra_blocks is not None:
            num_maps += 1
        return num_maps
    return 1


def _build_anchor_generator(num_maps: int) -> AnchorGenerator:
    base_sizes = [16, 32, 64, 128, 256, 512, 1024]
    if num_maps <= len(base_sizes):
        sizes = tuple((s,) for s in base_sizes[:num_maps])
    else:
        extra = num_maps - len(base_sizes)
        sizes = tuple((s,) for s in base_sizes) + tuple((base_sizes[-1],) for _ in range(extra))
    aspect_ratios = tuple((0.5, 1.0, 2.0) for _ in range(num_maps))
    return AnchorGenerator(sizes=sizes, aspect_ratios=aspect_ratios)


def build_model(num_classes: int, weights: str):
    backbone = build_backbone(weights)
    num_maps = _infer_num_feature_maps(backbone)
    anchor_generator = _build_anchor_generator(num_maps)
    model = RetinaNet(
        backbone,
        num_classes=num_classes,
        anchor_generator=anchor_generator,
    )
    return model


class DetectWrapper(nn.Module):
    def __init__(self, model, topk: int = 0):
        super().__init__()
        self.model = model
        self.topk = topk

    def forward(self, x):
        if x.dim() == 4:
            x = x[0]
        preds = self.model([x])[0]
        boxes = preds["boxes"]
        scores = preds["scores"]
        labels = preds["labels"].to(torch.int32)
        if self.topk and self.topk > 0:
            topk = min(self.topk, scores.shape[0])
            scores, idx = scores.topk(topk)
            boxes = boxes[idx]
            labels = labels[idx]
            if topk < self.topk:
                pad = self.topk - topk
                boxes = torch.cat([boxes, boxes.new_zeros((pad, 4))], dim=0)
                scores = torch.cat([scores, scores.new_zeros((pad,))], dim=0)
                labels = torch.cat([labels, labels.new_zeros((pad,), dtype=labels.dtype)], dim=0)
        return boxes, scores, labels


def main():
    args = get_args()
    torch.backends.quantized.engine = args.qat_backend
    device = get_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = build_model(args.num_classes, args.weights)
    if not args.float_export:
        example = torch.randn(1, 3, args.img_size, args.img_size)
        model = prepare_backbone_qat(model, args.qat_backend, example)
    missing, unexpected = model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt, strict=False)
    if missing:
        print(f"Missing keys during load (ignored): {len(missing)}")
    if unexpected:
        print(f"Unexpected keys during load (ignored): {len(unexpected)}")

    model.eval()
    if not args.float_export:
        model.backbone.apply(disable_observer)
    model.to(device)

    wrapper = DetectWrapper(model, topk=args.topk).to(device)
    dummy = torch.randn(1, 3, args.img_size, args.img_size, device=device)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    dynamic_axes = None
    if args.dynamic and args.topk <= 0:
        dynamic_axes = {
            "input": {0: "batch", 2: "height", 3: "width"},
            "boxes": {0: "num_dets"},
            "scores": {0: "num_dets"},
            "labels": {0: "num_dets"},
        }
    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        input_names=["input"],
        output_names=["boxes", "scores", "labels"],
        opset_version=17,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )


if __name__ == "__main__":
    main()

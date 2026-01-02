import argparse
import os

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.backbone_utils import mobilenet_backbone
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.rpn import RPNHead
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def get_args():
    parser = argparse.ArgumentParser("Export Faster R-CNN to ONNX")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--num_classes", required=True, type=int)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--backbone", default="large", choices=["large", "small"])
    parser.add_argument("--weights", default="none", choices=["default", "none"], type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--dynamic", action="store_true", help="enable dynamic axes export")
    parser.add_argument("--topk", default=0, type=int, help="if >0, export fixed-size outputs")
    return parser.parse_args()


def _configure_rpn_for_small(model):
    if hasattr(model.backbone, "fpn"):
        num_maps = len(model.backbone.fpn.inner_blocks)
        if model.backbone.fpn.extra_blocks is not None:
            num_maps += 1
    else:
        num_maps = 1
    base_sizes = [16, 32, 64, 128, 256, 512, 1024]
    if num_maps <= len(base_sizes):
        sizes = tuple((s,) for s in base_sizes[:num_maps])
    else:
        extra = num_maps - len(base_sizes)
        sizes = tuple((s,) for s in base_sizes) + tuple((base_sizes[-1],) for _ in range(extra))
    aspect_ratios = tuple((0.5, 1.0, 2.0) for _ in range(num_maps))
    anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=aspect_ratios)
    model.rpn.anchor_generator = anchor_generator
    num_anchors = anchor_generator.num_anchors_per_location()[0]
    model.rpn.head = RPNHead(model.backbone.out_channels, num_anchors)


def build_model(num_classes: int, weights: str, backbone: str, img_size: int):
    if backbone == "small":
        if weights == "default":
            w = MobileNet_V3_Small_Weights.DEFAULT
        else:
            w = None
        backbone = mobilenet_backbone(backbone_name="mobilenet_v3_small", weights=w, fpn=True)
        model = FasterRCNN(backbone, num_classes=num_classes + 1)
        _configure_rpn_for_small(model)
    else:
        if weights == "default":
            w = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=w)
        else:
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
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
        labels = preds["labels"]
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
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = build_model(args.num_classes, args.weights, args.backbone, args.img_size)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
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
        opset_version=18,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )


if __name__ == "__main__":
    main()

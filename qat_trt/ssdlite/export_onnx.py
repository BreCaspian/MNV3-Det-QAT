import argparse
import os

import torch
from torch import nn
from torch.ao.quantization import disable_observer
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

from qat_trt.common import get_device, prepare_backbone_qat


def get_args():
    parser = argparse.ArgumentParser("Export SSDLite QAT model to ONNX (Q/DQ)")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--output", required=True, type=str)
    parser.add_argument("--num_classes", required=True, type=int)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--weights", default="none", choices=["default", "none"], type=str)
    parser.add_argument("--qat_backend", default="fbgemm", choices=["fbgemm", "qnnpack"], type=str)
    parser.add_argument("--device", default="cpu", type=str)
    parser.add_argument("--topk", default=0, type=int)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--raw", action="store_true")
    return parser.parse_args()


def build_model(num_classes: int, weights: str):
    if weights == "default":
        w = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        model = ssdlite320_mobilenet_v3_large(weights=w, num_classes=num_classes)
    else:
        model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=num_classes)
    return model


class DetectWrapper(nn.Module):
    def __init__(self, model, topk: int):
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

        if self.topk > 0:
            k = min(self.topk, scores.shape[0])
            top_scores, idx = torch.topk(scores, k)
            top_boxes = boxes[idx]
            top_labels = labels[idx]
            if k < self.topk:
                pad = self.topk - k
                pad_boxes = torch.zeros((pad, 4), device=boxes.device, dtype=boxes.dtype)
                pad_scores = torch.zeros((pad,), device=scores.device, dtype=scores.dtype)
                pad_labels = torch.zeros((pad,), device=labels.device, dtype=labels.dtype)
                boxes = torch.cat([top_boxes, pad_boxes], dim=0)
                scores = torch.cat([top_scores, pad_scores], dim=0)
                labels = torch.cat([top_labels, pad_labels], dim=0)
            else:
                boxes, scores, labels = top_boxes, top_scores, top_labels

        return boxes, scores, labels


class RawWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if x.dim() == 4:
            x = x[0]
        images, _ = self.model.transform([x], None)
        features = self.model.backbone(images.tensors)
        if isinstance(features, torch.Tensor):
            features = {"0": features}
        features = list(features.values())
        head_outputs = self.model.head(features)
        anchors = self.model.anchor_generator(images, features)
        return head_outputs["bbox_regression"], head_outputs["cls_logits"], anchors[0]


def main():
    args = get_args()
    torch.backends.quantized.engine = args.qat_backend
    device = get_device(args.device)

    model = build_model(args.num_classes, args.weights)
    example = torch.randn(1, 3, args.img_size, args.img_size)
    model = prepare_backbone_qat(model, args.qat_backend, example)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    model.eval()
    model.backbone.apply(disable_observer)
    model.to(device)

    if args.raw:
        wrapper = RawWrapper(model).to(device)
        output_names = ["bbox_regression", "cls_logits", "anchors"]
        dynamic_axes = None
    else:
        wrapper = DetectWrapper(model, args.topk).to(device)
        output_names = ["boxes", "scores", "labels"]
        dynamic_axes = None
        if not args.static and args.topk <= 0:
            dynamic_axes = {
                "input": {0: "batch", 2: "height", 3: "width"},
                "boxes": {0: "num_dets"},
                "scores": {0: "num_dets"},
                "labels": {0: "num_dets"},
            }
    dummy = torch.randn(1, 3, args.img_size, args.img_size, device=device)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        input_names=["input"],
        output_names=output_names,
        opset_version=17,
        dynamo=False,
        dynamic_axes=dynamic_axes,
    )


if __name__ == "__main__":
    main()

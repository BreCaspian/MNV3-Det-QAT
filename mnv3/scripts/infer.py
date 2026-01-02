import argparse
import os
from glob import glob

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as F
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
    parser = argparse.ArgumentParser("Inference script for MobileNetV3 detection")
    parser.add_argument("--input", required=True, type=str, help="image file or directory")
    parser.add_argument("--output_dir", default="./det_outputs", type=str)
    parser.add_argument("--num_classes", required=True, type=int, help="number of classes (no background)")
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--backbone", default="large", choices=["large", "small"])
    parser.add_argument("--score_thresh", default=0.3, type=float)
    parser.add_argument("--weights", default="default", choices=["default", "none"], type=str)
    parser.add_argument("--checkpoint", default="", type=str)
    parser.add_argument("--class_names", default="", type=str, help="path to class names file")
    parser.add_argument("--device", default="cuda", type=str)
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


def list_images(path: str):
    if os.path.isdir(path):
        exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
        images = []
        for ext in exts:
            images.extend(glob(os.path.join(path, ext)))
        return sorted(images)
    return [path]


def load_class_names(path: str):
    if not path:
        return None
    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)
    return names


def draw_boxes(image, boxes, labels, scores, score_thresh, class_names):
    draw = ImageDraw.Draw(image)
    for box, label, score in zip(boxes, labels, scores):
        if score < score_thresh:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        label_id = int(label)
        if class_names and 1 <= label_id <= len(class_names):
            name = class_names[label_id - 1]
        else:
            name = str(label_id)
        text = f"{name} {score:.2f}"
        draw.text((x1 + 2, y1 + 2), text, fill="red")


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(args.num_classes, args.weights, args.backbone, args.img_size)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"])
        else:
            model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    class_names = load_class_names(args.class_names)

    for path in list_images(args.input):
        image = Image.open(path).convert("RGB")
        image_resized = F.resize(image, (args.img_size, args.img_size))
        tensor = F.to_tensor(image_resized).to(device)

        with torch.no_grad():
            pred = model([tensor])[0]

        boxes = pred["boxes"].cpu().numpy()
        labels = pred["labels"].cpu().numpy()
        scores = pred["scores"].cpu().numpy()

        vis = image_resized.copy()
        draw_boxes(vis, boxes, labels, scores, args.score_thresh, class_names)
        out_path = os.path.join(args.output_dir, os.path.basename(path))
        vis.save(out_path)


if __name__ == "__main__":
    main()

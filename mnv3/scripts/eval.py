import argparse
import os

import torch
from torch.utils.data import DataLoader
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

from mnv3_det.datasets import YoloV8Dataset
from mnv3_det.utils import collate_fn


def get_args():
    parser = argparse.ArgumentParser("Evaluate detection mAP (COCO) on YOLOv8 dataset")
    parser.add_argument("--data_root", required=True, type=str, help="dataset root")
    parser.add_argument("--num_classes", required=True, type=int, help="number of classes (no background)")
    parser.add_argument("--img_size", default=640, type=int, help="resize to square")
    parser.add_argument("--backbone", default="large", choices=["large", "small"])
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", default=4, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--score_thresh", default=0.05, type=float)
    parser.add_argument("--weights", default="default", choices=["default", "none"], type=str)
    parser.add_argument("--checkpoint", default="", type=str, help="path to model checkpoint")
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


def to_coco_gt(dataset):
    images = []
    annotations = []
    categories = []
    ann_id = 1

    for k in range(dataset.num_classes):
        categories.append({"id": k + 1, "name": str(k + 1)})

    for idx in range(len(dataset)):
        _, target = dataset[idx]
        height, width = target.get("image_size", torch.tensor([0, 0])).tolist()
        images.append({
            "id": idx,
            "file_name": str(idx),
            "width": int(width),
            "height": int(height),
        })

        boxes = target["boxes"]
        labels = target["labels"]
        areas = target["area"]
        for i in range(boxes.shape[0]):
            x1, y1, x2, y2 = boxes[i].tolist()
            w = x2 - x1
            h = y2 - y1
            annotations.append({
                "id": ann_id,
                "image_id": idx,
                "category_id": int(labels[i].item()),
                "bbox": [x1, y1, w, h],
                "area": float(areas[i].item()),
                "iscrowd": 0,
            })
            ann_id += 1

    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def to_coco_dets(outputs, score_thresh: float):
    results = []
    for image_id, output in outputs.items():
        boxes = output["boxes"]
        scores = output["scores"]
        labels = output["labels"]
        keep = scores >= score_thresh
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]
        for i in range(boxes.shape[0]):
            x1, y1, x2, y2 = boxes[i].tolist()
            results.append({
                "image_id": image_id,
                "category_id": int(labels[i].item()),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(scores[i].item()),
            })
    return results


def main():
    args = get_args()

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise SystemExit("pycocotools is required for mAP evaluation. Install: pip install pycocotools") from exc

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    eval_set = YoloV8Dataset(args.data_root, split=args.split, img_size=args.img_size, train=False)
    eval_set.num_classes = args.num_classes
    eval_loader = DataLoader(
        eval_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    model = build_model(args.num_classes, args.weights, args.backbone, args.img_size)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        if "model" in ckpt:
            model.load_state_dict(ckpt["model"])
        else:
            model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    outputs = {}
    with torch.no_grad():
        img_id = 0
        for images, _ in eval_loader:
            images = [img.to(device) for img in images]
            preds = model(images)
            for p in preds:
                outputs[img_id] = {
                    "boxes": p["boxes"].cpu(),
                    "scores": p["scores"].cpu(),
                    "labels": p["labels"].cpu(),
                }
                img_id += 1

    coco_gt = COCO()
    coco_gt.dataset = to_coco_gt(eval_set)
    coco_gt.createIndex()

    coco_dets = coco_gt.loadRes(to_coco_dets(outputs, args.score_thresh))
    coco_eval = COCOeval(coco_gt, coco_dets, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()


if __name__ == "__main__":
    main()

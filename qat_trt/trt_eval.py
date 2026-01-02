import argparse

import numpy as np
import torch

from mnv3_det.datasets import YoloV8Dataset
from qat_trt.trt_utils import (
    allocate_buffers,
    decode_ssd_outputs,
    do_inference,
    is_ssd_raw_outputs,
    load_engine,
)


def get_args():
    parser = argparse.ArgumentParser("TensorRT mAP evaluation (COCO)")
    parser.add_argument("--engine", required=True, type=str)
    parser.add_argument("--data_root", required=True, type=str)
    parser.add_argument("--num_classes", required=True, type=int)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--score_thresh", default=0.05, type=float)
    parser.add_argument("--nms_thresh", default=0.45, type=float)
    parser.add_argument("--topk_candidates", default=400, type=int)
    parser.add_argument("--detections_per_img", default=200, type=int)
    return parser.parse_args()


def normalize_outputs(outputs):
    keys = {k.lower(): k for k in outputs.keys()}
    def _pick(name):
        for k in keys:
            if name in k:
                return outputs[keys[k]]
        return None
    boxes = _pick("boxes")
    scores = _pick("scores")
    labels = _pick("labels")
    if boxes is None or scores is None or labels is None:
        raise RuntimeError(f"Unexpected TRT outputs: {list(outputs.keys())}")
    if boxes.ndim == 3 and boxes.shape[0] == 1:
        boxes = boxes[0]
    if scores.ndim == 2 and scores.shape[0] == 1:
        scores = scores[0]
    if labels.ndim == 2 and labels.shape[0] == 1:
        labels = labels[0]
    return boxes, scores, labels


def to_coco_gt(dataset, num_classes: int):
    images = []
    annotations = []
    categories = []
    ann_id = 1

    for k in range(num_classes):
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
        raise SystemExit("pycocotools is required. Install: pip install pycocotools") from exc

    import pycuda.autoinit  # noqa: F401

    engine = load_engine(args.engine)
    inputs, outputs, bindings, stream = allocate_buffers(engine)

    val_set = YoloV8Dataset(args.data_root, split="val", img_size=args.img_size, train=False)

    outputs_map = {}

    for idx in range(len(val_set)):
        image, _ = val_set[idx]
        image = image.numpy().astype(np.float32)
        image = image[None, ...]

        name, host_mem, _, _ = inputs[0]
        np.copyto(host_mem, image.ravel())

        out = do_inference(engine, inputs, outputs, bindings, stream)
        if is_ssd_raw_outputs(out):
            boxes, scores, labels = decode_ssd_outputs(
                out,
                img_size=args.img_size,
                score_thresh=args.score_thresh,
                nms_thresh=args.nms_thresh,
                topk_candidates=args.topk_candidates,
                detections_per_img=args.detections_per_img,
                num_classes=args.num_classes,
            )
        else:
            boxes, scores, labels = normalize_outputs(out)

        outputs_map[idx] = {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
        }

    coco_gt = COCO()
    coco_gt.dataset = to_coco_gt(val_set, args.num_classes)
    coco_gt.createIndex()

    coco_dets = coco_gt.loadRes(to_coco_dets(outputs_map, args.score_thresh))
    coco_eval = COCOeval(coco_gt, coco_dets, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()


if __name__ == "__main__":
    main()

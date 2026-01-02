import argparse
import os
from glob import glob

import numpy as np
from PIL import Image, ImageDraw

from qat_trt.common import build_class_names
from qat_trt.trt_utils import (
    allocate_buffers,
    decode_ssd_outputs,
    do_inference,
    is_ssd_raw_outputs,
    load_engine,
    prepare_input,
)


def get_args():
    parser = argparse.ArgumentParser("TensorRT inference")
    parser.add_argument("--engine", required=True, type=str, help="path to TRT engine")
    parser.add_argument("--input", required=True, type=str, help="image file or directory")
    parser.add_argument("--output_dir", default="./trt_outputs", type=str)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--score_thresh", default=0.3, type=float)
    parser.add_argument("--nms_thresh", default=0.45, type=float)
    parser.add_argument("--topk_candidates", default=400, type=int)
    parser.add_argument("--detections_per_img", default=200, type=int)
    parser.add_argument("--class_names", default="", type=str)
    parser.add_argument("--num_classes", default=0, type=int)
    return parser.parse_args()


def list_images(path: str):
    if os.path.isdir(path):
        exts = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
        images = []
        for ext in exts:
            images.extend(glob(os.path.join(path, ext)))
        return sorted(images)
    return [path]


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
        draw.text((x1 + 2, y1 + 2), f"{name} {score:.2f}", fill="red")


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    import pycuda.autoinit  # noqa: F401

    engine = load_engine(args.engine)
    inputs, outputs, bindings, stream = allocate_buffers(engine)

    class_names = build_class_names(args.class_names)

    for path in list_images(args.input):
        image = Image.open(path).convert("RGB")
        image_np = np.array(image)
        input_tensor = prepare_input(image_np, args.img_size)

        # Fill input buffer
        name, host_mem, _, _ = inputs[0]
        np.copyto(host_mem, input_tensor.ravel())

        out = do_inference(engine, inputs, outputs, bindings, stream)
        if is_ssd_raw_outputs(out):
            boxes, scores, labels = decode_ssd_outputs(
                out,
                img_size=args.img_size,
                score_thresh=args.score_thresh,
                nms_thresh=args.nms_thresh,
                topk_candidates=args.topk_candidates,
                detections_per_img=args.detections_per_img,
                num_classes=args.num_classes if args.num_classes > 0 else None,
            )
        else:
            boxes, scores, labels = normalize_outputs(out)

        vis = image.resize((args.img_size, args.img_size)).copy()
        draw_boxes(vis, boxes, labels, scores, args.score_thresh, class_names)
        out_path = os.path.join(args.output_dir, os.path.basename(path))
        vis.save(out_path)


if __name__ == "__main__":
    main()

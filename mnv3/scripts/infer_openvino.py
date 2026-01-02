import argparse
import os
from glob import glob

import numpy as np
from PIL import Image, ImageDraw


def get_args():
    parser = argparse.ArgumentParser("OpenVINO inference")
    parser.add_argument("--model", required=True, type=str, help="path to ONNX model")
    parser.add_argument("--input", required=True, type=str, help="image file or directory")
    parser.add_argument("--output_dir", default="./openvino_outputs", type=str)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--score_thresh", default=0.3, type=float)
    parser.add_argument("--class_names", default="", type=str)
    parser.add_argument("--device", default="CPU", type=str)
    return parser.parse_args()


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


def preprocess(image: Image.Image, img_size: int) -> np.ndarray:
    image = image.resize((img_size, img_size))
    arr = np.array(image).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return arr[None, ...]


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

    from openvino.runtime import Core

    core = Core()
    model = core.read_model(args.model)
    compiled = core.compile_model(model, args.device)
    input_name = compiled.input(0).get_any_name()

    class_names = load_class_names(args.class_names)

    for path in list_images(args.input):
        image = Image.open(path).convert("RGB")
        inp = preprocess(image, args.img_size)

        results = compiled({input_name: inp})
        outputs = list(results.values())
        boxes, scores, labels = outputs[0], outputs[1], outputs[2]

        if boxes.ndim == 3 and boxes.shape[0] == 1:
            boxes = boxes[0]
        if scores.ndim == 2 and scores.shape[0] == 1:
            scores = scores[0]
        if labels.ndim == 2 and labels.shape[0] == 1:
            labels = labels[0]

        vis = image.resize((args.img_size, args.img_size)).copy()
        draw_boxes(vis, boxes, labels, scores, args.score_thresh, class_names)
        out_path = os.path.join(args.output_dir, os.path.basename(path))
        vis.save(out_path)


if __name__ == "__main__":
    main()

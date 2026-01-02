import os
from glob import glob
from typing import List, Tuple

import torch
from PIL import Image

from mnv3_det.transforms import build_transforms


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _list_images(root: str) -> List[str]:
    files = []
    for ext in IMG_EXTS:
        files.extend(glob(os.path.join(root, f"*{ext}")))
    return sorted(files)


class YoloV8Dataset(torch.utils.data.Dataset):
    def __init__(self, data_root: str, split: str, img_size: int, train: bool,
                 multi_scale: bool = False, ms_min: int = 480, ms_max: int = 800, ms_step: int = 32):
        self.img_root = os.path.join(data_root, "images", split)
        self.lbl_root = os.path.join(data_root, "labels", split)
        self.img_paths = _list_images(self.img_root)
        if len(self.img_paths) == 0:
            raise RuntimeError(f"No images found in {self.img_root}")
        self.transforms = build_transforms(
            train=train,
            img_size=img_size,
            multi_scale=multi_scale,
            ms_min=ms_min,
            ms_max=ms_max,
            ms_step=ms_step,
        )

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        label_path = self._label_path(img_path)
        boxes, labels = self._load_labels(label_path, w, h)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": self._box_area(boxes),
            "iscrowd": torch.zeros((boxes.shape[0],), dtype=torch.int64),
        }

        image, target = self.transforms(image, target)
        return image, target

    def _label_path(self, img_path: str) -> str:
        base = os.path.splitext(os.path.basename(img_path))[0]
        return os.path.join(self.lbl_root, f"{base}.txt")

    @staticmethod
    def _load_labels(label_path: str, img_w: int, img_h: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if not os.path.exists(label_path):
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

        boxes = []
        labels = []
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, bw, bh = map(float, parts[:5])
                x1 = (cx - bw / 2.0) * img_w
                y1 = (cy - bh / 2.0) * img_h
                x2 = (cx + bw / 2.0) * img_w
                y2 = (cy + bh / 2.0) * img_h
                x1 = max(0.0, min(x1, img_w - 1))
                y1 = max(0.0, min(y1, img_h - 1))
                x2 = max(0.0, min(x2, img_w - 1))
                y2 = max(0.0, min(y2, img_h - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls) + 1)

        if len(boxes) == 0:
            return torch.zeros((0, 4), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)

        return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)

    @staticmethod
    def _box_area(boxes: torch.Tensor) -> torch.Tensor:
        if boxes.numel() == 0:
            return torch.zeros((0,), dtype=torch.float32)
        return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

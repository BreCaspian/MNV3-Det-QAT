import random
from typing import Tuple

import torch
from PIL import Image
from torchvision.transforms import functional as F


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


class Resize:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, image, target):
        if not isinstance(image, Image.Image):
            raise TypeError("Resize expects PIL Image")
        orig_w, orig_h = image.size
        image = F.resize(image, (self.size, self.size))
        new_w, new_h = image.size

        if target["boxes"].numel() > 0:
            scale_x = new_w / orig_w
            scale_y = new_h / orig_h
            boxes = target["boxes"]
            boxes[:, 0::2] *= scale_x
            boxes[:, 1::2] *= scale_y
            target["boxes"] = boxes
        target["image_size"] = torch.tensor([new_h, new_w])
        return image, target


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image, target):
        if random.random() < self.p:
            if not isinstance(image, Image.Image):
                raise TypeError("RandomHorizontalFlip expects PIL Image")
            image = F.hflip(image)
            w, _ = image.size
            if target["boxes"].numel() > 0:
                boxes = target["boxes"]
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1
                target["boxes"] = boxes
        return image, target


class RandomResize:
    def __init__(self, min_size: int, max_size: int, step: int = 32):
        self.sizes = list(range(min_size, max_size + 1, step))
        if len(self.sizes) == 0:
            self.sizes = [min_size]

    def __call__(self, image, target):
        size = random.choice(self.sizes)
        return Resize(size)(image, target)


def build_transforms(train: bool, img_size: int, multi_scale: bool = False,
                     ms_min: int = 480, ms_max: int = 800, ms_step: int = 32):
    if train and multi_scale:
        transforms = [RandomResize(ms_min, ms_max, ms_step)]
    else:
        transforms = [Resize(img_size)]
    if train:
        transforms.append(RandomHorizontalFlip(0.5))
    transforms.append(ToTensor())
    return Compose(transforms)

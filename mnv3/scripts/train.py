import argparse
import datetime
import os
import time

import torch
from torch.amp import GradScaler, autocast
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
from mnv3_det.utils import collate_fn, mkdir, set_seed


def get_args():
    parser = argparse.ArgumentParser("MobileNetV3 detection training (YOLOv8 labels)")
    parser.add_argument("--data_root", required=True, type=str, help="dataset root")
    parser.add_argument("--num_classes", required=True, type=int, help="number of classes (no background)")
    parser.add_argument("--img_size", default=640, type=int, help="resize to square")
    parser.add_argument("--backbone", default="large", choices=["large", "small"])
    parser.add_argument("--multi_scale", action="store_true", help="random resize for multi-scale training")
    parser.add_argument("--ms_min", default=480, type=int, help="min size for multi-scale")
    parser.add_argument("--ms_max", default=800, type=int, help="max size for multi-scale")
    parser.add_argument("--ms_step", default=32, type=int, help="step for multi-scale sizes")
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--batch_size", default=4, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--lr", default=0.005, type=float)
    parser.add_argument("--weight_decay", default=0.0005, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--output_dir", default="./det_checkpoints", type=str)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--weights", default="default", choices=["default", "none"], type=str)
    parser.add_argument("--early_stop_patience", default=10, type=int)
    parser.add_argument("--early_stop_min_delta", default=1e-4, type=float)
    parser.add_argument("--freeze_bn", action="store_true")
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


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


def train_one_epoch(model, optimizer, data_loader, device, scaler=None):
    model.train()
    running_loss = 0.0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()
        if scaler is not None:
            with autocast(device_type="cuda"):
                loss_dict = model(images, targets)
                loss = sum(loss for loss in loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
            loss.backward()
            optimizer.step()

        running_loss += loss.item()

    return running_loss / max(1, len(data_loader))


def evaluate_loss(model, data_loader, device):
    model.train()
    total_loss = 0.0
    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss for loss in loss_dict.values())
            total_loss += loss.item()
    return total_loss / max(1, len(data_loader))


def main():
    args = get_args()
    mkdir(args.output_dir)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = YoloV8Dataset(
        args.data_root,
        split="train",
        img_size=args.img_size,
        train=True,
        multi_scale=args.multi_scale,
        ms_min=args.ms_min,
        ms_max=args.ms_max,
        ms_step=args.ms_step,
    )
    val_set = YoloV8Dataset(
        args.data_root,
        split="val",
        img_size=args.img_size,
        train=False,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    model = build_model(args.num_classes, args.weights, args.backbone, args.img_size)
    model.to(device)
    if args.freeze_bn:
        freeze_bn(model)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    )

    scaler = GradScaler("cuda") if args.amp and device.type == "cuda" else None

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        epochs_no_improve = checkpoint.get("epochs_no_improve", epochs_no_improve)
        if scaler is not None and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])

    print("Start training")
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, optimizer, train_loader, device, scaler)
        val_loss = evaluate_loss(model, val_loader, device)

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }
        if scaler is not None:
            ckpt["scaler"] = scaler.state_dict()
        ckpt["best_val_loss"] = best_val_loss
        ckpt["epochs_no_improve"] = epochs_no_improve
        torch.save(ckpt, os.path.join(args.output_dir, "model_last.pth"))
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            torch.save(ckpt, os.path.join(args.output_dir, f"model_{epoch + 1}.pth"))
        if val_loss < best_val_loss - args.early_stop_min_delta:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(ckpt, os.path.join(args.output_dir, "model_best.pth"))
        else:
            epochs_no_improve += 1

        dt = time.time() - t0
        print(
            f"Epoch {epoch + 1}/{args.epochs} | train_loss {train_loss:.4f} | "
            f"val_loss {val_loss:.4f} | time {datetime.timedelta(seconds=int(dt))}"
        )
        if epochs_no_improve >= args.early_stop_patience:
            print("Early stopping triggered.")
            break


if __name__ == "__main__":
    main()

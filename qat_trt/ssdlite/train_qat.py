import argparse
import os
import time

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

from mnv3_det.datasets import YoloV8Dataset
from mnv3_det.utils import collate_fn, set_seed
from qat_trt.common import (
    ensure_dir,
    get_device,
    load_checkpoint,
    prepare_backbone_qat,
    save_checkpoint,
)


def get_args():
    parser = argparse.ArgumentParser("SSDLite MobileNetV3 QAT training")
    parser.add_argument("--data_root", required=True, type=str)
    parser.add_argument("--num_classes", required=True, type=int)
    parser.add_argument("--img_size", default=640, type=int)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--lr", default=0.005, type=float)
    parser.add_argument("--weight_decay", default=0.0005, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--output_dir", default="./qat_trt/ssdlite/checkpoints", type=str)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--resume_model_only", action="store_true")
    parser.add_argument("--weights", default="default", choices=["default", "none"], type=str)
    parser.add_argument("--qat_backend", default="fbgemm", choices=["fbgemm", "qnnpack"], type=str)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--early_stop_patience", default=10, type=int)
    parser.add_argument("--early_stop_min_delta", default=1e-4, type=float)
    parser.add_argument("--freeze_bn", action="store_true")
    return parser.parse_args()


def build_model(num_classes: int, weights: str):
    if weights == "default":
        w = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        model = ssdlite320_mobilenet_v3_large(weights=w, num_classes=num_classes)
    else:
        model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=num_classes)
    return model


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


def train_one_epoch(model, optimizer, data_loader, device, scaler=None, use_amp=False):
    model.train()
    running_loss = 0.0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()
        if scaler is not None and use_amp:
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
    ensure_dir(args.output_dir)
    set_seed(args.seed)

    torch.backends.quantized.engine = args.qat_backend
    device = get_device(args.device)

    train_set = YoloV8Dataset(args.data_root, split="train", img_size=args.img_size, train=True)
    val_set = YoloV8Dataset(args.data_root, split="val", img_size=args.img_size, train=False)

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

    model = build_model(args.num_classes, args.weights)
    example = torch.randn(1, 3, args.img_size, args.img_size)
    model = prepare_backbone_qat(model, args.qat_backend, example)
    model.to(device)
    if args.freeze_bn:
        freeze_bn(model)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    scaler = GradScaler("cuda") if args.amp and device.type == "cuda" else None

    start_epoch = 0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    if args.resume:
        if args.resume_model_only:
            ckpt = torch.load(args.resume, map_location="cpu")
            model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
            start_epoch = ckpt.get("epoch", 0) + 1
        else:
            ckpt = load_checkpoint(args.resume, model, optimizer, scaler)
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val_loss = ckpt.get("best_val_loss", best_val_loss)
            epochs_no_improve = ckpt.get("epochs_no_improve", epochs_no_improve)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, optimizer, train_loader, device, scaler, args.amp)
        val_loss = evaluate_loss(model, val_loader, device)

        save_checkpoint(
            os.path.join(args.output_dir, "model_last.pth"),
            model,
            optimizer,
            epoch,
            scaler,
            extra={"best_val_loss": best_val_loss, "epochs_no_improve": epochs_no_improve},
        )
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            save_checkpoint(
                os.path.join(args.output_dir, f"model_{epoch + 1}.pth"),
                model,
                optimizer,
                epoch,
                scaler,
                extra={"best_val_loss": best_val_loss, "epochs_no_improve": epochs_no_improve},
            )
        if val_loss < best_val_loss - args.early_stop_min_delta:
            best_val_loss = val_loss
            epochs_no_improve = 0
            save_checkpoint(
                os.path.join(args.output_dir, "model_best.pth"),
                model,
                optimizer,
                epoch,
                scaler,
                extra={"best_val_loss": best_val_loss, "epochs_no_improve": epochs_no_improve},
            )
        else:
            epochs_no_improve += 1

        dt = time.time() - t0
        print(f"Epoch {epoch + 1}/{args.epochs} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | time {dt:.1f}s")
        if epochs_no_improve >= args.early_stop_patience:
            print("Early stopping triggered.")
            break


if __name__ == "__main__":
    main()

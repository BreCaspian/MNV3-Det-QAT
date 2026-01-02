import os
from typing import Dict, Tuple

import torch
from torch.ao.quantization import (
    FakeQuantize,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
    QConfig,
    get_default_qat_qconfig_mapping,
)
from torch.ao.quantization.quantize_fx import QConfigMapping, prepare_qat_fx


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def get_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def prepare_backbone_qat(model, backend: str, example_input: torch.Tensor):
    if backend in ("fbgemm", "qnnpack"):
        activation = FakeQuantize.with_args(
            observer=MovingAverageMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_tensor_symmetric,
            reduce_range=False,
        )
        weight = FakeQuantize.with_args(
            observer=MovingAveragePerChannelMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_channel_symmetric,
            reduce_range=False,
        )
        qconfig = QConfig(activation=activation, weight=weight)
        qconfig_mapping = QConfigMapping().set_global(qconfig)
    else:
        qconfig_mapping = get_default_qat_qconfig_mapping(backend)
    model.backbone = prepare_qat_fx(model.backbone, qconfig_mapping, (example_input,))
    return model


def save_checkpoint(path: str, model, optimizer, epoch: int, scaler=None, extra=None):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
    }
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_checkpoint(path: str, model, optimizer=None, scaler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def build_class_names(path: str):
    if not path:
        return []
    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)
    return names

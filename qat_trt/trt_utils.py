import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from torchvision.ops import boxes as box_ops


def load_engine(engine_path: str):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO)
    with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    return engine


def allocate_buffers(engine):
    import pycuda.driver as cuda
    import tensorrt as trt

    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()

    for binding in engine:
        dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(binding)))
        shape = engine.get_tensor_shape(binding)
        if any(dim < 0 for dim in shape):
            raise RuntimeError(
                f"Dynamic shape detected for tensor '{binding}' ({shape}). "
                "Build the TRT engine with fixed shapes or provide optimization "
                "profiles and update this loader to set shapes before allocation."
            )
        size = int(np.prod(shape))
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))
        if engine.get_tensor_mode(binding).name == "INPUT":
            inputs.append((binding, host_mem, device_mem, shape))
        else:
            outputs.append((binding, host_mem, device_mem, shape))

    return inputs, outputs, bindings, stream


def do_inference(engine, inputs, outputs, bindings, stream):
    import pycuda.driver as cuda

    with engine.create_execution_context() as context:
        for name, _, _, shape in inputs:
            context.set_input_shape(name, tuple(shape))

        for name, host_mem, device_mem, _ in inputs:
            cuda.memcpy_htod_async(device_mem, host_mem, stream)

        if hasattr(context, "execute_async_v3"):
            for name, _, device_mem, _ in inputs:
                context.set_tensor_address(name, int(device_mem))
            for name, _, device_mem, _ in outputs:
                context.set_tensor_address(name, int(device_mem))
            context.execute_async_v3(stream.handle)
        else:
            context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)

        for name, host_mem, device_mem, _ in outputs:
            cuda.memcpy_dtoh_async(host_mem, device_mem, stream)

        stream.synchronize()

    result = {}
    for name, host_mem, _, shape in outputs:
        result[name] = np.array(host_mem).reshape(shape)
    return result


def prepare_input(image: np.ndarray, img_size: int) -> np.ndarray:
    if image.shape[0] != img_size or image.shape[1] != img_size:
        from PIL import Image

        pil = Image.fromarray(image)
        pil = pil.resize((img_size, img_size))
        image = np.array(pil)
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    return image[None, ...]


def _pick_output(outputs: Dict[str, np.ndarray], name: str):
    keys = {k.lower(): k for k in outputs.keys()}
    for k in keys:
        if name in k:
            return outputs[keys[k]]
    return None


def is_ssd_raw_outputs(outputs: Dict[str, np.ndarray]) -> bool:
    return _pick_output(outputs, "bbox_regression") is not None and _pick_output(outputs, "cls_logits") is not None


def decode_ssd_outputs(
    outputs: Dict[str, np.ndarray],
    img_size: int,
    score_thresh: float,
    nms_thresh: float,
    topk_candidates: int,
    detections_per_img: int,
    num_classes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bbox_regression = _pick_output(outputs, "bbox_regression")
    cls_logits = _pick_output(outputs, "cls_logits")
    anchors = _pick_output(outputs, "anchors")
    if bbox_regression is None or cls_logits is None or anchors is None:
        raise RuntimeError(f"Unexpected TRT outputs: {list(outputs.keys())}")

    bbox_regression = torch.from_numpy(bbox_regression)
    cls_logits = torch.from_numpy(cls_logits)
    anchors = torch.from_numpy(anchors)

    if bbox_regression.ndim == 3 and bbox_regression.shape[0] == 1:
        bbox_regression = bbox_regression[0]
    if cls_logits.ndim == 3 and cls_logits.shape[0] == 1:
        cls_logits = cls_logits[0]
    if anchors.ndim == 3 and anchors.shape[0] == 1:
        anchors = anchors[0]

    if num_classes is None or num_classes <= 0:
        num_classes = int(cls_logits.shape[-1])

    # Decode boxes (BoxCoder with weights 10,10,5,5)
    weights = (10.0, 10.0, 5.0, 5.0)
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    ctr_x = anchors[:, 0] + 0.5 * widths
    ctr_y = anchors[:, 1] + 0.5 * heights

    wx, wy, ww, wh = weights
    dx = bbox_regression[:, 0] / wx
    dy = bbox_regression[:, 1] / wy
    dw = torch.clamp(bbox_regression[:, 2] / ww, max=math.log(1000.0 / 16))
    dh = torch.clamp(bbox_regression[:, 3] / wh, max=math.log(1000.0 / 16))

    pred_ctr_x = dx * widths + ctr_x
    pred_ctr_y = dy * heights + ctr_y
    pred_w = torch.exp(dw) * widths
    pred_h = torch.exp(dh) * heights

    half_w = 0.5 * pred_w
    half_h = 0.5 * pred_h
    boxes = torch.stack(
        [pred_ctr_x - half_w, pred_ctr_y - half_h, pred_ctr_x + half_w, pred_ctr_y + half_h],
        dim=1,
    )

    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, img_size - 1)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, img_size - 1)

    scores = torch.softmax(cls_logits, dim=-1)

    image_boxes = []
    image_scores = []
    image_labels = []
    for label in range(1, num_classes):
        cls_scores = scores[:, label]
        keep = cls_scores > score_thresh
        if keep.sum() == 0:
            continue
        cls_scores = cls_scores[keep]
        cls_boxes = boxes[keep]
        num_topk = min(int(cls_scores.shape[0]), topk_candidates)
        cls_scores, idxs = cls_scores.topk(num_topk)
        cls_boxes = cls_boxes[idxs]

        image_boxes.append(cls_boxes)
        image_scores.append(cls_scores)
        image_labels.append(torch.full_like(cls_scores, fill_value=label, dtype=torch.int64))

    if not image_boxes:
        empty = torch.zeros((0,), dtype=torch.float32)
        return (
            torch.zeros((0, 4), dtype=torch.float32).numpy(),
            empty.numpy(),
            empty.to(torch.int64).numpy(),
        )

    image_boxes = torch.cat(image_boxes, dim=0)
    image_scores = torch.cat(image_scores, dim=0)
    image_labels = torch.cat(image_labels, dim=0)

    keep = box_ops.batched_nms(image_boxes, image_scores, image_labels, nms_thresh)
    keep = keep[:detections_per_img]

    image_boxes = image_boxes[keep]
    image_scores = image_scores[keep]
    image_labels = image_labels[keep]

    return image_boxes.numpy(), image_scores.numpy(), image_labels.numpy()

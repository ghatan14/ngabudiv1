from __future__ import annotations

import torch


def pairwise_iou_torch(boxes: torch.Tensor) -> torch.Tensor:
    """IoU antar seluruh pasangan kotak xyxy -> (N, N)."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 0))
    x1 = torch.max(boxes[:, None, 0], boxes[None, :, 0])
    y1 = torch.max(boxes[:, None, 1], boxes[None, :, 1])
    x2 = torch.min(boxes[:, None, 2], boxes[None, :, 2])
    y2 = torch.min(boxes[:, None, 3], boxes[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area = ((boxes[:, 2] - boxes[:, 0]).clamp(min=0)
            * (boxes[:, 3] - boxes[:, 1]).clamp(min=0))
    union = area[:, None] + area[None, :] - inter
    return inter / union.clamp(min=1e-9)

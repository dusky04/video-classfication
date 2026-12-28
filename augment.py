from typing import Any, Dict

import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F


def adjust_hue(img: torch.Tensor, hue_factor: float) -> torch.Tensor:
    """Same result as torchvision's adjust_hue for float RGB images, with fewer steps."""
    r, g, b = img.unbind(-3)
    value = img.amax(-3)
    chroma = value - img.amin(-3)
    divisor = torch.where(chroma == 0, 1.0, chroma)
    # hue in sixths of a turn
    hue = torch.where(
        value == r,
        (g - b) / divisor,
        torch.where(value == g, (b - r) / divisor + 2, (r - g) / divisor + 4),
    )
    hue = hue + 6 * hue_factor

    channels = []
    for offset in (5, 3, 1):  # red, green, blue
        k = torch.remainder(hue + offset, 6)
        channels.append(value - chroma * torch.minimum(k, 4 - k).clamp_(0, 1))
    return torch.stack(channels, -3)


class FastColorJitter(v2.ColorJitter):
    """torchvision's ColorJitter for float RGB tensors, with the faster adjust_hue."""

    def transform(self, inpt: torch.Tensor, params: Dict[str, Any]) -> torch.Tensor:
        steps = [
            (F.adjust_brightness, params["brightness_factor"]),
            (F.adjust_contrast, params["contrast_factor"]),
            (F.adjust_saturation, params["saturation_factor"]),
            (adjust_hue, params["hue_factor"]),
        ]
        for i in params["fn_idx"]:
            adjust, factor = steps[i]
            if factor is not None:
                inpt = adjust(inpt, factor)
        return inpt

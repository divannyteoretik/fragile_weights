from typing import Callable

import torch

GRAD_EPS = 1e-8

GRAD_SCORE_FN: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "abs_grad": lambda g, w: g.abs(),
    "abs_grad_x_w": lambda g, w: (g * w).abs(),
    "neg_abs_grad_x_w": lambda g, w: -(g * w).abs(),
    "grad_sq_x_w_sq": lambda g, w: (g * w) ** 2,
    "abs_grad_div_w": lambda g, w: g.abs() / (w.abs() + GRAD_EPS),
    "abs_w": lambda g, w: w.abs(),
    "abs_grad_sq_x_w": lambda g, w: (g * g) * w.abs(),
    # signed Taylor: ΔL on zeroing W ≈ -g·w. Pick weights with the
    # largest predicted loss INCREASE on removal (g·w most negative).
    "neg_grad_x_w": lambda g, w: -(g * w),
    # mirror of neg_grad_x_w: pick weights whose removal most DECREASES
    # loss (i.e. weights the model would benefit from losing).
    "pos_grad_x_w": lambda g, w: g * w,
    # signed gradient alone (no weight). Tests whether the Taylor
    # `−g·w` benefits from the `w` factor or whether sign-of-g is enough.
    "neg_grad": lambda g, w: -g,
    # mirror diagnostic.
    "pos_grad": lambda g, w: g,
}

# Score functions require collected gradients unless explicitly marked otherwise.
# Keep this separate from GRAD_SCORE_FN so existing callable lookups stay unchanged.
GRAD_SCORE_REQUIRES_GRAD = {name: True for name in GRAD_SCORE_FN}
GRAD_SCORE_REQUIRES_GRAD["abs_w"] = False

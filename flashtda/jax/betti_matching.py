'''
Betti matching loss of 2-D and 3-D segmentations in JAX (Stucki et al. 2023, 2024; see `flashtda.torch.betti_matching`): the
pairs come from the PyTorch kernels through the bridge (`_bridge`, on concrete arrays, outside jit and grad), the values
and the gradient are JAX's, so `betti_matching_loss` with `pairs` given runs under jit and grad.
'''

import jax.numpy as jnp

from ._bridge import to_jax, to_torch
from .._checks import require


def betti_matching_pairs(prediction, label, filtration: str = "superlevel", relative: bool = True):
    '''
    The pixels whose values make up the Betti matching loss of every image, as `flashtda.torch.betti_matching`'s
    `betti_matching_pairs` (the same arrays): matched (B, K, 4), unmatched_prediction (B, U, 2), unmatched_label
    (B, V, 2), essential (B, 2), indices into the flat (framed with `relative`) images, -1 in unused rows. On concrete
    arrays: call it outside jit and grad.
    '''
    from ..torch.betti_matching import betti_matching_pairs as pairs
    out = pairs(to_torch(prediction, "betti_matching_pairs"), to_torch(label, "betti_matching_pairs"), filtration, relative)
    return tuple(to_jax(t, jnp.asarray(prediction)) for t in out)


def _framed(x, sign: float, relative: bool):
    if relative:
        d = x.ndim - 1
        axes = tuple(range(1, d + 1))
        top = (jnp.max(x, axis=axes) if sign < 0 else jnp.min(x, axis=axes)).reshape(-1, *([1] * d))
        inner = jnp.zeros([k + 2 for k in x.shape[1:]], dtype=bool).at[(slice(1, -1),) * d].set(True)
        x = jnp.where(inner, jnp.pad(x, ((0, 0),) + ((1, 1),) * d), top)
    return x.reshape(x.shape[0], -1)


def betti_matching_loss(prediction, label, filtration: str = "superlevel", relative: bool = True, pairs=None):
    '''
    Betti matching loss of a batch of 2-D images (B, H, W) or volumes (B, D, H, W) per image (B,), as
    `flashtda.torch.betti_matching`'s
    `betti_matching_loss` (the same arguments and values). Without `pairs` it finds them first (outside jit and grad);
    with `pairs` from `betti_matching_pairs` it runs under jit and grad, the gradient flowing to `prediction`. bf16 and
    fp16 are computed in float32.
    '''
    require(filtration in ("superlevel", "sublevel"), "filtration must be 'superlevel' or 'sublevel'")
    require(prediction.ndim in (3, 4) and prediction.shape == label.shape,
            "prediction and label: (B, H, W) or (B, D, H, W), of the same shape")
    if pairs is None:
        pairs = betti_matching_pairs(prediction, label, filtration, relative)
    if prediction.dtype in (jnp.bfloat16, jnp.float16):
        prediction = prediction.astype(jnp.float32)
    sign = -1.0 if filtration == "superlevel" else 1.0
    I, J = _framed(prediction, sign, relative), _framed(jnp.asarray(label, prediction.dtype), sign, relative)
    matched, alone_I, alone_J, essential = pairs
    at = lambda X, k: jnp.take_along_axis(X, jnp.maximum(k, 0), axis=1)
    loss = 2 * (at(I, essential[:, :1]) - at(J, essential[:, 1:]))[:, 0] ** 2
    terms = (at(I, matched[..., 0]) - at(J, matched[..., 1])) ** 2 + (at(I, matched[..., 2]) - at(J, matched[..., 3])) ** 2
    loss = loss + jnp.where(matched[..., 0] >= 0, 2 * terms, 0).sum(1)
    for X, alone in ((I, alone_I), (J, alone_J)):
        loss = loss + jnp.where(alone[..., 0] >= 0, (at(X, alone[..., 0]) - at(X, alone[..., 1])) ** 2, 0).sum(1)
    return loss

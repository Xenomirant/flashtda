"""Experimental local geometry regularization for matched feature clouds."""
import jax
import jax.numpy as jnp

from .distances import _working
from .._checks import require


def _normalized(x):
    x = _working(x)
    x = x - x.mean(axis=1, keepdims=True)
    sq = (x*x).sum(axis=-1)
    gram = jnp.matmul(x, x.swapaxes(1, 2), precision=jax.lax.Precision.HIGHEST)
    d = sq[:, :, None] + sq[:, None, :] - 2 * gram
    return jnp.maximum(d, 0.) / (2 * sq.mean(axis=1)[:, None, None] + 1.e-8)


def _weights(d, width):
    d = jax.lax.stop_gradient(d)
    eye = jnp.eye(d.shape[-1], dtype=bool)
    rows = jnp.where(eye, jnp.inf, d)
    first = jnp.maximum(rows[:, :, None], rows[:, None]).min(axis=-1)
    return jnp.where(eye, 0., jax.nn.sigmoid((first-d)/width))


def lune_loss(x, y, *, width: float = .02):
    """Experimental scalar loss on finite, aligned (batch, points, features) clouds.

    Match normalized squared distances on edges emphasized by either soft
    relative neighbourhood graph. Feature widths can differ. Only distances
    receive gradients. The weights are recomputed each call and held fixed
    in backward. Stop gradients on x for a frozen reference. This local proxy
    includes tree edges and computes no persistence pairs. Use a static width
    inside jit, in units of mean squared distance.
    """
    require(x.ndim == y.ndim == 3 and x.shape[:2] == y.shape[:2] and len(x) and x.shape[1] >= 3
            and x.shape[-1] and y.shape[-1], "expected aligned nonempty (B,n,d) clouds with n >= 3")
    require(jnp.issubdtype(x.dtype, jnp.floating) and jnp.issubdtype(y.dtype, jnp.floating),
            "expected floating point clouds")
    # A smaller width can round to zero and produce 0/0 on tied edges.
    limits = jnp.finfo(jnp.float32)
    require(float(limits.tiny) <= width <= float(limits.max), "width must be a positive normal float32 value")
    a, b = _normalized(x), _normalized(y)
    w = _weights(a, width) + _weights(b, width)
    return (w * (a-b)**2).sum() / jnp.maximum(w.sum(), 1.e-6)


def h1_loss(x, y, *, projection: float = 0., kernel: str = "auto"):
    """Mean squared discrepancy on both clouds' H1 birth and death edges.

    Finite aligned (B,n,d) features, 3 <= n <= 64. Feature widths may differ.
    Normalize each squared distance matrix by its mean plus 1e-8. Preserve
    endpoint multiplicities and the library's stable refinement of ties.
    x is frozen. Only first derivatives in y are supported. Positive projection
    experimentally damps the gradient orthogonal to each reference-edge
    gradient by 1/(1+projection), leaving the reported value unchanged.

    The optional CUDA histogram accelerates 64-point FP32 working matrices
    (including BF16 inputs). Install a matching JAX CUDA add-on or run python -m flashtda.build_histogram.
    Use kernel="cuda" to require it or "native" to force the general solver.
    Both keyword arguments are static under JIT.
    """
    return _endpoint_loss(x, y, projection, kernel, 1)


def h2_loss(x, y, *, projection: float = 0., kernel: str = "auto"):
    """Match aligned clouds on H2 birth and death edges, including multiplicity.

    Same frozen reference, normalization, first-order student gradient and
    optional projection as h1_loss. Supports finite (B,n,d) inputs with
    4 <= n <= 32. CUDA accelerates n=32 in FP32 working precision, with
    an on-device retry for more than 64 critical triangles. Zero if no
    finite pairs are selected. Keep both keyword arguments static under JIT.
    """
    return _endpoint_loss(x, y, projection, kernel, 2)


def _endpoint_loss(x, y, projection, kernel, dim):
    from .._endpoint import loss
    require(jnp.issubdtype(x.dtype, jnp.floating) and jnp.issubdtype(y.dtype, jnp.floating),
            "expected floating point clouds")
    return loss(jnp, x, y, projection, kernel, _normalized, _working, dim)

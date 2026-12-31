"""Experimental local geometry regularization for matched feature clouds."""
import torch

from . import _compiled
from ._prepared import _EndpointLoss
from .distances import _working
from .._checks import require


def _normalized(x):
    x = _working(x)
    x = x - x.mean(dim=1, keepdim=True)
    sq = (x*x).sum(dim=-1)
    d = sq[:, :, None] + sq[:, None, :] - 2 * (x @ x.transpose(1, 2))
    return d.clamp_min(0) / (2 * sq.mean(dim=1)[:, None, None] + 1.e-8)


def _weights(d, width):
    d = d.detach()
    n = d.shape[-1]
    if n <= 128 and d.dtype == torch.float32 and _compiled.available(d.device):
        return _compiled.soft_lune(d, width)
    eye = torch.eye(n, dtype=torch.bool, device=d.device)
    rows = d.masked_fill(eye, float("inf"))
    # Limit the temporary over pairs and witnesses in the portable path.
    chunk = max(1, (1 << 24) // (len(d)*n*n))
    first = torch.cat([torch.maximum(rows[:, i:i+chunk, None], rows[:, None]).amin(dim=-1)
                       for i in range(0, n, chunk)], dim=1)
    return torch.sigmoid((first-d)/width).masked_fill(eye, 0.)


def lune_loss(x: torch.Tensor, y: torch.Tensor, *, width: float = .02):
    """Experimental scalar loss on finite, aligned (batch, points, features) clouds.

    Match normalized squared distances on edges emphasized by either soft
    relative neighbourhood graph. Feature widths can differ. Only distances
    receive gradients. Weights are recomputed on each call and held fixed in
    backward, like an iteratively reweighted least-squares step. Detach x for
    a frozen reference. This local proxy includes tree edges and computes no
    persistence pairs. width is in units of mean squared distance.
    """
    require(x.ndim == y.ndim == 3 and x.shape[:2] == y.shape[:2] and len(x) and x.shape[1] >= 3
            and x.shape[-1] and y.shape[-1], "expected aligned nonempty (B,n,d) clouds with n >= 3")
    require(x.device == y.device and x.is_floating_point() and y.is_floating_point(),
            "expected floating point clouds on one device")
    # A smaller width can round to zero and produce 0/0 on tied edges.
    limits = torch.finfo(torch.float32)
    require(limits.tiny <= width <= limits.max, "width must be a positive normal float32 value")
    with torch.autocast(device_type=x.device.type, enabled=False):
        a, b = _normalized(x), _normalized(y)
        left, right = _weights(torch.cat((a.detach(), b.detach())), width).chunk(2)
        w = left + right
        return (w * (a-b).square()).sum() / w.sum().clamp_min(1.e-6)


def h1_loss(x, y, *, projection: float = 0., kernel: str = "auto"):
    """Mean squared discrepancy on both clouds' H1 birth and death edges.

    Finite aligned (B,n,d) features, 3 <= n <= 64. Feature widths may differ.
    Normalize each squared distance matrix by its mean plus 1e-8. Preserve
    endpoint multiplicities and the library's stable refinement of ties.
    x is frozen. Only first derivatives in y are supported. Positive projection
    experimentally damps the gradient orthogonal to each reference-edge
    gradient by 1/(1+projection), leaving the reported value unchanged.

    The optional CUDA histogram accelerates 64-point FP32 working matrices
    (including BF16 inputs). The wheel ships compiled kernels. In a source
    checkout use scripts/build_kernels.py or python -m flashtda.build_histogram.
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
    require(x.device == y.device and x.is_floating_point() and y.is_floating_point(),
            "expected floating point clouds on one device")
    with torch.autocast(device_type=x.device.type, enabled=False):
        dtype = torch.promote_types(torch.promote_types(x.dtype, y.dtype), torch.float32)
        return loss(torch, x.to(dtype), y.to(dtype), projection, kernel, _normalized, _working, dim)


class H1Loss(_EndpointLoss):
    """Module form of h1_loss with optional loss-only CUDA Graph replay.

    cuda_graph=True captures the first eligible training call, or call
    capture(x, y) before training. Replays use fresh inputs and support delayed
    first-order backward. Different shapes, dtypes, threads or streams use
    eager execution. Call clear_graph() to release the single cached graph.
    """
    _fn = staticmethod(h1_loss)
    _dim = 1


class H2Loss(_EndpointLoss):
    """Module form of h2_loss. Same execution options as H1Loss, with 32 points for replay."""
    _fn = staticmethod(h2_loss)
    _dim = 2

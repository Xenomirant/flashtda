'''Distances between points (PyTorch).'''
import torch

from . import _tuning
from .._checks import require


def _working(x: torch.Tensor):
    '''Half-precision coordinates (bf16, fp16, as mixed-precision training hands them over) are taken
    to float32: in bf16 the distances fall on a few hundred levels, nearly all tied, and some
    operations have no half-precision kernel. Differentiable: the gradient returns in the input dtype.'''
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def pairwise_distances(x: torch.Tensor):
    '''
    Euclidean distance matrix of the rows of x, (n, d) -> (n, n) or (B, n, d) -> (B, n, n),
    from differences of coordinates. The backward pass stores n^2 d numbers per cloud.

    Up to `_tuning.DIFFERENCES_MAX_COORDINATES` coordinates the differences are written out, on
    every device: these are the values of `pair_distances`, from which the bars are read, so an edge
    whose reported length is at most a threshold is present. (`torch.cdist` in exact mode takes its
    square root otherwise: sqrt(2) differs in the last bit, and with a threshold equal to a distance
    of the cloud the kernels left out edges of that length on the CPU, where `cdist` was used until
    2026-11-20.) On CUDA the written-out form is also 6 to 28 times faster than `cdist` (256 clouds
    of 256 points in 16 dimensions: 21 ms against 3.3 ms); on the CPU it is 3.5 to 6 times slower
    (256 clouds of 64 points in 16 dimensions: 1.8 against 11 ms, where the H1 kernel takes 446 ms).
    Above that many coordinates the float64 Gram matrix of the centred cloud is used for float32 input
    (`_tuning.WIDE_GRAM`; exact to the precision of float32), float64 input keeps `cdist` by differences
    (exact in float64; the Gram matrix is not), and so does WIDE_GRAM = False.
    Zero distances get a zero gradient in both forms. Wide BF16 clouds use a
    float64 Gram product relative to the closest point of the bounding box to zero.
    '''
    wide_bf16 = x.dtype == torch.bfloat16 and x.shape[-1] > _tuning.DIFFERENCES_MAX_COORDINATES
    if wide_bf16 and _tuning.WIDE_GRAM and x.device.type != "mps":
        # The mean can erase a cluster near zero when another point is
        # order one. Project zero onto the bounding box instead. This
        # removes common offsets without increasing any coordinate.
        lo, hi = torch.aminmax(x.detach(), dim=-2, keepdim=True)
        origin = lo.clamp_min(0) + hi.clamp_max(0)
        y = x.double() - origin.double()
        gram = y @ y.transpose(-2, -1)
        diag = gram.diagonal(dim1=-2, dim2=-1)
        sq = diag.unsqueeze(-1) + diag.unsqueeze(-2) - 2 * gram
        pos = ~(sq <= 0)
        # Cast after the square root. BF16 lengths can have squares
        # below the smallest representable float32.
        return torch.where(pos, torch.where(pos, sq, 1.).sqrt(), 0.).float()
    x = _working(x)
    if x.shape[-1] > _tuning.DIFFERENCES_MAX_COORDINATES and _tuning.WIDE_GRAM and x.device.type != "mps" and x.dtype != torch.float64:
        # many coordinates: the Gram matrix of the centred cloud in float64 (`gram_distances`), 30 times
        # faster than differences on real data (4,096 CIFAR-10 images, 3,072 coordinates: 2.4 against
        # 73.5 ms) and within the rounding of float32 of them (largest difference 4e-6 at distances
        # of 4 and more). Copies of a point come out at about 1e-8 of the spread instead of 0
        out = gram_distances(x[None] if x.dim() == 2 else x, torch.float64)
        return out[0] if x.dim() == 2 else out
    return _differences(x)


def _differences(x: torch.Tensor):
    '''`pairwise_distances` by differences of coordinates at every width (`cloud_bars(order="differences")`): written
    out up to `_tuning.DIFFERENCES_MAX_COORDINATES` coordinates, `torch.cdist` by differences above (exact in the
    precision of the input; its backward pass stores n^2 d numbers).'''
    x = _working(x)
    if x.shape[-1] > _tuning.DIFFERENCES_MAX_COORDINATES:
        return torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
    y = x[None] if x.dim() == 2 else x
    step = max(1, _tuning.DIFFERENCES_CHUNK // (y.shape[0] * y.shape[1] * y.shape[2]))
    sq = torch.cat([(y[:, i:i + step, None] - y[:, None]).square().sum(dim=-1) for i in range(0, y.shape[1], step)], dim=1)
    pos = ~(sq <= 0)                                               # NaN coordinates: NaN distances
    out = torch.where(pos, torch.where(pos, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(sq))
    return out[0] if x.dim() == 2 else out


class _HalfSquares(torch.autograd.Function):
    '''Squared distances (B, n, n) in float32 of half-precision clouds (B, n, d) on CUDA: one product of the
    half-precision values on tensor cores with float32 accumulation (products of bf16 or fp16 values are exact
    in float32), the squared norms from its diagonal, no copy of the cloud in another precision. Not centred:
    centring in half precision rounds every coordinate (relative 2^-9 in bf16), which cost more than it saved
    on activations with rogue coordinates and large common offsets (2026-11-23). The derivative has no kernel
    in PyTorch, hence this rule: grad x = 2 (rowsum(S) x - S x) with S the symmetrised incoming gradient, in
    float32.'''

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        g = torch.bmm(x, x.transpose(1, 2), out_dtype=torch.float32)
        sq = torch.diagonal(g, dim1=1, dim2=2)
        return sq[:, :, None] + sq[:, None, :] - 2.0 * g

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        s = grad + grad.transpose(1, 2)
        y = x.float()
        return (2.0 * (s.sum(dim=2, keepdim=True) * y - torch.bmm(s, y))).to(x.dtype)


def gram_distances(x: torch.Tensor, dtype: torch.dtype | None = None):
    '''
    Distance matrices (B, n, n) of clouds x (B, n, d) from the Gram matrix of the centred
    cloud, O(n^2) memory per cloud also in the backward pass. The Gram matrix loses the small
    distances to cancellation, so by default it is formed in float64 where the device has it.
    `dtype` sets the precision of the Gram matrix. A half precision (bf16, fp16) on CUDA: the
    product of the half-precision values with float32 accumulation, not centred, a float32 result
    (`_HalfSquares`; 8 clouds of 4,096 x 1,024: 2.6 ms against 9.7 in float64, distances within 3e-6,
    2026-11-23); elsewhere half precisions are raised to float32.
    '''
    if dtype in (torch.bfloat16, torch.float16) and x.dtype == dtype and x.device.type == "cuda":
        d2 = _HalfSquares.apply(x)
        pos = ~(d2 <= 0) & ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        return torch.where(pos, torch.where(pos, d2, torch.ones_like(d2)).sqrt(), torch.zeros_like(d2))
    x = _working(x)
    dtype = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
    y = x.to(dtype) if dtype is not None else (x if x.device.type == "mps" else x.double())
    y = y - y.mean(dim=1, keepdim=True)
    sq = (y * y).sum(dim=-1)
    d2 = (sq[:, :, None] + sq[:, None, :] - 2.0 * y @ y.transpose(1, 2)).to(x.dtype)
    pos = ~(d2 <= 0) & ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
    return torch.where(pos, torch.where(pos, d2, torch.ones_like(d2)).sqrt(), torch.zeros_like(d2))


def block_distances(blocks, max_bytes: int = 2 ** 30):
    '''
    Euclidean distance matrix (K, K) of K points whose coordinates come in blocks: an iterable of
    tensors (K, ...), each holding one part of the coordinates of all K points. For clouds that do
    not fit as one (K, d) array, such as K snapshots of the weights of a network, parameter by
    parameter:

        D = block_distances(torch.stack([s[name] for s in states]) for name in states[0])

    Iterates of training differ by far less than their norm, so the Gram matrix of the snapshots
    themselves loses the distances to cancellation (40 snapshots of norm 500 that move by 0.3 per
    step, float32: every distance wrong by more than the smallest one). Here every block is centred at
    the mean of its K rows, in float64 where the device has it (the differences of float32 values are
    then exact), and the Gram matrices of the centred blocks are added up in that precision,
    `max_bytes` of a block at a time. The error is relative to the spread of the K points, not to
    their norm. Two equal points may come out at a distance of 1e-8 of the spread instead of 0.

    Differentiable. The backward pass keeps the centred blocks, 8 K d bytes in all. The result has
    the dtype of the first block (float32 for half precision).
    '''
    total, K, dtype = None, None, None
    for block in blocks:
        block = _working(block).flatten(1)
        if total is None:
            K, dtype = block.shape[0], block.dtype
        require(block.shape[0] == K, "every block holds the same K points along its first axis")
        step = max(1, max_bytes // (8 * K))
        for i in range(0, block.shape[1], step):
            part = block[:, i:i + step]
            part = part if part.device.type == "mps" else part.double()
            part = part - part.mean(dim=0, keepdim=True)
            gram = part @ part.T
            total = gram if total is None else total + gram
    total = (total + total.T) / 2                                  # a product A A^T is symmetric up to its last bits only
    sq = total.diagonal()
    d2 = sq[:, None] + sq[None, :] - 2.0 * total
    pos = ~(d2 <= 0) & ~torch.eye(K, dtype=torch.bool, device=d2.device)
    return torch.where(pos, torch.where(pos, d2, torch.ones_like(d2)).sqrt(), torch.zeros_like(d2)).to(dtype)


def pair_distances(x: torch.Tensor, pairs: torch.Tensor):
    '''
    Distances between the points of selected pairs: x (B, n, d), pairs (B, P, 2) -> (B, P),
    from differences of coordinates. Zero with a zero gradient for a pair (v, v). Half-precision
    input is computed in float32.
    '''
    wide_bf16 = x.dtype == torch.bfloat16 and x.shape[-1] > _tuning.DIFFERENCES_MAX_COORDINATES
    x = _working(x)
    batch = torch.arange(x.shape[0], device=x.device)[:, None]
    delta = x[batch, pairs[..., 0]] - x[batch, pairs[..., 1]]
    if wide_bf16:
        # Normalize only the selected edges. The detached scale cancels
        # algebraically, including in the derivative.
        # The floor protects small upstream gradients in a batch mean.
        scale = delta.detach().abs().amax(dim=-1).clamp_min(2.**-80)
        scale = torch.where(scale.isfinite(), scale, 1.)
        return torch.linalg.vector_norm(delta / scale[..., None], dim=-1) * scale
    sq = delta.square().sum(dim=-1)
    pos = ~(sq <= 0)                                               # NaN coordinates: NaN distances
    return torch.where(pos, torch.where(pos, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(sq))

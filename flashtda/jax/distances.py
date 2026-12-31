'''Distances between points (JAX).'''
import jax
import jax.numpy as jnp

from . import _tuning
from .._checks import require


def _working(x):
    '''Half-precision coordinates (bf16, fp16, as mixed-precision training hands them over) are taken
    to float32: in bf16 the distances fall on a few hundred levels, nearly all tied. Differentiable:
    the gradient returns in the input dtype.'''
    return x.astype(jnp.float32) if x.dtype in (jnp.bfloat16, jnp.float16) else x


def _safe_sqrt(sq, pos):
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


@jax.jit
def _sum_squares(a, b):
    '''Sum over the first axis (the coordinates) of (a - b)^2, by elementwise additions in a fixed order: blocks of
    `_tuning.DIFFERENCES_BLOCK` coordinates, each summed in order and added in order to the total. `_squares` and
    `pair_distances` both use it, so a pair has the same value in both to the bit (the bars order the edges by the
    first and read the lengths from the second). Not a reduction: XLA's autotuner compiled the reduction of the
    differences for 20 to 37 s at 64 to 128 coordinates on some shapes (1,024 to 8,192 points, jax 0.12,
    2026-12-08); this compiles in under 0.6 s on all of them, with no (rows, n, d) temporary. Jitted: outside a jit the
    loop was traced again at every call (250 ms per call of `pairwise_distances`).'''
    d, size = a.shape[0], _tuning.DIFFERENCES_BLOCK

    def part(i, k):
        s = (a[i] - b[i]) ** 2
        for j in range(1, k):
            s = s + (a[i + j] - b[i + j]) ** 2
        return s
    total = jnp.zeros(jnp.broadcast_shapes(a.shape[1:], b.shape[1:]), jnp.result_type(a, b))
    if d >= size:
        total = jax.lax.fori_loop(0, d // size, lambda c, t: t + part(c * size, size), total)
    if d % size:
        total = total + part(d - d % size, d % size)
    return total


def _squares(x):
    '''Squared distances (n, n) by differences of coordinates, O(n^2) memory.'''
    y = x.T
    return _sum_squares(y[:, :, None], y[:, None, :])


@jax.custom_jvp
def _distances(x):
    sq = _squares(x)
    return _safe_sqrt(sq, ~(sq <= 0))


@_distances.defjvp
def _distances_jvp(primals, tangents):
    # dD_ij = (x_i - x_j).(dx_i - dx_j) / D_ij, from two matrix products of the centred cloud (linear in dx,
    # so JAX transposes it for the gradient: O(n^2) memory, no (n, n, d) array). The products cancel where
    # the points are much closer than their distance from the centre: a relative error of the derivative
    # of about eps |x| / D_ij. Zero distances have a zero derivative.
    (x,), (dx,) = primals, tangents
    D = _distances(x)
    y, dy = x - jnp.mean(x, axis=0), dx - jnp.mean(dx, axis=0)
    a = jnp.sum(y * dy, axis=-1)
    m = jnp.matmul(y, dy.T, precision=jax.lax.Precision.HIGHEST)
    pos = D > 0
    return D, jnp.where(pos, (a[:, None] + a[None, :] - m - m.T) / jnp.where(pos, D, 1.0), 0.0)


def pairwise_distances(x):
    '''
    Euclidean distance matrix (n, n) of the rows of x (n, d), as in PyTorch: up to
    `_tuning.DIFFERENCES_MAX_COORDINATES` coordinates (128) from differences of coordinates, exact
    (the values of `pair_distances` to the bit); above, with `jax_enable_x64` on, from the Gram matrix of
    the centred cloud in float64, one matrix product (`gram_distances`; exact to the precision of
    float32, as PyTorch's float64 Gram). Without x64 wide clouds keep the differences: the float32 Gram
    matrix loses distances much shorter than the spread of the cloud (an error of about eps spread^2 /
    length; 17 times the length on clusters of radius 1e-3 in 768 coordinates), and differences cost
    5 to 8 times its time (8,192 points in 3,072 coordinates: 64 against 8 ms on a shared GPU,
    2026-12-08); `gram_distances` stays available. Float64 input keeps the differences. Differentiable
    (forward and reverse mode) with O(n^2) memory. Half-precision input is computed in float32.
    '''
    x = _working(x)
    if x.shape[-1] > _tuning.DIFFERENCES_MAX_COORDINATES and x.dtype != jnp.float64 and jax.config.jax_enable_x64:
        return gram_distances(x.astype(jnp.float64)).astype(x.dtype)
    return _distances(x)


def _pair_distances(x):
    '''`pairwise_distances` for finding pairs, without a gradient (callers stop it first): above
    `_tuning.DIFFERENCES_MAX_COORDINATES` coordinates the float64 Gram matrix of the centred cloud even without
    `jax_enable_x64`, which is turned on inside this function only (`jax.enable_x64`): exact to the precision of
    float32, as PyTorch's `pairwise_distances` (on 8 clusters of 16 points in 768 coordinates, 2.9e-7 relative error
    where the float32 Gram matrix is off by 689 %, 2026-12-11). Not for gradients: they would be traced outside the
    switch, in float32. Older JAX releases without a stable local x64 context, float64 input and
    narrow clouds use `pairwise_distances`.'''
    bf16 = x.dtype == jnp.bfloat16
    x = _working(x)
    if not hasattr(jax, "enable_x64"):
        return pairwise_distances(x)
    if x.shape[-1] > _tuning.DIFFERENCES_MAX_COORDINATES and x.dtype != jnp.float64:
        with jax.enable_x64(True):
            if bf16:
                # The closest point of the bounding box to zero removes
                # common offsets without losing tiny points to centring.
                origin = jnp.maximum(x.min(axis=0), 0) + jnp.minimum(x.max(axis=0), 0)
                y = x.astype(jnp.float64) - origin.astype(jnp.float64)
                gram = y @ y.T
                diag = jnp.diagonal(gram)
                sq = diag[:, None] + diag[None, :] - 2 * gram
                return _safe_sqrt(sq, ~(sq <= 0)).astype(x.dtype)
            return gram_distances(x.astype(jnp.float64)).astype(x.dtype)
    return _distances(x)


def _differences(x):
    '''`pairwise_distances` by differences of coordinates at every width (`cloud_bars(order="differences")`): unscaled for
    wide BF16 inputs. Without `jax_enable_x64` the same as `pairwise_distances`.'''
    return _distances(_working(x))


def _cuda_half_gram(x):
    # The Triton GEMM autotuner in JAX 0.12.0.1 and 0.12.1 can segfault compiling
    # vmap of this product on H100, for both half types (benchmarks/check_wide_jax.py).
    # Widen before the dot and prevent TF32 rounding. Leave global XLA flags alone.
    y = x.astype(jnp.float32)
    return jnp.matmul(y, y.T, precision=jax.lax.Precision.HIGHEST)


def gram_distances(x):
    '''
    Euclidean distance matrix (n, n) of the rows of x (n, d) from the Gram matrix of the centred
    cloud (one matrix product, O(n^2) memory also in the backward pass), with a finite gradient
    on the diagonal. In float32 the small distances lose precision to cancellation. Half-precision
    input (bf16, fp16): the product of the half-precision values with float32 accumulation (exact
    products), not centred, the squared norms from its diagonal, a float32 result. On CUDA the
    operands are widened to float32 before multiplication to avoid a compiler crash.
    '''
    if x.dtype in (jnp.bfloat16, jnp.float16):
        g = jax.lax.platform_dependent(
            x, cuda=_cuda_half_gram,
            default=lambda y: jnp.matmul(y, y.T, preferred_element_type=jnp.float32))
        sq = jnp.diagonal(g)
        d2 = sq[:, None] + sq[None, :] - 2.0 * g
        return _safe_sqrt(d2, ~(d2 <= 0) & ~jnp.eye(x.shape[0], dtype=bool))
    x = _working(x)
    x = x - jnp.mean(x, axis=0, keepdims=True)
    sq = jnp.sum(x * x, axis=-1)
    # full precision: on GPUs a float32 product defaults to TF32, distances off by 3e-3 at 64 points
    d2 = sq[:, None] + sq[None, :] - 2.0 * jnp.matmul(x, x.T, precision=jax.lax.Precision.HIGHEST)
    return _safe_sqrt(d2, ~(d2 <= 0) & ~jnp.eye(x.shape[0], dtype=bool))


def block_distances(blocks, max_bytes: int = 2 ** 30):
    '''
    Euclidean distance matrix (K, K) of K points whose coordinates come in blocks: an iterable of
    arrays (K, ...), each holding one part of the coordinates of all K points, such as K snapshots of
    the weights of a network, parameter by parameter (`flashtda.torch.distances.block_distances`).
    Every block is centred at the mean of its K rows and the Gram matrices of the centred blocks
    are added up, `max_bytes` of a block at a time: the error is relative to the spread of the K
    points, not to their norm. With `jax_enable_x64` this is done in float64 (exact differences of
    float32 values); without it in float32, where distances below about 1e-3 of the spread lose
    their digits. Differentiable; the result has the dtype of the first block.
    '''
    total, K, dtype = None, None, None
    for block in blocks:
        block = _working(jnp.asarray(block))
        block = block.reshape(block.shape[0], -1)
        if total is None:
            K, dtype = block.shape[0], block.dtype
        require(block.shape[0] == K, "every block holds the same K points along its first axis")
        step = max(1, max_bytes // (8 * K))
        for i in range(0, block.shape[1], step):
            part = block[:, i:i + step].astype(jnp.float64 if jax.config.jax_enable_x64 else block.dtype)
            part = part - jnp.mean(part, axis=0, keepdims=True)
            gram = jnp.matmul(part, part.T, precision=jax.lax.Precision.HIGHEST)
            total = gram if total is None else total + gram
    total = (total + total.T) / 2
    sq = jnp.diagonal(total)
    d2 = sq[:, None] + sq[None, :] - 2.0 * total
    return _safe_sqrt(d2, ~(d2 <= 0) & ~jnp.eye(K, dtype=bool)).astype(dtype)


def pair_distances(x, pairs):
    '''
    Distances between the points of selected pairs: x (n, d), pairs (P, 2) -> (P,), from
    differences of coordinates, rescaled for wide BF16 inputs to protect tiny lengths. Zero with a zero gradient for a pair (v, v). Half-precision input is computed in
    float32.
    '''
    wide_bf16 = x.dtype == jnp.bfloat16 and x.shape[-1] > _tuning.DIFFERENCES_MAX_COORDINATES
    x = _working(x)
    if wide_bf16:
        delta = x[pairs[:, 0]] - x[pairs[:, 1]]
        # Scale before squaring. The scale cancels in the derivative.
        # The floor protects small upstream gradients in a batch mean.
        scale = jax.lax.stop_gradient(jnp.max(jnp.abs(delta), axis=-1))
        scale = jnp.where(jnp.isfinite(scale), jnp.maximum(scale, 2.**-80), 1.)
        sq = jnp.sum((delta / scale[:, None]) ** 2, axis=-1)
        return _safe_sqrt(sq, ~(sq <= 0)) * scale
    return _lengths(x[pairs[:, 0]], x[pairs[:, 1]])


@jax.custom_jvp
def _lengths(a, b):
    '''|a_p - b_p| of rows (P, d), summed as `_sum_squares` sums them.'''
    sq = _sum_squares(a.T, b.T)
    return _safe_sqrt(sq, ~(sq <= 0))


@_lengths.defjvp
def _lengths_jvp(primals, tangents):
    # d|a - b| = (a - b).(da - db) / |a - b|, one reduction: the derivative needs no fixed order (only the values are
    # compared to the bit). Differentiated through `_sum_squares`' loop instead, the gradient of 1,023 pairs in 3,072
    # coordinates took 14.6 against 1.1 ms for the values (H100, 2026-12-09)
    (a, b), (da, db) = primals, tangents
    D = _lengths(a, b)
    pos = D > 0
    return D, jnp.where(pos, jnp.sum((a - b) * (da - db), axis=-1) / jnp.where(pos, D, 1.0), 0.0)

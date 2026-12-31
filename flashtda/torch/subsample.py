'''
Persistence of random subsamples of a point cloud, averaged over the subsamples (PyTorch).

Let X be a cloud of n points. The Rips H0 or H1 bars of `count` random subsets of `size` points
are computed in one batch, a summary of the bars (persistence landscape, total persistence) is
evaluated for every subset and averaged. The cost does not depend on n beyond the gather, so the
loss applies to clouds that are far too large for an exact computation.

The average landscape of subsamples is stable with respect to the Wasserstein distance between
the sampled measures and converges at the rate count^(-1/2) (Chazal, Fasy, Lecci, Michel,
Rinaldo, Wasserman, "Subsampling methods for persistent homology", ICML 2015). It estimates the
expected landscape of a sample of `size` points. This is not the landscape of X, and the
difference does not vanish when `count` grows.

Clouds given by coordinates: the bar values come from the coordinates of the paired points
(`flashtda.torch.bars.cloud_bars`). By default the pairs are found through the Gram matrix,
which is fast, see `subset_bars` for the exact alternative.

    idx = sample_subsets(len(x), size=64, count=512)
    grid = torch.linspace(0, 2, 64)
    loss = (mean_landscape(x, idx, grid) - mean_landscape(y, idx, grid)).square().mean()
'''
import torch

from .bars import _without_nan, cloud_bars, rips_bars
from .distances import gram_distances, pairwise_distances
from .summaries import landscapes, total_persistence
from .._checks import require


def sample_subsets(n: int, size: int, count: int, generator: torch.Generator | None = None, device=None):
    '''
    `count` subsets of `size` distinct indices out of n, uniformly at random.
    Returns a (count, size) long tensor. The generator must live on `device`.
    '''
    require(0 < size <= n, 'size must be between 1 and the number of points')
    rows = max(1, min(count, 2 ** 26 // n))                        # at most 2^26 random numbers at a time
    return torch.cat([torch.rand((min(rows, count - i), n), generator=generator, device=device).topk(size, dim=1).indices
                      for i in range(0, count, rows)])


def landmark_subsets(x: torch.Tensor, size: int, count: int, dist: bool = False, generator: torch.Generator | None = None):
    '''
    `count` subsets of `size` points of the cloud x (n, d), or of a distance matrix x (n, n) if
    dist = True, by farthest-point sampling: the first point of a subset is uniformly random and
    every next one is the farthest from those already chosen. Returns a (count, size) long
    tensor, to be used like the result of `sample_subsets`.

    If eps is the largest distance from a point of x to a subset, the bars of the subset are
    within 2 eps of the bars of x in the bottleneck distance (stability of the Rips filtration),
    and eps is at most twice the smallest possible for `size` points. Unlike a uniform subset,
    a subset of landmarks follows the shape of x and not its density, and it contains outliers.
    The generator must live on the device of x. Memory: count * n distances.
    '''
    x = x.detach()
    n = x.shape[0]
    require(0 < size <= n, 'size must be between 1 and the number of points')
    # NaN is +inf (user, 2026-12-07); a point with NaN coordinates (NaN distances) is left out: never chosen but at random
    nan = x.isnan()
    out = nan.any(dim=1) & (nan | torch.eye(n, dtype=torch.bool, device=x.device)).all(dim=1) if dist else nan.any(dim=1)

    def distances(i):
        d = x[i] if dist else torch.cdist(x[i], x)
        return torch.where(out, float("-inf"), torch.where(d.isnan(), float("inf"), d))

    idx = torch.empty((count, size), dtype=torch.long, device=x.device)
    idx[:, 0] = torch.randint(n, (count,), generator=generator, device=x.device)
    far = distances(idx[:, 0])                                     # (count, n) distance to the chosen points
    for k in range(1, size):
        idx[:, k] = far.argmax(dim=1)
        far = torch.minimum(far, distances(idx[:, k]))
    return idx


def subset_distances(x: torch.Tensor, idx: torch.Tensor, dist: bool = False):
    '''
    Distance matrices (count, size, size) of the subsets `idx` of the cloud x (n, d),
    or of the points of a distance matrix x (n, n) if dist = True.
    '''
    return x[idx[:, :, None], idx[:, None, :]] if dist else pairwise_distances(x[idx])


def _chunks(x, idx, dim, dist, values, max_bytes):
    size, count = idx.shape[1], idx.shape[0]
    # per subset: the distance matrix and the copies the spanning tree works on, about 32 size^2
    # bytes, in dimension 0; tables of the kernel, about 8 size^3 bytes in dimension 1 and 4 size^4
    # in dimension 2; and for coordinates
    # the subset itself and the points of its pairs, about 8 times its own memory
    per = (32 * size ** 2, 8 * size ** 3, 4 * size ** 4)[dim] + (0 if dist else 8 * size * x.shape[-1] * x.element_size())
    rows = max(1, min(count, max_bytes // max(per, 1)))
    for i in range(0, count, rows):
        part = idx[i:i + rows]
        if dist:
            yield rips_bars(x[part[:, :, None], part[:, None, :]], dim)
        elif values in ("points", "hybrid"):
            yield cloud_bars(x[part], dim, "exact" if values == "points" else "gram")
        else:
            require(values == "gram", "values must be 'points', 'hybrid' or 'gram'")
            c, out = _without_nan(x[part])                         # a point with a NaN coordinate is left out
            yield rips_bars(torch.where(out[:, :, None] | out[:, None, :], float("inf"), gram_distances(c)), dim)


def subset_bars(x: torch.Tensor, idx: torch.Tensor, dim: int = 1, dist: bool = False, values: str = "hybrid",
                max_bytes: int = 2 ** 31):
    '''
    Bars of the subsets `idx` (count, size) of the cloud x.

    Args:
    x: (n, d) points, or an (n, n) distance matrix if dist = True
    dim: 0, 1 or 2
    values: for points. "hybrid" (default): pairs from the Gram matrix in the precision of x,
    bar values from the coordinates of the paired points. Fast, and nearly equal distances may
    be ordered differently. "points": pairs from distances by differences of coordinates,
    values as in "hybrid". Exact in the precision of x. "gram": pairs and values from distance
    matrices formed through the Gram matrix in float64
    max_bytes: the subsets are processed in chunks of about this much working memory

    Returns
    bars: (count, P, 2) tensor of [birth, death], differentiable with respect to x, zero on the padding
    mask: (count, P) bool tensor, False on the padding
    '''
    parts = list(_chunks(x, idx, dim, dist, values, max_bytes))
    P = max(b.shape[1] for b, _ in parts)
    pad = torch.nn.functional.pad
    return (torch.cat([pad(b, (0, 0, 0, P - b.shape[1])) for b, _ in parts]),
            torch.cat([pad(m, (0, P - m.shape[1])) for _, m in parts]))


def mean_landscape(x: torch.Tensor, idx: torch.Tensor, grid: torch.Tensor, levels: int = 3, dim: int = 1,
                   dist: bool = False, values: str = "hybrid", max_bytes: int = 2 ** 31):
    '''
    Average persistence landscape (levels, T) of the subsets `idx` of the cloud x,
    differentiable with respect to x. See `subset_bars` for the arguments.
    '''
    return sum(landscapes(b, m, grid, levels).sum(dim=0) for b, m in _chunks(x, idx, dim, dist, values, max_bytes)) / idx.shape[0]


def mean_total_persistence(x: torch.Tensor, idx: torch.Tensor, p: float = 1.0, dim: int = 1, dist: bool = False,
                           values: str = "hybrid", max_bytes: int = 2 ** 31):
    '''Average total persistence of the subsets `idx` of the cloud x, differentiable with respect to x.'''
    return sum(total_persistence(b, m, p).sum() for b, m in _chunks(x, idx, dim, dist, values, max_bytes)) / idx.shape[0]


def ph_dimension(x: torch.Tensor, dim: int = 0, alpha: float = 1.0, sizes=None, subsets: int = 7, dist: bool = False,
                 values: str = "hybrid", generator: torch.Generator | None = None, max_bytes: int = 2 ** 31):
    '''
    Persistent-homology dimension of the cloud x in degree `dim`.

    Let E(n) be the sum of (death - birth)^alpha over the bars of degree `dim` of n points of the
    cloud. For a set of dimension d it grows like n^((d - alpha) / d), so with m the slope of log E
    against log n the dimension is alpha / (1 - m) (degree 0: Kozma, Lotker, Stupp; Schweinhart,
    "Fractal dimension and the persistent homology of random geometric complexes", for the degrees
    above; the estimator from subsets of one cloud: Birdal, Lou, Guibas, Simsekli, "Intrinsic
    dimension, persistent homology and generalization in neural networks", NeurIPS 2021, Alg. 1).
    Here E(n) is the mean over `subsets` random subsets of n points, and m the least-squares slope
    over `sizes`.

    Args:
    x: (n, d) points, or an (n, n) distance matrix if dist = True (`distances.block_distances` for
    snapshots of the weights of a network)
    dim: 0, 1 or 2
    sizes: the numbers of points; by default 8 sizes from 40 to n at equal steps
    subsets: random subsets per size (one, the cloud itself, for the size n)
    values, max_bytes: as in `subset_bars`

    Returns:
    dimension: a scalar, differentiable with respect to x. When E grows as fast as n, as it does
    for a cloud with far more coordinates than points, m reaches 1 and the result is infinite or
    negative: no finite dimension can be read off a sample of this size
    sizes: (S,) the sizes used
    E: (S, subsets) the sums of every subset, for other fits (the median over the subsets:
    Tulchinskii et al., "Intrinsic dimension estimation for robust detection of AI-generated
    texts", NeurIPS 2023), and for the dimension scale by scale: the slope between two neighbouring
    sizes gives the dimension at the spacing of that many points (a set with 2 wide directions and
    10 that are 0.01 thick reads 2.1 up to 200 points and 5.1 at 20,000)
    '''
    n = x.shape[0]
    if sizes is None:
        require(n >= 80, "sizes: the default ones start at 40 points; give `sizes` for a cloud of fewer than 80 points")
        sizes = torch.linspace(40, n, 8).round().long().tolist()
    sizes = sorted({int(size) for size in sizes})
    require(len(sizes) >= 2 and sizes[0] >= 2 and sizes[-1] <= n, "sizes: at least two different numbers of points between 2 and n")
    device = x.device if generator is None else generator.device
    rows = []
    for size in sizes:
        idx = torch.arange(n, device=x.device)[None] if size == n else sample_subsets(n, size, subsets, generator, device).to(x.device)
        rows.append(torch.cat([total_persistence(b, m, alpha) for b, m in _chunks(x, idx, dim, dist, values, max_bytes)]).expand(subsets))
    E = torch.stack(rows)
    mean = E.mean(dim=1)
    if not bool((mean > 0).all()):                              # the message only then: under grad `mean` is traced (2026-12-08)
        raise ValueError(f"no bars of degree {dim} at {[size for size, e in zip(sizes, mean.tolist()) if e <= 0]} points: use larger sizes")
    u = torch.log(torch.tensor(sizes, dtype=E.dtype, device=E.device))
    u = u - u.mean()
    slope = (u * torch.log(mean)).sum() / u.square().sum()
    return alpha / (1 - slope), torch.tensor(sizes, device=E.device), E

'''The compiled kernels (`flashtda.torch._compiled`, fatbins through the CUDA driver) against the tensor kernels.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the compiled kernels are for CUDA", allow_module_level=True)
from flashtda.torch import _driver  # noqa: E402
if not _driver.loadable():
    pytest.skip("the kernels are not built: python scripts/build_kernels.py", allow_module_level=True)

from flashtda.torch import _tuning  # noqa: E402
from flashtda.torch.cubical import cubical_pairs  # noqa: E402
from test_cubical_torch import images  # noqa: E402


def pairs(x, dim, construction):
    '''The pairs of every image as sorted rows (birth pixel, death pixel), and its essential pixels.'''
    birth, death, mask, essential = cubical_pairs(x, dim, construction)
    out = []
    for i in range(len(x)):
        rows = torch.stack((birth[i][mask[i]], death[i][mask[i]]), 1).cpu().numpy()
        out.append((rows[np.lexsort((rows[:, 1], rows[:, 0]))], essential[i].nonzero()[:, 0].cpu().numpy()))
    return out


def both(x, dim, construction, monkeypatch):
    monkeypatch.setattr(_tuning, "COMPILED", True)
    got = pairs(x, dim, construction)
    monkeypatch.setattr(_tuning, "COMPILED", False)
    return got, pairs(x, dim, construction)


@pytest.mark.parametrize("shape", [(24, 17), (1, 9), (9, 8, 10), (2, 9, 2)])
@pytest.mark.parametrize("kind", ["float", "ties", "smooth", "constant", "background"])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_same_pixels_as_the_tensor_kernels(shape, kind, construction, monkeypatch):
    # the same pixels, not only the same bars, also with equal values: both order the edges between basins by the ranks
    # of their later and earlier pixels
    x = torch.tensor(images(kind, shape, np.random.default_rng(len(kind) + shape[0]), B=3), device="cuda")
    for dim in range(len(shape)):
        got, want = both(x, dim, construction, monkeypatch)
        for a, b in zip(got, want):
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("shape", [(40, 33), (14, 12, 13)])
@pytest.mark.parametrize("construction", ["T", "V"])
def test_infinite_regions_binary_images_and_repeats(shape, construction, monkeypatch):
    rng = np.random.default_rng(len(shape))
    smooth = images("smooth", shape, rng, B=4)
    smooth[0, :3], smooth[1, ..., 5:], smooth[2] = np.inf, np.inf, np.inf
    for x in (smooth, (rng.random((4,) + shape) < 0.5).astype(float)):
        x = torch.tensor(x, device="cuda")
        for dim in range(len(shape)):
            for _ in range(5):                                     # the kernels use atomic operations: every run the same
                got, want = both(x, dim, construction, monkeypatch)
                for a, b in zip(got, want):
                    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_large_graphs_go_through_the_rounds(monkeypatch):
    from flashtda.torch import _compiled
    called = []
    monkeypatch.setattr(_compiled, "elder", lambda *a, f=_compiled.elder: called.append(1) or f(*a))
    monkeypatch.setattr(_tuning, "COMPILED_MAX_EDGES", 8)
    cubical_pairs(torch.rand(2, 32, 32, device="cuda"), 0)
    assert called


@pytest.mark.parametrize("kind", ["float32", "float64", "equal distances", "duplicate points", "absent edges"])
def test_spanning_trees_as_the_tensor_kernel(kind):
    # `_compiled.mst` (the default on a GPU with CuPy) gives the edges of `mst._mst_boruvka` in the same order
    from flashtda.torch import mst
    rng = np.random.default_rng(len(kind))
    for B, n in ((1, 2), (3, 7), (5, 64), (2, 301), (1, 1500)):
        x = rng.standard_normal((B, n, 3))
        if kind == "equal distances":
            x = np.round(x)
        if kind == "duplicate points":
            x[:, n // 2:] = x[:, :n - n // 2]
        x = torch.tensor(x, dtype=torch.float64 if kind == "float64" else torch.float32, device="cuda")
        D = torch.cdist(x, x)
        if kind == "absent edges":
            D = D.masked_fill(torch.rand_like(D) < 0.2, float("inf"))
            D = torch.minimum(D, D.transpose(1, 2))
        assert torch.equal(mst.mst_edges(D), mst.mst_edges(D, method="boruvka"))


def test_reduction_as_the_tensor_rounds():
    # `_compiled.reduce` (what `_f2.reduce` uses on a GPU with CuPy above the size of its dense table): the owners and the reduced columns of `reduce_compacting`
    from flashtda.torch import _compiled, _f2
    rng = np.random.default_rng(0)
    bits = _f2.word_bits(torch.device("cuda"))
    for trial in range(60):
        B, K, G = int(rng.integers(1, 6)), int(rng.integers(1, 300)), int(rng.integers(1, 600))
        W = -(-K // bits)
        j, k = np.nonzero(rng.random((G, K)) < rng.choice([0.01, 0.05, 0.3]))
        cloud = torch.tensor(np.sort(rng.integers(0, B, G)), device="cuda")
        word, value = _f2.unit(torch.tensor(k, device="cuda"), bits)
        vecs = torch.zeros(G * W, dtype=torch.long, device="cuda").index_add_(0, torch.tensor(j, device="cuda") * W + word, value).view(G, W)
        a, b = vecs.clone(), vecs.clone()
        assert torch.equal(_compiled.reduce(a, cloud, B, K, bits), _f2.reduce_compacting(b, cloud, B, K, bits)) and torch.equal(a, b)


@pytest.mark.parametrize("n", [40, 200])
def test_rips_pairs_with_and_without_the_compiled_kernels(n, monkeypatch):
    from flashtda.torch import h1, h2
    x = torch.randn(3, n, 4, device="cuda", generator=torch.Generator("cuda").manual_seed(n))
    D = torch.cdist(x, x)
    for kernel in (h1.rips_h1_pairs,) + ((h2.rips_h2_pairs,) if n <= 40 else ()):
        monkeypatch.setattr(_tuning, "COMPILED", True)
        got = kernel(D)
        monkeypatch.setattr(_tuning, "COMPILED", False)
        for a, b in zip(got, kernel(D)):
            assert torch.equal(a, b)


def clouds(kind, B, n, seed):
    '''Distance matrices (B, n, n) of clouds of one kind, symmetric, in float64.'''
    g = torch.Generator().manual_seed(seed)
    if kind == "circle":
        t = torch.rand(B, n, generator=g, dtype=torch.float64) * 6.283
        x = torch.stack((t.cos(), t.sin()), -1) + 0.05 * torch.randn(B, n, 2, generator=g, dtype=torch.float64)
    elif kind == "grid":                                           # equal distances, ordered by the stable sort
        side = int(n ** 0.5)
        x = torch.stack(torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij"), -1).reshape(1, -1, 2).double().expand(B, -1, -1)
    else:
        x = torch.randn(B, n, int(kind), generator=g, dtype=torch.float64)
    return torch.cdist(x, x).cuda()


@pytest.mark.parametrize("kind, B, n", [("2", 1, 300), ("3", 5, 64), ("8", 3, 200), ("64", 1, 400), ("circle", 2, 400), ("grid", 2, 144)])
@pytest.mark.parametrize("quantile", [None, 0.2])
def test_dense_h1_lunes_as_the_tensor_blocks(kind, B, n, quantile, monkeypatch):
    # the table step and the component rule of the dense H1 kernel as warps per edge and per candidate (`_compiled.lunes`,
    # `lune_keep`) against the tensor blocks: the same pairs, and the rule keeps as many generators
    from flashtda.torch import _f2, h1
    D = clouds(kind, B, n, len(kind) + n)
    threshold = None if quantile is None else float(D[0].flatten().quantile(quantile))   # a cutoff with pairs below it
    reduced = []
    monkeypatch.setattr(_f2.Packed, "reduce", lambda self, vecs, *a, f=_f2.Packed.reduce: reduced.append(vecs.shape[0]) or f(self, vecs, *a))
    for components in (True, False):
        got = {}
        for compiled in (True, False):
            monkeypatch.setattr(_tuning, "COMPILED", compiled)
            reduced.clear()
            got[compiled] = h1.rips_h1_pairs(D, components, threshold), list(reduced)
        assert int(got[True][0][2].sum()) > 0
        assert all(torch.equal(a, b) for a, b in zip(got[True][0], got[False][0])) and got[True][1] == got[False][1]


def h0_clouds():
    g = torch.Generator().manual_seed(5)
    y = torch.randn(2, 150, 3, generator=g)
    y[0, 4] = float("nan")                                         # absent points
    y[1, ::10, 1] = float("nan")
    y[1, 3, 0] = float("inf")                                      # NaN distances
    grid = torch.stack(torch.meshgrid(torch.arange(9.), torch.arange(9.), indexing="ij"), -1).reshape(1, -1, 2)
    return {"gauss": torch.randn(3, 200, 8, generator=g), "float64": torch.randn(2, 300, 3, generator=g, dtype=torch.float64),
            "two points": torch.randn(4, 2, 5, generator=g), "grid with ties": grid, "nan and inf": y,
            "bf16": torch.randn(2, 128, 16, generator=g).bfloat16(), "128 coordinates": torch.randn(1, 300, 128, generator=g)}


@pytest.mark.parametrize("name", list(h0_clouds()))
@pytest.mark.parametrize("quantile, essential", [(None, None), (0.3, None), (None, 5.0), (0.3, 3.0)])
def test_degree_0_of_clouds_without_the_distance_matrix(name, quantile, essential, monkeypatch):
    # `cloud_bars` in degree 0 through spanning trees of the coordinates (`_compiled.mst_points`): the same edges in the
    # same order as the compiled trees of the distance matrices, and against the tensor route (whose trees list the edges
    # in another order for small inputs) the same bars, masks and gradients up to that order
    from flashtda.torch import _compiled, bars, distances
    x = h0_clouds()[name].cuda()
    D = distances.pairwise_distances(torch.where(x.isnan().any(-1, keepdim=True), float("nan"), x))
    bad = D.isnan() | D.isinf()
    tree = torch.stack(_compiled.mst(D.masked_fill(bad, float("inf"))), -1)
    assert torch.equal(torch.stack(_compiled.mst_points(distances._working(x)), -1), tree)
    finite = D[~bad & (D > 0)]                                    # off the diagonal
    threshold = None if quantile is None else float(finite.float().quantile(quantile))
    out = {}
    for compiled in (True, False):
        monkeypatch.setattr(_tuning, "COMPILED", compiled)
        y = x.clone().requires_grad_()
        b, m = bars.cloud_bars(y, 0, order="exact", threshold=threshold, essential=essential)
        b.nan_to_num(posinf=0.0).sum().backward()
        key = torch.where(m[..., None], b, float("-inf")).flatten(1).float()
        out[compiled] = key.sort(dim=1).values, m.sum(dim=1), y.grad
    assert int(out[True][1].sum()) > 0
    assert torch.equal(out[True][0], out[False][0]) and torch.equal(out[True][1], out[False][1])
    assert torch.allclose(out[True][2].float(), out[False][2].float(), atol=1e-5)


@pytest.mark.parametrize("limit", [0, 16])
def test_elder_rule_in_rounds_as_kruskal(limit, monkeypatch):
    # `_compiled.elder` (graphs above `_tuning.COMPILED_MAX_EDGES`) against `_compiled.kruskal`: random multigraphs, paths
    # whose ages fall towards one end (one node dies per round there), nodes numbered per graph and over the graphs
    from flashtda.torch import _compiled
    rng = np.random.default_rng(limit)
    for trial in range(60):
        G, M = int(rng.integers(1, 5)), int(rng.integers(2, 300))
        per = [int(rng.integers(0, 4 * M)) for _ in range(G)]
        start = torch.tensor(np.concatenate(([0], np.cumsum(per))), device="cuda")
        u, v = (torch.tensor(rng.integers(0, M, sum(per)), device="cuda") for _ in range(2))
        age = torch.stack([torch.randperm(M, device="cuda") for _ in range(G)]).reshape(-1)
        if trial % 3 == 1:
            start, u, age = torch.tensor([0, M - 1], device="cuda"), torch.arange(M - 1, device="cuda").flip(0), torch.arange(M, device="cuda")
            v = u + 1
        for nodes in (M, 0) if start.shape[0] == 2 else (M,):
            monkeypatch.setattr(_tuning, "COMPILED_MAX_EDGES", 1 << 30)
            want = _compiled.kruskal(start, u, v, age, nodes)
            monkeypatch.setattr(_tuning, "COMPILED_MAX_EDGES", limit)
            assert torch.equal(_compiled.elder(start, u, v, age, nodes), want)


def test_same_pixels_on_large_graphs(monkeypatch):
    # rough inputs whose graphs of basins go through the rounds (a limit of 64 edges for the sequential kernel)
    monkeypatch.setattr(_tuning, "COMPILED_MAX_EDGES", 64)
    rng = np.random.default_rng(0)
    for x in (rng.random((3, 96, 80)), np.round(3 * rng.random((2, 20, 24, 22))), rng.random((2, 24, 20, 22))):
        x = torch.tensor(x, device="cuda")
        for construction in "TV":
            for dim in range(x.dim() - 1):
                got, want = both(x, dim, construction, monkeypatch)
                monkeypatch.setattr(_tuning, "COMPILED_MAX_EDGES", 64)
                for a, b in zip(got, want):
                    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("cooperative", [True, False])
def test_sparse_reduction_as_the_tensor_rounds(cooperative, monkeypatch):
    # `_compiled.reduce_sparse` (matrices too large for packed bits) gives the owners of `_f2.reduce_rows`: in one
    # cooperative launch on the columns that can change (long merges by a block; arenas that fill up and launch again,
    # dense matrices) and over all columns (GPUs without cooperative launches)
    from flashtda.torch import _compiled, _f2
    if not cooperative:
        monkeypatch.setattr(_driver.Function, "resident", lambda self, block, device: 0)
    rng = np.random.default_rng(1)
    for trial in range(60):
        B, K, G = int(rng.integers(1, 5)), int(rng.integers(1, 400)), int(rng.integers(1, 800))
        j, k = np.nonzero(rng.random((G, K)) < rng.choice([0.005, 0.02, 0.1, 0.4]))
        j, k = torch.tensor(j, device="cuda"), torch.tensor(k, device="cuda")
        cloud = torch.tensor(np.sort(rng.integers(0, B, G)), device="cuda")
        assert torch.equal(_compiled.reduce_sparse(j, k, cloud, B, K), _f2.reduce_rows(j, k, cloud, B, K))


@pytest.mark.parametrize("cooperative", [True, False])
def test_sparse_reduction_columns(cooperative, monkeypatch):
    # the reduced columns (`columns=True`, for `clique.h2_pairs`): every one is its column plus earlier columns of its
    # cloud (over GF(2)), and owns its pivot
    from flashtda.torch import _compiled
    if not cooperative:
        monkeypatch.setattr(_driver.Function, "resident", lambda self, block, device: 0)
    rng = np.random.default_rng(3)
    for trial in range(12):
        B, K, G = int(rng.integers(1, 3)), int(rng.integers(20, 300)), int(rng.integers(20, 400))
        D = rng.random((G, K)) < rng.choice([0.01, 0.05, 0.5])
        cloud = np.sort(rng.integers(0, B, G))
        j, k = np.nonzero(D)
        owner, seg, coords = _compiled.reduce_sparse(torch.tensor(j, device="cuda"), torch.tensor(k, device="cuda"),
                                                     torch.tensor(cloud, device="cuda"), B, K, columns=True)
        R = np.zeros((G, K), dtype=bool)
        R[seg.cpu().numpy(), coords.cpu().numpy()] = True
        owner = owner.cpu().numpy()
        for c in range(G):
            if R[c].any():
                assert owner[cloud[c] * K + np.nonzero(R[c])[0].max()] == c
            earlier = D[:c][cloud[:c] == cloud[c]].astype(np.uint8)
            assert _in_span(earlier, (R[c] ^ D[c]).astype(np.uint8))


def _in_span(rows, v):
    """Whether v is a sum of rows over GF(2)."""
    rows, v = rows.copy(), v.copy()
    for col in range(v.shape[0]):
        pivot = np.nonzero(rows[:, col])[0]
        if pivot.shape[0] == 0:
            continue
        p = rows[pivot[0]].copy()
        rows = rows[np.arange(rows.shape[0]) != pivot[0]]
        rows[rows[:, col] == 1] ^= p
        if v[col]:
            v ^= p
    return not v.any()


def test_on_the_current_stream_of_the_caller():
    # The kernels must run on PyTorch's current stream, in order with the operations that make their inputs and read
    # their outputs. On another stream they raced: the spanning trees read a buffer before the kernels had written it.
    from flashtda.torch import _compiled
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(32, 384, 8, device="cuda", generator=g)
    D0 = torch.cdist(x, x)
    rough = torch.rand(8, 96, 96, device="cuda", generator=g)                # degree 0 above the edges of `kruskal`: `elder`
    volume = torch.rand(2, 20, 20, 20, device="cuda", generator=g)           # degree 1: the paths and the sparse reduction
    want = (_compiled.mst(D0), [cubical_pairs(rough, 0, "V"), cubical_pairs(volume, 1, "V")])
    side = torch.cuda.Stream()
    for _ in range(5):
        with torch.cuda.stream(side):
            busy = torch.randn(4096, 4096, device="cuda", generator=g)
            for _ in range(4):
                busy = busy @ busy / 64.0                                  # the side stream is busy for a while
            late = busy[0, 0] * 0                                          # inputs made after that work
            got = (_compiled.mst(D0 + late), [cubical_pairs(rough + late, 0, "V"), cubical_pairs(volume + late, 1, "V")])
            same = all(torch.equal(a, b) for a, b in zip(got[0], want[0])) and all(
                torch.equal(a, b) for g_, w in zip(got[1], want[1]) for a, b in zip(g_, w))
        torch.cuda.synchronize()
        assert same


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_on_every_gpu(monkeypatch):
    # Tensors handed to CuPy outside the device context became copies on CuPy's current GPU, and the kernels' writes
    # to them were lost: no pairs in degree 1 of a volume, an edge count of 10^19 in `between` on the second GPU.
    from flashtda.torch import _compiled
    g = torch.Generator().manual_seed(1)
    volume, x = torch.rand(2, 12, 11, 10, generator=g), torch.randn(4, 200, 3, generator=g)
    monkeypatch.setattr(_tuning, "COMPILED", False)
    want = [pairs(volume, d, "V") for d in range(3)]
    monkeypatch.setattr(_tuning, "COMPILED", True)
    trees = []
    for dev in ("cuda:0", "cuda:1", "cuda:0"):
        got = [pairs(volume.to(dev), d, "V") for d in range(3)]
        assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for g_, w in zip(got, want) for a, b in zip(g_, w))
        trees.append([t.cpu() for t in _compiled.mst(torch.cdist(x, x).to(dev))])
    assert all(torch.equal(a, b) for t in trees[1:] for a, b in zip(t, trees[0]))


def test_a_launch_over_no_blocks_does_nothing():
    # the driver refuses a grid of size 0 (CUDA_ERROR_INVALID_VALUE); a reduction of no columns has one
    from flashtda.torch import _compiled, _f2
    empty = torch.zeros(0, dtype=torch.long, device="cuda")
    assert torch.equal(_compiled.reduce_sparse(empty, empty, empty, 2, 3).cpu(), _f2.reduce_rows(empty.cpu(), empty.cpu(), empty.cpu(), 2, 3))


def _graph(starts, going, shape, depth):
    """Edges for `_compiled.paths`: `starts` first edges, of which `going` go on and the others end at once (a critical
    edge each), so the walk takes over; each of the `going` ones then roots a tree of `depth` levels where an edge
    goes on to three new edges ("branch": the front triples each step) or to one critical and one new edge ("chain": the
    front stays, the ends grow by it each step); the last level ends at critical edges."""
    nxt, critical = [], []

    def edge(is_critical=False):
        nxt.append([-1, -1, -1]); critical.append(is_critical)
        return len(nxt) - 1
    first = [edge() for _ in range(starts)]
    level = []
    for i, e in enumerate(first):
        if i < starts - going:
            nxt[e][0] = edge(True)
        else:
            level.append(e)
    for d in range(depth):
        new = []
        for e in level:
            if d == depth - 1:
                nxt[e][0] = edge(True)
            elif shape == "branch":
                nxt[e] = [edge(), edge(), edge()]; new += nxt[e]
            else:
                nxt[e][0], nxt[e][1] = edge(True), edge(); new.append(nxt[e][1])
        level = new
    return (torch.tensor(first, device="cuda"), torch.tensor(nxt, dtype=torch.int32, device="cuda"),
            torch.tensor(critical, device="cuda"), len(nxt))


@pytest.mark.parametrize("shape, going, depth, stop", [("branch", 64, 7, "table"), ("chain", 2048, 40, "ends")])
def test_the_walk_on_the_gpu_as_the_host_loop(shape, going, depth, stop, monkeypatch):
    # The gradient paths of degree 1 finish in one cooperative launch (`_compiled.walk`) once a step's table fits in half
    # the host loop's; it stops short, nothing of that step done, when a step's table (growing fronts) or its ends would not
    # fit, and the host loop goes on (and hands over again). The same ends as the host loop alone, and the stop seen
    from flashtda.torch import _compiled
    front, nxt, critical, span = _graph(4096, going, shape, depth)
    launches, call = [], _driver.Function.__call__

    def record(self, grid, block, args, cooperative=False):
        out = call(self, grid, block, args, cooperative)
        if self.name == "walk":                                    # capacity, room for the ends, state after the launch
            launches.append((args[4].value, args[11].value, args[-1].clone()))
        return out
    monkeypatch.setattr(_driver.Function, "__call__", record)
    got = _compiled.paths(front, nxt, critical, span).sort().values
    stops = []
    for capacity, room, state in launches:
        reached, F, _, _, stopped = state[6:].tolist()
        if stopped:
            slots = 1 << max(10, (4 * F - 1).bit_length())
            stops.append("table" if slots > capacity else "ends" if reached + 3 * F > room else "?")
    assert stop in stops and "?" not in stops
    monkeypatch.setattr(_driver.Function, "resident", lambda self, block, device: 0)
    want = _compiled.paths(front, nxt, critical, span).sort().values
    assert torch.equal(got, want) and got.numel() > 0


@pytest.mark.parametrize("kind", ["smooth", "rough", "plateaus"])
def test_the_walk_on_volumes(kind, monkeypatch):
    # degree 1 of volumes with the walk and with the host loop alone: the same pairs
    g = torch.Generator().manual_seed(2)
    if kind == "smooth":
        x = torch.nn.functional.avg_pool3d(torch.rand(2, 1, 48, 48, 48, generator=g), 9, 1)[:, 0]
    elif kind == "rough":
        x = torch.rand(4, 24, 24, 24, generator=g)
    else:
        x = torch.randint(0, 6, (2, 30, 30, 30), generator=g).float()
    x = x.cuda()
    got = [pairs(x, 1, c) for c in ("T", "V")]
    monkeypatch.setattr(_driver.Function, "resident", lambda self, block, device: 0)
    want = [pairs(x, 1, c) for c in ("T", "V")]
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for g_, w in zip(got, want) for a, b in zip(g_, w))


def test_the_walk_from_an_empty_front():
    from flashtda.torch import _compiled
    none = torch.zeros(0, dtype=torch.long, device="cuda")
    out = _compiled.paths(none, torch.full((4, 3), -1, dtype=torch.int32, device="cuda"), torch.zeros(4, dtype=torch.bool, device="cuda"), 4)
    assert out.numel() == 0


def test_reduce_sparse_race_gives_the_same_owners():
    # matrices that fill in past the first arena, so that the anti-transpose is built and the two sides take turns:
    # the same owners as the matrix alone, whichever side ends first (the pairs are those of the ranks of the lower
    # left submatrices); also clouds of different sizes and a matrix that ends in its first arena
    from flashtda.torch import _compiled
    g = torch.Generator().manual_seed(21)
    for G, K, B, per in ((400, 400, 1, 5), (600, 300, 2, 4), (300, 500, 3, 6), (50, 60, 2, 3)):
        cloud = torch.sort(torch.randint(0, B, (G,), generator=g)).values.cuda()
        column = torch.arange(G).repeat_interleave(per)
        key = torch.unique(column * K + torch.randint(0, K, (G * per,), generator=g))          # distinct entries
        column, coordinate = (key // K).cuda(), (key % K).cuda()
        alone = _compiled.reduce_sparse(column, coordinate, cloud, B, K)
        raced = _compiled.reduce_sparse(column, coordinate, cloud, B, K, race=True)
        assert torch.equal(alone, raced), (G, K, B)


def test_thresholded_bf16_tree_near_tie():
    from flashtda.torch import bars
    # Four squares of 2^-12 disappear when added individually to 1 in float32.
    # Edge (0,2) is at the cutoff. The lexicographically earlier (0,1) is above.
    x = torch.zeros((1, 3, 64), dtype=torch.bfloat16, device="cuda")
    x[:, 1:, 0] = 1
    x[:, 1, 1:5] = 2.**-12
    x.requires_grad_()
    b, mask = bars.cloud_bars(x, 0, threshold=1.)
    torch.testing.assert_close(b[mask][:, 1].sort().values, torch.tensor([2.**-11, 1.], device=x.device))
    g, = torch.autograd.grad(b[..., 1].sum(), x)
    expected = torch.zeros_like(x)
    expected[0, 0, 0], expected[0, 2, 0] = -1, 1
    expected[0, 1, 1:5], expected[0, 2, 1:5] = 0.5, -0.5
    assert torch.equal(g, expected)


@pytest.mark.parametrize("n", [3, 17, 32, 63, 64])
def test_small_h1_pairs_and_gradients(n, monkeypatch):
    from flashtda.torch import bars, _compiled

    # Compare actual endpoint indices including ties and essential births.
    gen = torch.Generator().manual_seed(n)
    x = torch.randn(6, n, 9, generator=gen).cuda().bfloat16().requires_grad_()
    d = torch.cdist(x.float(), x.float(), compute_mode="donot_use_mm_for_euclid_dist").round()
    d[0, :, -1] = d[0, -1, :] = torch.nan
    d[1, :, -1] = d[1, -1, :] = torch.inf
    d = d.detach().requires_grad_()
    for source, cutoff in ((x, None), (d, 4.)):
        def result():
            y, m = (bars.cloud_bars if source is x else bars.rips_bars)(source, 1, threshold=cutoff, essential=8)
            g, = torch.autograd.grad((y[..., 1] - y[..., 0]).square().sum(), source)
            return y, m, g, *bars.rips_pairs(d, 1, threshold=cutoff)

        actual = result()
        with monkeypatch.context() as patch:
            patch.setattr(_compiled, "small_h1", lambda *args: None)
            expected = result()
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("left,right", [(9, 9), (6, 14), (10, 10), (9, 17), (13, 13), (13, 17), (15, 15)])
def test_small_h1_word_boundaries_and_fallback(left, right):
    from flashtda.torch import bars, _compiled
    # K(a,b) has (a-1)(b-1) independent cycles before its missing edges arrive.
    n, k = left + right, (left - 1) * (right - 1)
    d = torch.full((2, n, n), 2., device="cuda")
    d[:, :left, left:] = d[:, left:, :left] = 1
    d.diagonal(dim1=1, dim2=2).zero_()
    d.requires_grad_()
    assert (_compiled.small_h1(d, None) is None) == (k > 192)
    b, mask = bars.rips_bars(d, 1)
    assert mask.sum(axis=1).tolist() == [k, k]
    assert torch.equal(b[mask], d.new_tensor([1., 2.]).expand(2*k, 2))
    g, = torch.autograd.grad((b[..., 1] - b[..., 0]).sum(), d)
    assert g.abs().sum().item() == 4*k


def test_small_h1_mixed_words(monkeypatch):
    from flashtda.torch import bars, _compiled

    x = torch.randn(16, 64, 256, generator=torch.Generator().manual_seed(42)).cuda()
    x[0, :, 2:] = 0.
    d = torch.cdist(torch.nn.functional.normalize(x), torch.nn.functional.normalize(x))
    actual = bars.rips_pairs(d)
    counts = actual.mask.sum(1)
    assert counts.min() < 64 < counts.max() <= 128
    monkeypatch.setattr(_compiled, "small_h1", lambda *args: None)
    for a, b in zip(actual, bars.rips_pairs(d)):
        assert torch.equal(a, b)

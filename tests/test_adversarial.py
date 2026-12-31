"""Small independent oracles. Increase FLASH_SEEDS for longer differential runs."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _reference import diagram
from flashtda.torch import _compiled, _f2, bars, clique

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SEEDS = range(int(os.getenv("FLASH_SEED", 0)), int(os.getenv("FLASH_SEED", 0)) + int(os.getenv("FLASH_SEEDS", 2)))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
def test_prefix_and_certificate(seed, device):
    rng = np.random.default_rng(seed)
    n = 16
    d = rng.integers(1, 30, (3, n, n)).astype(float)
    d = np.triu(d, 1)
    d += d.transpose(0, 2, 1)
    d[0, 0, 1:] = d[0, 1:, 0] = 1  # hub
    d[1, 0, 1:] = d[1, 1:, 0] = np.inf
    D = torch.tensor(d, device=device)
    edges, vals, cutoff = clique.top_k_graph(D, 5)
    for dim, pair in [(1, clique.h1_pairs), (2, clique.h2_pairs)]:
        birth, death, mask, _ = pair(edges, vals, n)
        for i in range(len(d)):
            r = cutoff[i].item()
            want = diagram(np.where(d[i] < r, d[i], np.inf), dim)
            a, b = vals[i, birth[i]], vals[i, death[i]]
            keep = mask[i] & (a < b) & (b < r)
            got = sorted(zip(a[keep].tolist(), b[keep].tolist()))
            assert got == [p for p in want if p[1] < r], (i, dim, r)
        b, m = bars.rips_bars(D, dim, threshold=16., essential=np.inf)
        for i in range(len(d)):
            assert sorted(map(tuple, b[i, m[i] & (b[i, :, 1] > b[i, :, 0])].tolist())) == diagram(np.where(d[i] <= 16, d[i], np.inf), dim)


def sequential_owners(a, clouds, B):
    """Column reduction using only Python sets, with interleaved independent problems."""
    owners = np.full((B, a.shape[1]), len(a))
    reduced = []
    for i, (col, batch) in enumerate(zip(a, clouds)):
        v = set(np.flatnonzero(col))
        while v:
            k = max(v)
            owner = owners[batch, k]
            if owner == len(a):
                owners[batch, k] = i
                break
            v ^= reduced[owner]
        reduced.append(v)
    return owners.ravel()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
def test_word_boundaries_and_owners(seed, device):
    rng = np.random.default_rng(seed)
    for k in (1, 23, 24, 25, 31, 32, 33, 52, 53, 54, 105, 106, 107):
        a = rng.random((163, k)) < 0.23
        a[::7] = False
        a[1::7] = a[1]
        clouds = rng.integers(0, 3, len(a))
        want = sequential_owners(a, clouds, 4)
        x, y = [torch.tensor(t, device=device) for t in np.nonzero(a)]
        ids = torch.tensor(clouds, device=device)
        args = x, y, ids, 4, k
        bits = _f2.word_bits(ids.device)
        packed = torch.zeros((len(a), (k + bits - 1) // bits), dtype=torch.long, device=device)
        w, v = _f2.unit(y, bits)
        packed.index_put_((x, w), v, accumulate=True)
        for result in (_f2.reduce(packed, ids, 4, k, bits), _f2.reduce_rows(*args),
                       _f2.reduce_entries(*args, race=True)):
            np.testing.assert_array_equal(result.cpu().numpy(), want, err_msg=f"K={k}")
        if _compiled.available(ids.device):
            np.testing.assert_array_equal(_compiled.reduce_sparse(*args).cpu().numpy(), want)

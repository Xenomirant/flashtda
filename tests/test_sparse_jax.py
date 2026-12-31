'''Kernels on sparse graphs (JAX) against the PyTorch ones (which are checked against SciPy).'''
import numpy as np
import pytest

jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
import jax.numpy as jnp  # noqa: E402

from flashtda.jax.sparse import msf_edges  # noqa: E402
from flashtda.torch import sparse as torch_sparse  # noqa: E402


@pytest.mark.parametrize("B,n,E", [(1, 2, 1), (3, 10, 15), (4, 50, 120), (2, 200, 1500)])
@pytest.mark.parametrize("ties", [False, True])
def test_msf_equals_pytorch(B, n, E, ties):
    rng = np.random.default_rng(n + E + ties)
    edges = np.stack([rng.choice(n, size=(E, 2)) for _ in range(B)])
    values = (rng.integers(0, 5, (B, E)) if ties else rng.random((B, E))).astype(np.float32)
    values[edges[..., 0] == edges[..., 1]] = np.inf
    values[:, -max(1, E // 10):] = np.inf
    want = torch_sparse.msf_edges(torch.tensor(edges), torch.tensor(values), n)
    got = jax.vmap(lambda e, v: msf_edges(e, v, n))(jnp.asarray(edges), jnp.asarray(values))
    assert np.array_equal(want[0].numpy(), np.asarray(got[0])) and np.array_equal(want[1].numpy(), np.asarray(got[1]))


@pytest.mark.parametrize("kind", ["random", "path", "grid"])
@pytest.mark.parametrize("values", ["distinct", "ties"])
def test_h0_equals_pytorch(kind, values):
    from flashtda.jax.sparse import h0_pairs
    rng = np.random.default_rng(len(kind) + len(values))
    n = 256
    if kind == "random":
        edges = rng.integers(0, n, (3 * n, 2))
    elif kind == "path":
        edges = np.stack((np.arange(n - 1), np.arange(1, n)), 1)
    else:
        idx = np.arange(n).reshape(16, 16)
        edges = np.concatenate((np.stack((idx[:, :-1].ravel(), idx[:, 1:].ravel()), 1), np.stack((idx[:-1].ravel(), idx[1:].ravel()), 1)))
    edges = edges[edges[:, 0] != edges[:, 1]]
    f = (rng.random((2, n)) if values == "distinct" else rng.integers(0, 4, (2, n))).astype(np.float32)
    g = np.maximum(f[:, edges[:, 0]], f[:, edges[:, 1]])
    g[1, rng.random(len(edges)) < 0.2] = np.inf
    want = torch_sparse.h0_pairs(torch.tensor(np.stack([edges] * 2)), torch.tensor(g), torch.tensor(f))
    got = jax.vmap(h0_pairs)(jnp.asarray(np.stack([edges] * 2)), jnp.asarray(g), jnp.asarray(f))
    for a, b in zip(want, got):
        assert np.array_equal(a.numpy(), np.asarray(b))

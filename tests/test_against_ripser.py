'''Both PyTorch kernels against Ripser at sizes where their loops take several blocks and segments.'''
import numpy as np
import pytest

torch = pytest.importorskip("torch")
ripser = pytest.importorskip("ripser").ripser

from flashtda.torch import bars  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def cloud(kind, B, n, gen):
    if kind == "grid":                                             # equal distances and repeated points
        return torch.randint(0, 6, (B, n, 3), generator=gen).double()
    x = torch.randn(B, n, 16 if kind == "gauss16" else 3, dtype=torch.float64, generator=gen)
    return x / x.norm(dim=2, keepdim=True) + 0.05 * torch.randn(x.shape, dtype=torch.float64, generator=gen) if kind == "sphere" else x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["gauss16", "sphere", "grid"])
@pytest.mark.parametrize("dim,B,n", [(1, 2, 200), (1, 1, 400), (2, 2, 80), (2, 1, 128)])
@pytest.mark.parametrize("cut", [False, True])
def test_bars_equal_ripser(dim, B, n, kind, cut, device):
    gen = torch.Generator().manual_seed(dim * 1000 + n + cut)
    D = torch.cdist(*(cloud(kind, B, n, gen),) * 2)
    threshold = float(D.quantile(0.4)) if cut else None
    values, mask = bars.rips_bars(D.to(device), dim, threshold=threshold, essential=float("inf"))
    values, mask = values.cpu().numpy(), mask.cpu().numpy()
    for i in range(B):
        ours = values[i][mask[i]]
        ours = ours[ours[:, 1] > ours[:, 0]]
        ref = ripser(D[i].numpy(), maxdim=dim, distance_matrix=True, **({"thresh": threshold} if cut else {}))["dgms"][dim]
        ref = ref[ref[:, 1] > ref[:, 0]]
        ours, ref = ours[np.lexsort((ours[:, 1], ours[:, 0]))], ref[np.lexsort((ref[:, 1], ref[:, 0]))]
        assert ours.shape == ref.shape and np.allclose(ours, ref, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim,T", [(0, 128), (1, 96), (2, 40)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_attention_dissimilarities(dim, T, causal, bf16, device):
    '''1 - max(W, W^T) of a softmax attention map: not a metric, and with bf16 weights mostly ties.'''
    gen = torch.Generator().manual_seed(dim * 10 + causal * 2 + bf16)
    q, k = torch.randn(T, 16, generator=gen), torch.randn(T, 16, generator=gen)
    s = q @ k.T
    if causal:
        s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    W = torch.softmax(s, dim=1)
    W = (W.bfloat16() if bf16 else W).float()
    D = 1 - torch.maximum(W, W.T)
    D.fill_diagonal_(0)
    values, mask = bars.rips_bars(D[None].to(device), dim, essential=float("inf"))
    ours = values[0][mask[0]].cpu().numpy().astype(np.float64)
    ours = ours[(ours[:, 1] > ours[:, 0]) & np.isfinite(ours[:, 1])]
    ref = ripser(D.numpy(), maxdim=dim, distance_matrix=True)["dgms"][dim]
    ref = ref[(ref[:, 1] > ref[:, 0]) & np.isfinite(ref[:, 1])]
    ours, ref = ours[np.lexsort((ours[:, 1], ours[:, 0]))], ref[np.lexsort((ref[:, 1], ref[:, 0]))]
    assert ours.shape == ref.shape and np.allclose(ours, ref, atol=1e-6)


def test_diagrams_in_the_format_of_ripser():
    torch = pytest.importorskip("torch")
    from ripser import ripser
    from flashtda.torch import bars as torch_bars, summaries
    x = np.random.default_rng(2).normal(size=(2, 40, 3))
    D = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)
    for dim in (0, 1):
        b, m = torch_bars.rips_bars(torch.tensor(D), dim, essential=float("inf"))
        got = summaries.diagrams(b, m)
        for i in range(2):
            want = ripser(D[i], distance_matrix=True, maxdim=1)["dgms"][dim]
            want = want[(want[:, 1] > want[:, 0]) & np.isfinite(want[:, 1])]   # H0 leaves out the class of the whole cloud
            g = got[i][got[i][:, 1] > got[i][:, 0]]
            assert np.allclose(np.sort(g, axis=0), np.sort(want, axis=0))
    jax = pytest.importorskip("jax")
    from flashtda.jax import summaries as jax_summaries
    assert all(np.array_equal(a, c) for a, c in zip(jax_summaries.diagrams(b.numpy(), m.numpy()), got))

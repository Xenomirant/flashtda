import pytest

torch = pytest.importorskip("torch")

from flashtda.torch.balance import balanced_loss  # noqa: E402


def _losses(out):
    a = torch.linspace(-1, 1, out.numel(), dtype=out.dtype).view_as(out)
    return (a * out).sum(), (out ** 2).sum() / 10, a           # gradients a and out / 5


def test_first_weight_and_gradient():
    out = torch.rand(3, 4, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0)).requires_grad_()
    base, term, a = _losses(out)
    loss, weight, norms = balanced_loss(base, term, out, ratio=3.0)
    want = 3.0 * a.norm() / (out.detach() / 5).norm()
    assert torch.allclose(weight.double(), want, rtol=1e-6) and torch.allclose(norms.double(), torch.stack((a.norm(), (out.detach() / 5).norm())), rtol=1e-6)
    loss.backward()                                                # the weight is a constant
    assert torch.allclose(out.grad, a + weight.double() * out.detach() / 5, rtol=1e-6)


def test_moving_average():
    out = torch.rand(10, dtype=torch.float64, generator=torch.Generator().manual_seed(1)).requires_grad_()
    base, term, a = _losses(out)
    _, _, norms = balanced_loss(base, term, out, norms=torch.tensor([2.0, 0.5]), decay=0.9)
    now = torch.stack((a.norm(), (out.detach() / 5).norm())).float()
    assert torch.allclose(norms, 0.9 * torch.tensor([2.0, 0.5]) + 0.1 * now, rtol=1e-6)


def test_term_without_gradient():
    # no unmatched features yet, or a term not computed from output: weight 0 (not an infinite one), the loss is base
    out = torch.rand(6, generator=torch.Generator().manual_seed(2)).requires_grad_()
    base = (out * 2).sum()
    for term in ((out * 0).sum(), torch.tensor(5.0)):
        loss, weight, norms = balanced_loss(base, term, out)
        assert float(weight) == 0.0 and float(norms[1]) == 0.0 and torch.equal(loss, base + 0.0 * term)


def test_float16_refused():
    out = torch.rand(4).half().requires_grad_()
    with pytest.raises(ValueError, match="float16"):
        balanced_loss(out.sum(), out.sum(), out)


def test_with_betti_matching():
    # Dice and the Betti matching loss of whole images: a finite positive weight, and a backward pass to the network's
    # output (the experiments of notes/plan.md, RQ4)
    from flashtda.torch.betti_matching import betti_matching_loss
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(2, 24, 24, generator=g).requires_grad_()
    label = (torch.rand(2, 24, 24, generator=g) > 0.6).float()
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * label).sum() + 1) / (p.sum() + label.sum() + 1)
    loss, weight, norms = balanced_loss(dice, betti_matching_loss(p, label).mean(), logits)
    loss.backward()
    assert 0 < float(weight) < float("inf") and torch.isfinite(logits.grad).all() and norms.shape == (2,)

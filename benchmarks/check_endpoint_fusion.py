"""Test the experimental PyTorch kernels with scaled and delayed gradients."""
import argparse
from pathlib import Path

import torch

from bench_endpoint_fusion import Replay, Staged, capture, load
from flashtda.torch.geometry import h1_loss, h2_loss


def check(fn, sizes, dll):
    n = sum(sizes)
    groups = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    same = (groups[:, None] == groups[None, :]).float()
    wide = torch.eye(n) - same / same.sum(-1)
    x = torch.stack([wide, wide, torch.randn_like(wide)]).cuda().bfloat16().requires_grad_()
    y = torch.stack([wide[:, torch.randperm(n)], wide, torch.randn_like(wide)]).cuda().bfloat16()
    public = lambda u, v: fn(u, v, kernel="cuda")
    replay = capture(public, x.detach(), y, keep_fp32=True)
    variants = (public, lambda u, v: Staged.apply(u, v, dll),
                lambda u, v: Replay.apply(u, v, replay))

    def observe(method):
        a = y.detach().requires_grad_()
        b = y.flip(1).requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            first = method(x, a)
            second = method(x, b)
            mixed = first * .037 - second * 1.23
        frozen, ga, gb = torch.autograd.grad(mixed, (x, a, b), allow_unused=True)
        assert frozen is None
        assert ga.abs().sum() > 0 and gb.abs().sum() > 0
        return first.detach(), second.detach(), ga, gb

    expected = observe(public)
    for method in variants[1:]:
        outputs = observe(method)
        for i, (actual, ref) in enumerate(zip(outputs, expected)):
            if method is variants[-1]:
                assert torch.equal(actual, ref)
            elif i < 2:
                torch.testing.assert_close(actual, ref, rtol=2e-6, atol=1e-8)
            else:
                assert (actual.float()-ref.float()).norm() < .004*ref.float().norm()
        zero = torch.zeros_like(y, requires_grad=True)
        value = method(zero.detach(), zero)
        assert value.item() == 0 and not torch.autograd.grad(value, zero)[0].any()
    print(fn.__name__, "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    torch.manual_seed(189)
    library = load(parser.parse_args().library)
    check(h1_loss, [32, 32], library)
    check(h2_loss, [8, 8, 16], library)

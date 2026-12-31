"""Prepared endpoint losses must preserve the ordinary eager training contract."""
import copy

import pytest

torch = pytest.importorskip("torch")
from flashtda.torch.geometry import H1Loss, H2Loss, h1_loss, h2_loss  # noqa: E402


@pytest.fixture(params=[(H1Loss, h1_loss, 64), (H2Loss, h2_loss, 32)], ids=["H1", "H2"])
def case(request):
    return request.param


def test_module_fallback_and_validation(case):
    cls, fn, _ = case
    x = torch.randn(2, 5, 4)
    y = torch.randn(2, 5, 3, requires_grad=True)
    for enabled in (False, True):
        loss = cls(cuda_graph=enabled, projection=.2)
        value = loss(x, y)
        expected = fn(x, y, projection=.2)
        assert torch.equal(value, expected)
        assert torch.equal(torch.autograd.grad(value, y)[0], torch.autograd.grad(expected, y)[0])
        assert not loss.has_graph
        with pytest.raises(ValueError):
            loss.capture(x, y)
        with pytest.raises(ValueError, match="aligned"):
            loss(x, y[:1])
    with pytest.raises(ValueError, match="execution"):
        cls(execution="unknown")
    with pytest.raises(ValueError, match="projection"):
        cls(projection=-1.)


@pytest.fixture
def cuda_case(case):
    cls, fn, n = case
    loss = cls(cuda_graph=True)
    if not torch.cuda.is_available() or not loss._available(torch.device("cuda")):
        pytest.skip("requires installed PyTorch CUDA accelerator")
    return loss, fn, n


def features(n, width, dtype=torch.bfloat16):
    return torch.randn(3, n, width, device="cuda", dtype=dtype, requires_grad=True)


def observe(fn, x, y, z):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        first = fn(x, y)
        second = fn(x.flip(1), z)
        combined = first * .037 - 1.23 * second
    dx, dy, dz = torch.autograd.grad(combined, (x, y, z), allow_unused=True)
    assert dx is None and dy.dtype == y.dtype and dz.dtype == z.dtype
    assert dy.abs().sum() > 0 and dz.abs().sum() > 0
    return first, second, dy, dz


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_delayed_scaled_backward(cuda_case, dtype):
    loss, fn, n = cuda_case
    x, y, z = features(n, 11), features(n, 19, dtype), features(n, 19, dtype)
    loss.projection = .2 if dtype != torch.bfloat16 else 0.
    expected = observe(lambda a, b: fn(a, b, projection=loss.projection), x, y, z)
    actual = observe(loss, x, y, z)
    assert loss.has_graph
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)
    assert not copy.deepcopy(loss).has_graph and not loss.state_dict()
    assert loss.has_graph
    loss.clear_graph()
    assert not loss.has_graph


def test_signature_and_stream_fallback(cuda_case, monkeypatch):
    loss, fn, n = cuda_case
    x, y = features(n, 8), features(n, 7)
    with torch.no_grad():
        loss(x, y)
        assert not loss.has_graph
        assert loss.capture(x, y) is loss
    old = loss._plan
    calls = []

    def eager(a, b, **kwargs):
        calls.append(True)
        return fn(a, b, **kwargs)

    monkeypatch.setattr(loss, "_fn", eager)

    def compare(a, b):
        actual = loss(a, b)
        expected = fn(a, b, projection=loss.projection)
        assert torch.equal(actual, expected)
        assert torch.equal(torch.autograd.grad(actual, b)[0], torch.autograd.grad(expected, b)[0])
        assert loss._plan is old

    compare(x, y)
    assert not calls
    compare(x[:1], y[:1])
    compare(x, y.float())
    compare(x, features(n, 14)[:, :, ::2])
    loss.projection = .1
    compare(x, y)
    loss.projection = 0.
    other = torch.cuda.Stream()
    other.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(other):
        compare(x, y)
    torch.cuda.current_stream().wait_stream(other)
    compare(x, y)
    assert len(calls) == 5
    loss.clear_graph()
    loss(x[:1], y[:1])
    assert loss.has_graph and loss._plan is not old


def test_wide_retry_and_reuse(cuda_case):
    loss, fn, n = cuda_case
    sizes = (32, 32) if n == 64 else (8, 8, 16)
    groups = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    same = (groups[:, None] == groups[None, :]).float()
    wide = (torch.eye(n) - same/same.sum(-1))[None].cuda().bfloat16()
    x, y = features(n, n)[:1], features(n, n)[:1]
    zero = torch.zeros_like(x)
    for a, b in [(x, y), (wide, wide[:, torch.randperm(n)]), (zero, zero), (x, y)]:
        b = b.detach().requires_grad_()
        got, ref = loss(a, b), fn(a, b)
        assert torch.equal(got, ref)
        assert torch.equal(torch.autograd.grad(got, b)[0], torch.autograd.grad(ref, b)[0])
        assert loss.has_graph


def test_optimizer_steps(cuda_case):
    loss, fn, n = cuda_case
    initial = torch.nn.Linear(24, 12, device="cuda")
    batches = [features(n, 24).detach() for _ in range(3)]

    def train(criterion):
        model = copy.deepcopy(initial)
        optimizer = torch.optim.SGD(model.parameters(), lr=.05)
        for x in batches:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = model(x)
                value = y.float().square().mean() + .17 * criterion(x, y)
            value.backward()
            optimizer.step()
        return model

    eager, graphed = train(fn), train(loss)
    assert loss.has_graph
    for a, b in zip(eager.parameters(), graphed.parameters()):
        assert torch.equal(a, b)


def test_cuda_graph_option(case):
    cls, _, _ = case
    assert cls().cuda_graph is False
    assert cls(cuda_graph=True).cuda_graph is True
    with pytest.raises(ValueError, match="cuda_graph"):
        cls(cuda_graph="False")
    with pytest.raises(ValueError, match="conflicts"):
        cls(cuda_graph=True, execution="eager")


def test_previous_preview_names(cuda_case):
    loss, fn, n = cuda_case
    legacy = type(loss)(execution="prepared")
    x, y = features(n, 8), features(n, 7)
    assert legacy.prepare(x, y) is legacy
    assert legacy.is_prepared and legacy.has_graph
    assert torch.equal(legacy(x, y), fn(x, y))
    legacy.clear()
    assert not legacy.is_prepared and not legacy.has_graph

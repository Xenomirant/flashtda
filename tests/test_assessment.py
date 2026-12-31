"""Make failures of the assessment tooling observable even on CPU-only CI."""
import ast
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmarks"


def test_no_shadowed_tests():
    for path in HERE.glob("test_*.py"):
        for parent in ast.walk(ast.parse(path.read_text())):
            if isinstance(parent, (ast.Module, ast.ClassDef)):
                names = set()
                for node in parent.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                        assert node.name not in names, (path, node.name)
                        names.add(node.name)


def test_strict_matrix(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from matrix import inputs, METHODS
    from compare import main
    path = tmp_path / "matrix.json"
    run = {f"{key}/H{dim}/{method}": dict(ms=1., bars=1, total=1., overflow=False)
           for key, _, _, _, dims in inputs() for dim in dims for method in METHODS}
    key = next(iter(run))
    for change in ({}, {"overflow": True}, {"from": "different"}, {"total": float("nan")},
                   {"status": "crashed"}, {"bars": 2}, {"total": .5}):
        path.write_text(json.dumps({**run, key: {**run[key], **change}}))
        assert main(["compare", "--strict", str(path), str(path)]) == int(bool(change))
    del run[key]
    path.write_text(json.dumps(run))
    assert main(["compare", "--strict", str(path)]) == 1


def test_matrix_rejects_nonfinite_lengths(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    from matrix import _summary
    with pytest.raises(ValueError):
        _summary([1., float("nan")])


def test_compile_timeout_restarts_worker(tmp_path, monkeypatch):
    from unittest.mock import Mock
    monkeypatch.syspath_prepend(str(BENCH))
    import compile_budget as budget
    first, second = budget.CASES[:2]
    path = tmp_path / "times"
    monkeypatch.setenv("COMPILE_NAME", str(path))
    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    monkeypatch.setattr(budget, "CASES", [first, second])
    monkeypatch.setattr(budget, "LIMIT", 60.)
    ctx = Mock()
    monkeypatch.setattr(budget.multiprocessing, "get_context", lambda _: ctx)
    # The first process still appears alive immediately after kill().
    ctx.Process.return_value.is_alive.return_value = True
    clock = iter([0., budget.LIMIT + 1, 1000., 1001., 1002.])
    monkeypatch.setattr(budget, "time", Mock(monotonic=lambda: next(clock)))
    ctx.Queue.return_value.get.return_value = (budget.key(second), {"compile s": 1})
    assert budget.main() == 1
    assert ctx.Process.call_count == 2
    cells = json.loads(path.with_suffix(".json").read_text())
    assert "not finished" in cells[budget.key(first)]["status"]
    assert cells[budget.key(second)] == {"compile s": 1}


def test_training_reference(monkeypatch):
    pytest.importorskip("gudhi")
    pytest.importorskip("ml_dtypes")
    pytest.importorskip("scipy")
    import numpy as np
    monkeypatch.syspath_prepend(str(BENCH))
    from check_bf16_training import reference
    x = np.array([[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]])
    for dim, length, count in [(0, 3., 3), (1, np.sqrt(2) - 1, 1), (2, 0., 0)]:
        values, grad, pairs, tied = reference(x, dim)
        assert pairs == count and tied == 1
        np.testing.assert_allclose(values, [length])
        np.testing.assert_allclose(grad.sum(axis=1), 0., atol=.005)
        assert bool(np.any(grad)) == bool(count)


def test_bounded_retry_replaces_both_outputs(monkeypatch):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    monkeypatch.syspath_prepend(str(BENCH))
    import bench_bf16_retry as bench

    def evaluate(x, capacity):
        bad = x > capacity
        return jnp.where(bad, -1, x), jnp.where(bad, -1, 2 * x), bad

    monkeypatch.setattr(bench, "evaluate", evaluate)
    run = jax.jit(lambda x: bench.retry(x, 2, 5, slots=2))
    for data in ([0, 2, 1, 1], [0, 2, 5, 1], [5, 1, 2, 4]):
        x = jnp.asarray(data)
        y, g, remaining, count = run(x)
        assert not remaining.any() and count == (x > 2).sum()
        assert jnp.array_equal(y, x) and jnp.array_equal(g, 2 * x)
    # One failed retry and a third overflow beyond the available slots.
    y, g, remaining, count = run(jnp.array([4, 6, 5, 1]))
    assert count == 3
    assert remaining.tolist() == [False, True, True, False]


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_feature_penalty_counts_repeated_edges_and_padding(backend, monkeypatch):
    """The two sets of pairs refer to the same clouds. Cache weights preserve multiplicity."""
    import numpy as np
    monkeypatch.syspath_prepend(str(BENCH))
    import bench_bf16_classifier as bench
    monkeypatch.setattr(bench, "N", 4)
    if backend == "torch":
        xp = pytest.importorskip("torch")

        def evaluate(fn, z):
            z.requires_grad_(True)
            loss = fn(z)
            return loss.detach().numpy(), xp.autograd.grad(loss, z)[0].numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp

        def evaluate(fn, z):
            return jax.jit(jax.value_and_grad(fn))(z)

    rng = np.random.default_rng(9)
    x, z = (xp.asarray(rng.normal(size=(8, 3)).astype("f")) for _ in range(2))
    def pairing(d):
        birth = xp.asarray([[[0, 1]], [[2, 3]], [[0, 1]], [[0, 0]]])
        death = xp.asarray([[[1, 2]], [[0, 2]], [[1, 3]], [[0, 0]]])
        valid = xp.asarray([[True], [True], [True], [False]])
        return birth, death, valid, 0

    weights = np.zeros((2, 4, 4), dtype="f")
    weights[0, 0, 1] = 2
    weights[0, 1, 2] = weights[0, 1, 3] = weights[1, 2, 3] = weights[1, 0, 2] = 1
    def loss(v, w):
        return bench.geometry(x, v, "h1", pairing, xp, w)[0]
    y, grad = evaluate(lambda v: loss(v, None), z)
    expected, reference = evaluate(lambda v: loss(v, xp.asarray(weights)), z)
    assert float(y) > 0
    np.testing.assert_allclose(y, expected, rtol=1e-6)
    np.testing.assert_allclose(grad, reference, atol=1e-6)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_surrogate_value_and_tie_gradient(backend, monkeypatch):
    """Two tied edges have a symmetric backward rule, with the original forward value."""
    import numpy as np
    monkeypatch.syspath_prepend(str(BENCH))
    from gradient_surrogates import reduce_pairs
    if backend == "torch":
        xp = pytest.importorskip("torch")

        def evaluate(fn, d):
            value = fn(d.requires_grad_(True))
            return value.item(), xp.autograd.grad(value, d)[0].numpy()
    else:
        jax = pytest.importorskip("jax")
        import jax.numpy as xp

        def evaluate(fn, d):
            return jax.jit(jax.value_and_grad(fn))(d)

    d = xp.asarray([[[0., 1., 1.], [1., 0., 2.], [1., 2., 0.]]])
    noise = xp.asarray([[[0., 1., -1.], [1., 0., 0.], [-1., 0., 0.]]])
    def pairing(q):
        # The shorter incident edge is selected. Only costs on that edge
        # and the single fixed death should contribute to this example.
        idx = xp.argmin(q[:, 0, 1:], axis=-1) + 1
        rows = xp.stack((idx*0, idx), axis=-1)[:, None, :]
        return rows, xp.ones_like(rows)*xp.asarray([1, 2]), (idx > 0)[:, None], False

    for method, slopes in [("h1", [-1., 0.]), ("damp", [0., 0.]), ("spread", [-.5, -.5]), ("jitter", [-.5, -.5])]:
        def loss(x):
            return reduce_pairs(xp, x, x, pairing, method, .1, noise, lifetimes=True)[0].sum()
        value, grad = evaluate(loss, d)
        assert float(value) == 1.
        expected = np.zeros((1, 3, 3))
        expected[0, 0, 1:] = slopes
        expected[0, 1, 2] = 1.
        np.testing.assert_allclose(grad, expected)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_cycle_control(backend, monkeypatch):
    """A unit square has four sides of mass one and two diagonals of mass two."""
    import numpy as np
    monkeypatch.syspath_prepend(str(BENCH))
    from soft_cycles import cycle_weights
    xp = pytest.importorskip("torch" if backend == "torch" else "jax.numpy")
    ring = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype="f")
    path = ring.copy()
    path[0, 3] = path[3, 0] = 0
    actual = cycle_weights(xp.asarray(np.stack((ring, path))), xp)
    np.testing.assert_allclose(actual[0], ring + 2*np.roll(np.eye(4), 2, axis=1))
    np.testing.assert_allclose(actual[1], 0)


def test_drift_schedule_budget(monkeypatch):
    """The causal schedule cannot overspend or use future steps."""
    monkeypatch.syspath_prepend(str(BENCH))
    from matrix_updates import refresh_count
    for windows in (1, 2, 7, 40):
        for change in (False, True):
            spent, history = [], []
            for i in range(windows):
                count = refresh_count(history, spent, i+1 == windows)
                assert 0 <= count <= 2
                spent.append(count)
                assert abs(sum(spent)-len(spent)) <= 1
                history.extend([[0., 1.+int(change)*(i % 2)]]*8)
            assert sum(spent) == windows
            if windows > 3:
                assert spent[2] == (2 if change else 0)

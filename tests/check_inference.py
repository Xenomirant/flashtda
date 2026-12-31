"""Run with python -I against installed wheels. CUDA checks require the accelerator."""
import argparse
import sys
from pathlib import Path

import numpy as np
import flashtda

assert Path(flashtda.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())


def check_portable(backend, device):
    """Compare distorted cycles and cavities against CPU scores in FP32."""
    square = np.array([[0, 0], [0, 4], [4, 5], [4, 0]], dtype="f")
    octahedron = np.repeat(np.eye(3, dtype="f"), 2, axis=0)
    octahedron[1::2] *= -1
    for dim, points in enumerate((square, octahedron), 1):
        x = points[None]
        y = x.copy()
        y[..., 0] *= 1.125
        if backend == "torch":
            import torch
            from flashtda.torch.geometry import h1_loss, h2_loss
            fn = h1_loss if dim == 1 else h2_loss
            with torch.inference_mode():
                a, b = torch.tensor(x, device=device), torch.tensor(y, device=device)
                score = fn(a, b)
                assert score.device.type == device and fn(a, a).item() == 0.
                torch.testing.assert_close(score.cpu(), fn(a.cpu(), b.cpu()))
        else:
            import jax
            from flashtda.jax.geometry import h1_loss, h2_loss
            cpu = jax.devices("cpu")[0]
            a, b = jax.device_put(x, cpu), jax.device_put(y, cpu)
            fn = jax.jit(h1_loss if dim == 1 else h2_loss)
            score = fn(a, b)
            assert float(fn(a, a)) == 0.
        assert np.isfinite(float(score)) and float(score) > 0
        print(backend, device, f"H{dim}", float(score))


def check_torch(arrays):
    import torch
    from flashtda._histogram import packaged
    from flashtda.torch.geometry import h1_loss, h2_loss, H1Loss, H2Loss
    print("PyTorch", torch.__version__, torch.cuda.get_device_name())
    for dim, (fn, module, inputs) in enumerate(zip((h1_loss, h2_loss), (H1Loss, H2Loss), arrays), 1):
        assert packaged(torch.device("cuda"), dim)
        x, y = [torch.tensor(t, dtype=torch.bfloat16, device="cuda") for t in inputs]
        y.requires_grad_()
        train = fn(x, y, kernel="cuda")
        grad, = torch.autograd.grad(train, y)
        assert torch.isfinite(grad).all() and grad.norm() > 0
        loss = module(cuda_graph=True).capture(x, y)
        with torch.inference_mode():
            for t in (y, x, y):
                score = fn(x, t, kernel="cuda")
                assert not score.requires_grad and torch.isfinite(score)
                assert torch.equal(loss(x, t), score)
                assert torch.equal(score, train if t is y else torch.zeros_like(score))
        print("H", dim, float(train.detach()), "BF16 gradient norm", float(grad.norm()))


def check_jax(arrays, addon):
    import jax
    import jax.numpy as jnp
    import jaxlib
    from flashtda.build_histogram import library_path
    from flashtda.jax.geometry import h1_loss, h2_loss
    print("JAX", jax.__version__, "jaxlib", jaxlib.__version__, jax.devices())
    assert jax.default_backend() == "gpu"
    for dim, (fn, inputs) in enumerate(zip((h1_loss, h2_loss), arrays), 1):
        path = library_path(True, dim)
        if addon:
            assert path.parent.name == "flashtda_jax_cuda", path
        print("H", dim, path)
        x, y = [jnp.asarray(t, dtype=jnp.bfloat16) for t in inputs]

        def loss(a, b):
            return fn(a, b, kernel="cuda")

        predict = jax.jit(loss)
        score = predict(x, y)
        train, grad = jax.jit(jax.value_and_grad(loss, 1))(x, y)
        assert jnp.isfinite(grad).all() and jnp.linalg.norm(grad) > 0
        assert jnp.isfinite(score) and predict(x, x) == 0 and score == predict(x, y)
        np.testing.assert_allclose(score, train, rtol=2.e-6, atol=1.e-8)
        print("H", dim, float(score), "BF16 gradient norm", float(jnp.linalg.norm(grad)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("torch", "jax"))
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--require-addon", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(307)
    arrays = [rng.integers(-8, 9, size=(2, 8, n, 12)).astype("f") for n in (64, 32)]
    if args.require_addon and (args.backend, args.device) != ("jax", "cuda"):
        parser.error("--require-addon needs the JAX CUDA path")
    if args.backend == "jax" and args.device == "mps":
        parser.error("the MPS probe is for PyTorch")
    if args.device != "cuda":
        check_portable(args.backend, args.device)
    elif args.backend == "torch":
        check_torch(arrays)
    else:
        check_jax(arrays, args.require_addon)

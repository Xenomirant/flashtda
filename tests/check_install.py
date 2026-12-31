"""Run with python -I from a clean environment installed from a distribution."""
import importlib.util
import json
import sys
from importlib import metadata, resources
from pathlib import Path

import flashtda

root = resources.files(flashtda)
assert Path(flashtda.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert flashtda.__version__ == metadata.version("flashtda")
assert root.joinpath("lower_stars.npz").is_file() and root.joinpath("py.typed").is_file()
assert all(root.joinpath("cuda", name).is_file() for name in ("h1_counts.cu", "h1_counts_ffi.cc", "h2_counts.cu", "h2_counts_ffi.cc"))
for source in ("_npu.py", "_npu_kernels.py"):
    assert root.joinpath("torch", source).is_file()
backends = set(sys.argv[1].split(","))
assert backends == {b for b in ("torch", "jax") if importlib.util.find_spec(b)}
print(flashtda.__file__, {b: metadata.version(b) for b in backends})
square = [[[0., 0.], [0., 1.], [1., 1.], [1., 0.]]]
target = 2**.5 - 1
if "torch" in backends:
    import torch
    from flashtda.torch import _compiled, _driver, bars, cubical
    from flashtda.torch.geometry import H1Loss, H2Loss, h1_loss, h2_loss, lune_loss
    folder = root.joinpath("torch", "kernels")
    built = json.loads(folder.joinpath("manifest.json").read_text())
    assert {p.name for p in folder.iterdir() if p.name.endswith(".fatbin")} == {k + ".fatbin" for k in _compiled.MODULES}
    for name, (source, options) in _compiled.MODULES.items():
        assert built[name] == _driver.digest(source, options)
    x = torch.tensor(square, requires_grad=True)
    assert lune_loss(x, x).item() == h1_loss(x, x).item() == h2_loss(x, x).item() == 0.
    for module in (H1Loss, H2Loss):
        penalty = module(cuda_graph=True)
        assert penalty(x, x).item() == 0. and not penalty.has_graph
    b, mask = bars.cloud_bars(x)
    length = (b[..., 1] - b[..., 0])[mask].sum()
    assert abs(length.item() - target) < 1e-6
    length.backward()
    assert torch.isfinite(x.grad).all()
    cubical.cubical_bars(torch.rand(1, 4, 4, 4), 1)
if "jax" in backends:
    import jax
    import jax.numpy as jnp
    from flashtda.jax import bars
    from flashtda.jax.geometry import h1_loss, h2_loss, lune_loss
    def total(z):
        b, mask = bars.cloud_bars(z, kernel="jax")
        return jnp.sum(jnp.where(mask, b[..., 1] - b[..., 0], 0.))
    y = jnp.asarray(square)
    assert float(lune_loss(y, y)) == float(h1_loss(y, y)) == float(h2_loss(y, y)) == 0.
    loss, grad = jax.value_and_grad(total)(y)
    assert abs(float(loss) - target) < 1e-6 and jnp.isfinite(grad).all()
    # Exercise the wide-cloud ordering path on the oldest supported JAX.
    wide = jnp.pad(y[:, :3], ((0, 0), (0, 0), (0, 128)))
    b, mask = bars.cloud_bars(wide, dim=0, kernel="jax")
    assert int(mask.sum()) == 2 and bool(jnp.allclose(b[..., 1][mask], 1.))
    if "torch" in backends:
        b, mask = bars.cloud_bars(y, kernel="torch")
        assert abs(float(jnp.sum((b[..., 1] - b[..., 0])[mask])) - target) < 1e-6

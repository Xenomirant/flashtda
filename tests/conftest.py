'''
The JAX tests check the JAX kernels: there `kernel="auto"` (the default of the bridged JAX entry points, which takes the
PyTorch kernels whenever they can run) is read as "jax", so a comparison with PyTorch does not compare PyTorch with
itself. Tests marked `auto_route` see the real choice (`flashtda.jax._bridge.route`).
'''
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "auto_route: the real choice of kernel=\"auto\" in the JAX entry points")


@pytest.fixture(autouse=True)
def _jax_kernels_by_default(request, monkeypatch):
    if request.node.get_closest_marker("auto_route"):
        yield
        return
    try:
        from flashtda.jax import _bridge
    except ImportError:                                            # JAX not installed: nothing to route
        yield
        return
    real = _bridge.route
    for module in ("bars", "cubical", "clique", "sparse"):
        mod = __import__(f"flashtda.jax.{module}", fromlist=["route"])
        monkeypatch.setattr(mod, "route", lambda kernel, *a: real("jax" if kernel == "auto" else kernel, *a))
    yield

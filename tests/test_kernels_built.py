'''The fatbins of the compiled kernels (scripts/build_kernels.py), where they are built: from the current sources.'''
import json
import os

import pytest

pytest.importorskip("torch")
from flashtda.torch import _compiled, _driver  # noqa: E402


def test_fatbins_are_built_from_the_current_sources():
    manifest = os.path.join(_driver.KERNELS, "manifest.json")
    if not os.path.exists(manifest):
        pytest.skip("the kernels are not built here (CI builds them for a release)")
    with open(manifest) as f:
        built = json.load(f)
    stale = [name for name, (source, options) in _compiled.MODULES.items() if built.get(name) != _driver.digest(source, options)]
    assert not stale, f"rebuild with scripts/build_kernels.py: {stale}"
    assert all(os.path.exists(os.path.join(_driver.KERNELS, name + ".fatbin")) for name in _compiled.MODULES)


def test_bare_numbers_are_refused():
    # a kernel argument needs its C type (i32, i64, u64): a bare Python int has none, and a wrong width is memory corruption
    with pytest.raises(TypeError, match="C type"):
        _driver.Function("kruskal", "kruskal")((1,), (1,), (3,))

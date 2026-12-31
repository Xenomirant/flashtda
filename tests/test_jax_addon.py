"""Host-only checks for the optional version-matched CUDA extension."""
import sys

import pytest

from flashtda import build_histogram as build


def test_select_matching_addon(tmp_path, monkeypatch):
    jaxlib = pytest.importorskip("jaxlib")
    addon = tmp_path / "flashtda_jax_cuda"
    addon.mkdir()
    (addon / "__init__.py").touch()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "flashtda_jax_cuda", raising=False)
    for f in (build._cache_path, build._addon_path):
        f.cache_clear()
    try:
        for dim in (1, 2):
            local = build._cache_path(True, dim)
            packaged = addon / local.name
            assert build.library_path(True, dim) == local
            packaged.touch()
            assert build.library_path(True, dim) == packaged
            assert build.library_path(False, dim) != packaged
            local.parent.mkdir(parents=True, exist_ok=True)
            local.touch()
            assert build.library_path(True, dim) == local
            local.unlink()
        monkeypatch.setattr(jaxlib, "__version__", "0.0.0.unmatched")
        build._cache_path.cache_clear()
        assert not build.library_path(True, 1).exists()
        assert not build.library_path(True, 2).exists()
    finally:
        build._cache_path.cache_clear()
        build._addon_path.cache_clear()

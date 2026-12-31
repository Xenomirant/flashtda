'''
The two backends offer the same public functions with the same arguments. Every difference is
declared here with its reason, so that none appears, or disappears, unnoticed: when this test
fails, either make the backends agree or change the tables below (and docs/contract.md).

The division behind the tables: what is differentiable or has
static shapes exists in both backends; kernels whose work follows the data (graphs, sparse Rips)
exist once, in PyTorch, and JAX takes their pairs through `flashtda.jax.sparse_rips`, as PyTorch
takes the pairs of the JAX kernels with `kernel="jax"`.
'''
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1] / "flashtda"

# modules of one backend only
ONE_BACKEND = {
    "adaptive": "jax",  # statically bounded H1 retries inside JIT
    "bounds": "jax",   # static bounds of the kernels: calibration, enlargement on overflow
    "static": "jax",   # one cloud with static shapes, for use inside jit
    "morse": "torch",  # the middle degree of volumes on critical cells; JAX keeps the clique kernel until it is ported (cubical_pairs(kernel="torch"))
}

# public names of one backend only: module -> (only in PyTorch, only in JAX)
NAMES = {
    # Torch modules own graph state. JAX compiles the shared functional API with jit.
    "geometry": ({"H1Loss", "H2Loss"}, set()),
    # the middle degree of volumes with static bounds (for `static` and `bounds`)
    # the pairs of a batch through one hand-over to the PyTorch kernels (PyTorch takes batches in `cubical_pairs` itself)
    "cubical": (set(), {"static_h1_pairs", "volume_sizes", "cubical_pairs_batch", "cubical_bars_batch"}),
    # the stages of the static kernels, used by `bounds` and `static`
    "h1": (set(), {"h1_extent", "h1_pairs_from_tables", "h1_sizes", "h1_tables"}),
    "h2": (set(), {"h2_compress", "h2_critical", "h2_last", "h2_pairs_from_tables", "h2_sizes", "h2_tables"}),
    # built in PyTorch only: the work follows the data
    "sparse": ({"radius_graph"}, set()),
    # the builder in PyTorch; in JAX the bridge: pairs from PyTorch, values and gradients in JAX
    "sparse_rips": ({"NotSparse", "edge_values", "edges_per_point", "sparse_rips_graph"},
                    {"SparsePairs", "bars_from_pairs", "radius_pairs", "sparse_rips_pairs"}),
    # pairs outside jit, bars and summaries inside
    "subsample": (set(), {"bars_from_pairs", "mean_landscape_from_pairs", "subset_pairs"}),
}

# arguments of one backend only: (module, function) -> (only in PyTorch, only in JAX)
ARGUMENTS = {
    # the segment of the pairing is a matter of the PyTorch kernel; classes that do not end by r are not reported by the bridge
    ("clique", "h1_pairs"): ({"segment"}, {"kernel"}),
    # JAX takes the pairs of the PyTorch kernels with `kernel="torch"` (`flashtda.jax._bridge`), as it does for Rips and cubes
    ("sparse", "h0_pairs"): (set(), {"kernel"}),
    ("clique", "radius_bars"): ({"essential"}, set()),
    # both take the pairs of the other backend with `kernel=`; PyTorch does it in batches of clouds
    ("bars", "cloud_bars"): ({"batch_size"}, set()),
    ("bars", "rips_bars"): ({"batch_size"}, set()),
    ("bars", "rips_pairs"): ({"batch_size"}, set()),
    # PyTorch takes a batch of images, JAX one image (vmap for a batch)
    ("cubical", "cubical_bars"): ({"images"}, {"image", "kernel"}),
    ("cubical", "cubical_pairs"): ({"images"}, {"image", "kernel"}),
    ("cubical", "grid_edges"): ({"device"}, set()),
    # the precision of JAX is set globally (jax_enable_x64)
    ("distances", "gram_distances"): ({"dtype"}, set()),
    # PyTorch sizes its tables from the data; the JAX kernel has static bounds
    ("h1", "rips_h1_pairs"): ({"components", "threshold"}, {"max_pairs", "max_generators", "max_rank", "max_kept", "max_rows"}),
    ("h2", "rips_h2_pairs"): ({"threshold"}, {"max_pairs", "max_generators", "max_rows", "chunk"}),
    # random numbers: a generator in PyTorch, a key in JAX; memory: max_bytes in PyTorch, chosen inside in JAX
    ("subsample", "landmark_subsets"): ({"generator"}, {"key"}),
    ("subsample", "sample_subsets"): ({"generator", "device"}, {"key"}),
    ("subsample", "ph_dimension"): ({"generator", "max_bytes"}, {"key"}),
    ("subsample", "mean_landscape"): ({"max_bytes"}, set()),
    ("subsample", "mean_total_persistence"): ({"max_bytes"}, set()),
    ("subsample", "subset_bars"): ({"max_bytes"}, set()),
}


def public(path):
    '''Shared arguments have the same order, passing convention and defaults.'''
    out = {}
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.name.startswith("_"):
            continue
        params = out[node.name] = {}
        if isinstance(node, ast.FunctionDef):
            a = node.args
            positional = a.posonlyargs + a.args
            defaults = [None] * (len(positional) - len(a.defaults)) + a.defaults + a.kw_defaults
            for arg, default in zip(positional + a.kwonlyargs, defaults, strict=True):
                kind = "keyword" if arg in a.kwonlyargs else "positional" if arg in a.posonlyargs else "both"
                value = ast.unparse(default) if default is not None else None
                params[arg.arg] = (kind, value)
    return out


def modules(backend):
    return {p.stem for p in (ROOT / backend).glob("*.py") if not p.stem.startswith("_")}


def test_modules():
    torch, jax = modules("torch"), modules("jax")
    assert {m: "torch" for m in torch - jax} | {m: "jax" for m in jax - torch} == ONE_BACKEND


def test_names_and_arguments():
    names, arguments = {}, {}
    for module in sorted(modules("torch") & modules("jax")):
        torch, jax = public(ROOT / "torch" / f"{module}.py"), public(ROOT / "jax" / f"{module}.py")
        if set(torch) != set(jax):
            names[module] = (set(torch) - set(jax), set(jax) - set(torch))
        for name in set(torch) & set(jax):
            t, j = torch[name], jax[name]
            if t.keys() != j.keys():
                arguments[(module, name)] = (t.keys() - j.keys(), j.keys() - t.keys())
            assert [p for p in t if p in j] == [p for p in j if p in t], (module, name)
            for p in t.keys() & j.keys():
                if p == "kernel" and (module, name) in {
                    ("bars", "cloud_bars"), ("bars", "rips_bars"), ("bars", "rips_pairs"), ("rtd", "rtd")
                }:
                    assert (t[p], j[p]) == (("both", "'torch'"), ("both", "'jax'"))
                else:
                    assert t[p] == j[p], (module, name, p)
    assert names == NAMES
    assert arguments == ARGUMENTS


def test_input_is_checked_by_value_errors():
    # user input is checked by `flashtda._checks.require` (a ValueError, kept under `python -O`); asserts only for
    # invariants of the kernels themselves
    import re
    left = []
    for path in ROOT.rglob("*.py"):
        for i, line in enumerate(path.read_text().split("\n"), 1):
            if re.match(r"\s*assert ", line):
                left.append(f"{path.relative_to(ROOT)}:{i}")
    assert sorted(left) == ["jax/_f2.py:16", "jax/bounds.py:163", "jax/bounds.py:95"], left

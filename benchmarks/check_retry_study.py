"""Regression checks on partial tiles, ties, repeated retries and H2 spills."""
import argparse
from pathlib import Path

import numpy as np

from bench_retry_study import Kernel, array, fixtures, host, ranked, record, stress_inputs


def check(directory, dim, backends):
    n = 64//dim
    rng = np.random.default_rng(181)
    d = fixtures(n)[:33].copy()
    configs = [(2,62), (3,61), (4,60), (32,32)] if dim == 1 else [(3,4,25), (8,8,16), (11,11,10)]
    for i in (0,1,2,3,6,8,9,14,15,16,17,23,28,29,30,31,32):
        g = np.repeat(np.arange(len(configs[i % len(configs)])), configs[i % len(configs)])
        g = rng.permutation(g)
        d[i] = 1+(g[:, None] == g[None, :]).astype("f")
        np.fill_diagonal(d[i], 0)
    # More than one full tile and a tail. The group at index 32 must retry.
    d[32] = d[3 if dim == 1 else 2]
    expected = ranked(d, dim)
    variants = ["base", "adaptive", "compact", "p4", "p8", "p16"]
    if dim == 2:
        variants += ["force", "pad2", "pad3"]
    kernels = {v:Kernel(directory, dim, v) for v in variants}
    diag = Kernel(directory, dim, "width")
    for backend in backends:
        raw = array(backend, d)
        sizes = host(diag.select(raw)[1])
        if dim == 1:
            assert any((sizes>64)&(sizes<=128)) and max(sizes)==961
        else:
            assert any((sizes>64)&(sizes<=768)) and max(sizes)>768
        print(backend, dim, "coordinates", sizes.astype(int).tolist(), flush=True)
        for length in (1,17,33):
            for reverse in [False,True]:
                ix = np.arange(length)
                if reverse:
                    ix = 32-ix
                record({v:k.select for v,k in kernels.items()}, (array(backend,d[ix]),), -1, {},
                       (expected[ix], np.zeros(length)))
        if dim == 2:
            steps = {}
            for count in (0,17,2,0):
                data = stress_inputs(dim, 17, count, rng)
                batch = tuple(array(backend,f,True) for f in data)
                if not steps:
                    steps = {k:kernels[k].step(*batch) for k in ("base","force","compact")}
                record(steps,batch,-1,{})
        print(backend, dim, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--backends", nargs="+", default=["torch", "jax"])
    args = parser.parse_args()
    for d in (1,2):
        check(args.directory, d, args.backends)

"""Compare complete endpoint histograms to giotto-ph and time wide retries.

Run with PYTHONPATH=.:tests to reuse the strict edge-order oracle.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import torch

from flashtda._histogram import counts
from test_endpoint_cuda import ranked


def fixtures(n):
    rng = np.random.default_rng(1281)
    x = rng.normal(size=(128, n, 9)).astype("f")
    d = ((x[:, None]-x[:, :, None])**2).sum(-1)
    d[32:56] = np.round(d[32:56])
    d[56:80] = rng.uniform(size=(24, n, n))
    d[56:80] += d[56:80].transpose(0, 2, 1)
    for k in range(80, 128):
        groups = rng.integers(0, rng.integers(2, 10), size=n)
        d[k] = 1.+(groups[:, None] == groups[None, :])
        if k % 2:
            noise = rng.uniform(0, .01, size=(n, n))
            d[k] += noise+noise.T
    d[:, np.arange(n), np.arange(n)] = 0.
    return d


def runner(backend, dim):
    if backend == "torch":
        def run(a):
            result = counts(torch, a, True, dim=dim)
            torch.cuda.synchronize()
            return result

        return run, lambda d: torch.tensor(d, device="cuda"), lambda x: x.cpu().numpy()
    compiled = jax.jit(lambda z: counts(jnp, z, True, dim=dim))
    return lambda a: jax.block_until_ready(compiled(a)), jnp.asarray, np.asarray


def measure(dim, backend, data, expected, runs):
    run, array, host = runner(backend, dim)
    h, status = map(host, run(array(data)))
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_array_equal(h, expected)
    n = data.shape[-1]
    group = np.arange(n)//(32 if dim == 1 else 11)
    wide = (1.+(group[:, None] == group[None, :])-2*np.eye(n)).astype("f")
    high = ranked(wide[None], dim)
    results = []
    for count in [0, 1, 4, 16]:
        d, target = data[:16].copy(), expected[:16].copy()
        d[:count], target[:count] = wide, high
        a = array(d)
        times = []
        for i in range(-2, runs):
            start = perf_counter()
            h, status = run(a)
            if i >= 0:
                times.append((perf_counter()-start)*1000)
        np.testing.assert_array_equal(host(h), target)
        np.testing.assert_array_equal(host(status), 0)
        print(dim, backend, count, np.median(times), flush=True)
        results.append(dict(dim=dim, backend=backend, wide=count, clouds=16, ms=times))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for dim in (1, 2):
        data = fixtures(64//dim)
        expected = ranked(data, dim)
        for name in ("torch", "jax"):
            results.extend(measure(dim, name, data, expected, args.runs))
            args.out.write_text(json.dumps(results, allow_nan=False)+"\n")

"""Experimental backward rules for H1. Discrete pairings and forward losses stay unchanged."""
import numpy as np


def stop(xp, x):
    if xp.__name__ == "torch":
        return x.detach()
    import jax
    return jax.lax.stop_gradient(x)


def gradient_only(xp, original, surrogate):
    return stop(xp, original) + (surrogate - stop(xp, surrogate))


def arange(xp, n, ref):
    return xp.arange(n, device=ref.device) if xp.__name__ == "torch" else xp.arange(n)


def selected(xp, d, signal, edges, method, bandwidth):
    """Read one scalar per selected edge. 'signal' is the differentiable cost per edge.

    A block of distance matrices can share a cost matrix, as when input and
    latent distances both select terms in the same geometry penalty.
    """
    batch = arange(xp, len(d), d)[:, None]
    rows = batch % len(signal)
    u, v = edges[..., 0], edges[..., 1]
    exact = signal[rows, u, v]
    if method == "h1":
        return exact
    if method not in ("spread", "damp"):
        raise ValueError(method)
    # Alternative edges touch one endpoint and exclude the diagonal and the
    # selected edge. Normalize weights independently for each selected edge.
    d = stop(xp, d)
    center = d[batch, u, v][..., None]
    w = arange(xp, d.shape[-1], d)
    allowed = (w != u[..., None]) & (w != v[..., None])
    numerator, denominator = exact, 1.
    peak = xp.zeros_like(exact)
    for endpoint in (u, v):
        distance = xp.abs(d[batch, endpoint] - center)
        weight = (1. - distance / bandwidth).clip(min=0.) * allowed
        if method == "damp":
            peak = xp.maximum(peak, xp.amax(weight, axis=-1))
        else:
            numerator = numerator + (weight * signal[rows, endpoint]).sum(axis=-1)
            denominator = denominator + weight.sum(axis=-1)
    surrogate = exact * (1.-peak) if method == "damp" else numerator / denominator
    return gradient_only(xp, exact, surrogate)


def jitter_pattern(n, seed=627):
    # Fixed common randomness makes the sensitivity measurement repeatable.
    noise = np.triu(np.random.default_rng(seed).uniform(-1., 1., (n, n)), 1)
    return (noise + noise.T).astype(np.float32)


def reduce_pairs(xp, d, signal, pairing, method, bandwidth, noise=None, *, lifetimes=False):
    """Sum H1 lengths or average the geometry errors selected by both sets of endpoints."""
    if method == "jitter":
        if noise is None:
            raise ValueError("jitter requires a symmetric noise matrix")
        query = xp.concatenate((d, d+noise*bandwidth, d-noise*bandwidth), axis=0)
        rule = "h1"
    else:
        query, rule = d, method
    birth, death, valid, failed = pairing(query)
    start = selected(xp, query, signal, birth, rule, bandwidth)
    end = selected(xp, query, signal, death, rule, bandwidth)
    terms = (end-start if lifetimes else end+start)*valid
    def total(cost, mask):
        if lifetimes:
            return cost.sum(axis=1)
        return cost.sum()/(2*mask.sum()).clip(min=1)
    if method == "jitter":
        k = len(d)
        raw, pos, neg = [total(terms[i:i+k], valid[i:i+k]) for i in (0, k, 2*k)]
        return gradient_only(xp, raw, (pos+neg)/2), failed
    return total(terms, valid), failed

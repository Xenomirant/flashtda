"""First-order feature updates for the BF16 classifier study, with frozen reference."""
from gradient_surrogates import stop

REFERENCE = ("plain", "h1", "matrix", "project1", "project10", "blend1", "reference", "anchors", "refresh")
CONDITION = ("h1", "matrix", "lm", "graph", "whiten", "shrink")
PACKED = ("h1", "matrix", "counts", "components", "counts_project", "counts_reference")
FAST = ("plain", "components", "components_project", "components_blend", "components_reference")
MODES = set(REFERENCE + CONDITION + PACKED + FAST) - {"plain", "h1", "anchors", "refresh"}


def matmul(a, b):
    # FP32 GPU dot defaults differ between XLA and PyTorch. TF32 changes
    # edge ordering before the topological calculation even begins.
    if type(a).__module__.startswith("torch"):
        return a @ b
    import jax
    return jax.numpy.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def histogram(xp, d, pairing):
    birth, death, valid, failed = pairing(d)
    n = d.shape[-1]
    edges = xp.concatenate((birth, death), axis=1)
    ok = xp.concatenate((valid, valid), axis=1)
    ids = xp.where(ok, n * edges[..., 0] + edges[..., 1], 0)
    out = xp.zeros_like(d).reshape(len(d), -1)
    if xp.__name__ == "torch":
        out.scatter_add_(1, ids.long(), ok.to(d.dtype))
    else:
        out = out.at[xp.arange(len(d))[:, None], ids].add(ok.astype(d.dtype))
    return out.reshape(d.shape), failed


def pullback(xp, y, b, s, u):
    sym = u + u.swapaxes(1, 2)
    radial = 2*(u*b).sum(axis=(1, 2), keepdims=True)/y.shape[1]
    return (4/s)*((sym.sum(axis=-1, keepdims=True)-radial)*y - matmul(sym, y))


def direction(xp, z, a, b, left, w, mode):
    y = z-z.mean(axis=1, keepdims=True)
    s = 2*(y*y).sum(axis=-1).mean(axis=1)[:, None, None]+1.e-8
    m = w.sum().clip(min=1)
    g = pullback(xp, y, b, s, w*(b-a))/m
    failure = xp.zeros_like(m)
    if mode.startswith(("project", "blend")):
        anchor = pullback(xp, y, b, s, left*(b-a))/left.sum().clip(min=1)
        if mode == "blend1":
            return .5*(g+anchor), failure
        norm2 = (anchor*anchor).sum(axis=(1, 2), keepdims=True)
        dot = (g*anchor).sum(axis=(1, 2), keepdims=True)
        shared = xp.where(norm2 > 0, anchor*(dot/xp.where(norm2 > 0, norm2, 1.)), g)
        return shared + (g-shared)/(1+int(mode[7:])), failure
    if mode in ("matrix", "reference"):
        return g, failure
    from matrix_condition import condition
    return condition(xp, y, a, b, s, w, g, mode)


def penalty(xp, z, a, b, mode, pairing):
    # Only the hidden features receive a gradient. Recompute counts each call.
    a, b = stop(xp, a), stop(xp, b)
    if mode.startswith(("counts", "components")):
        from h1_counts import counts
        only = mode.endswith("_reference")
        matrices = a if only else xp.concatenate((a, b), axis=0)
        both, status = counts(xp, matrices, components=mode.startswith("components"))
        left, failed = both[:len(a)], status.sum()
        w = left if only else left+both[len(a):]
        mode = {"project": "project1", "blend": "blend1"}.get(mode.partition("_")[2], "matrix")
    elif mode == "reference":
        left, failed = histogram(xp, a, pairing)
        w = left
    else:
        both, failed = histogram(xp, xp.concatenate((a, b), axis=0), pairing)
        left = both[:len(a)]
        w = left + both[len(a):]
    value = (w*(b-a)**2).sum()/w.sum().clip(min=1)
    z = z.reshape(*b.shape[:2], -1)
    g, overflow = direction(xp, stop(xp, z), a, b, left, w, mode)
    # Explicit first-order pullback, zero primal contribution.
    return value + ((z-stop(xp, z))*g).sum(), failed + overflow


PROJECTIONS = {"full": 0., "proj_10": .1, "proj_25": .25, "proj_50": .5, "proj_100": 1.}
CACHED = ("fixed", "periodic", "uniform", "adaptive", "all_student")
PROMOTION = ("plain", *PROJECTIONS, *CACHED)


def promoted(xp, x, z, mode, weights):
    """Either the public loss, or an experimental cached reference schedule."""
    from flashtda._endpoint import _histograms, _penalty
    if xp.__name__ == "torch":
        from flashtda.torch.geometry import h1_loss, _normalized
    else:
        from flashtda.jax.geometry import h1_loss, _normalized
    if mode in PROJECTIONS:
        return h1_loss(x, z, projection=PROJECTIONS[mode], kernel="cuda")
    a, b = _normalized(stop(xp, x)), _normalized(stop(xp, z))
    w = weights
    if mode == "all_student":
        w = w + _histograms(xp, b, "cuda")
    elif mode in ("uniform", "adaptive"):
        k = len(a)//8
        if mode == "uniform":
            # Minibatches are randomly permuted, so this samples k clouds uniformly.
            w = xp.concatenate((w[:k]+_histograms(xp, b[:k], "cuda"), w[k:]))
        else:
            score = (w*(a-b)**2).sum(axis=(1, 2))/w.sum(axis=(1, 2)).clip(min=1)
            if xp.__name__ == "torch":
                ids = xp.topk(score, k).indices
                w = w.index_add(0, ids, _histograms(xp, b[ids], "cuda"))
            else:
                import jax
                ids = jax.lax.top_k(score, k)[1]
                w = w.at[ids].add(_histograms(xp, b[ids], "cuda"))
    return _penalty(xp, z, a, b, weights, w)

WINDOW = ("full", "fixed", "all_student", "periodic", "drift")


def refresh_count(history, previous, last):
    """Spend one full refresh per eight steps on average, credit bounded by one.

    Compare the last two reference-only tails (steps 5..7 of each window).
    A shift of at least 5% borrows a launch, a quieter window saves one.
    """
    credit = len(previous) - sum(previous)
    if last:
        return 1+credit
    if len(history) < 16:
        return 1
    old = sum(row[1] for row in history[-11:-8])
    now = sum(row[1] for row in history[-3:])
    requested = 2 if abs(now-old) >= .05*max(old, 1.e-12) else 0
    return min(2+credit, max(credit, requested))

"""H1 and H2 endpoint loss shared by PyTorch and JAX. All selections are detached."""
from math import comb, isfinite

from ._checks import require
from ._histogram import counts, library_path, nvidia_backend, packaged


def _mm(xp, a, b):
    if xp.__name__ == "torch":
        return a @ b
    import jax
    return xp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def _histograms(xp, d, kernel, dim=1):
    n = d.shape[1]
    torch = xp.__name__ == "torch"
    if not torch:
        import jax
    if kernel != "native":
        supported = (n == 64//dim and d.dtype == xp.float32 and
                     (not torch or d.is_cuda) and nvidia_backend(xp)
                     and ((torch and packaged(d.device, dim)) or library_path(jax=not torch, dim=dim).is_file()))
        if supported:
            hist, status = counts(xp, d, components=True, dim=dim)
            # Never use an incomplete histogram as a training target.
            return xp.where((status == 0)[:, None, None], hist, xp.nan)
        require(kernel == "auto", f"CUDA histogram needs {64//dim} points, FP32 working precision, NVIDIA CUDA "
                "and a compatible CUDA wheel or python -m flashtda.build_histogram")
    if torch:
        from .torch.bars import rips_pairs
        birth, death, valid, _ = rips_pairs(d, dim)
    else:
        from .jax.static import rips_pairs
        # Bounds for complete clouds. At most one candidate per killing simplex.
        birth, death, valid, overflow = jax.vmap(
            lambda a: rips_pairs(a, dim, comb(n, dim+1), comb(n, dim+2)))(d)
    edges = xp.concatenate((birth, death), axis=1)
    ok = xp.concatenate((valid, valid), axis=1)
    ids = xp.where(ok, n * edges[..., 0] + edges[..., 1], 0)
    out = xp.zeros_like(d).reshape(len(d), -1)
    if torch:
        out.scatter_add_(1, ids.long(), ok.to(d.dtype))
    else:
        out = out.at[xp.arange(len(d))[:, None], ids].add(ok.astype(d.dtype))
        out = xp.where(overflow[:, None], xp.nan, out)
    return out.reshape(d.shape)


def _pullback(xp, y, b, scale, residual):
    sym = residual + residual.swapaxes(1, 2)
    radial = 2*(residual*b).sum(axis=(1, 2), keepdims=True)/y.shape[1]
    return (4/scale)*((sym.sum(axis=-1, keepdims=True)-radial)*y - _mm(xp, sym, y))


def _penalty(xp, z, a, b, left, w, projection=0.):
    """First-order pullback for detached distances and endpoint multiplicities."""
    if xp.__name__ == "torch":
        frozen = z.detach()
    else:
        from jax.lax import stop_gradient
        frozen = stop_gradient(z)
    y = frozen-frozen.mean(axis=1, keepdims=True)
    scale = 2*(y*y).sum(axis=-1).mean(axis=1)[:, None, None]+1.e-8
    mass = w.sum().clip(min=1)
    value = (w*(b-a)**2).sum()/mass
    g = _pullback(xp, y, b, scale, w*(b-a))/mass
    if projection:
        anchor = _pullback(xp, y, b, scale, left*(b-a))/left.sum().clip(min=1)
        norm2 = (anchor*anchor).sum(axis=(1, 2), keepdims=True)
        dot = (g*anchor).sum(axis=(1, 2), keepdims=True)
        shared = xp.where(norm2 > 0, anchor*(dot/xp.where(norm2 > 0, norm2, 1.)), g)
        g = shared + (g-shared)/(1+projection)
    return value + ((z-frozen)*g).sum()


def loss(xp, x, y, projection, kernel, normalize, working, dim=1):
    require(x.ndim == y.ndim == 3 and x.shape[:2] == y.shape[:2] and len(x)
            and dim+2 <= x.shape[1] <= 64//dim and x.shape[-1] and y.shape[-1],
            f"expected aligned nonempty (B,n,d) clouds with {dim+2} <= n <= {64//dim}")
    require(isfinite(projection) and projection >= 0, "expected finite nonnegative projection")
    require(kernel in ("auto", "native", "cuda"), "expected kernel auto, native or cuda")
    if xp.__name__ == "torch":
        x, z = working(x.detach()), working(y)
        a, b = normalize(x), normalize(z.detach())
    else:
        from jax.lax import stop_gradient
        z = working(y)
        a, b = normalize(stop_gradient(x)), normalize(stop_gradient(z))
    hist = _histograms(xp, xp.concatenate((a, b), axis=0), kernel, dim)
    left = hist[:len(a)]
    return _penalty(xp, z, a, b, left, left+hist[len(a):], projection)

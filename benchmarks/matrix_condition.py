"""Conditioning controls on fixed-shape batches of feature gradients."""
from matrix_updates import matmul, pullback


def solve(xp, lhs, rhs):
    if xp.__name__ == "torch":
        out, info = xp.linalg.solve_ex(lhs, rhs)
        return out, (info != 0).sum()
    import jax.scipy.linalg
    out = jax.scipy.linalg.solve(lhs, rhs, assume_a="pos")
    return out, (~xp.isfinite(out)).any(axis=(-1, -2)).sum()


def lm(xp, y, a, b, s, w, capacity=192):
    """Solve in edge space. Padded rows have zero RHS and a positive diagonal."""
    size, n, _ = b.shape
    flat = w.reshape(size, -1)
    capacity = min(capacity, n*n)
    torch = xp.__name__ == "torch"
    device = {"device": y.device} if torch else {}
    if torch:
        weight, ids = xp.topk(flat, capacity, dim=1, sorted=False)
    else:
        import jax
        weight, ids = jax.lax.top_k(flat, capacity)
    count = (flat > 0).sum(axis=-1)
    overflow = (count > capacity).sum()
    rows = xp.arange(size, **device)[:, None]
    i, j = ids//n, ids % n
    eye = xp.eye(n, dtype=y.dtype, **device)
    inc, delta = eye[i]-eye[j], y[rows, i]-y[rows, j]
    root = xp.sqrt(weight)
    d = b[rows, i, j]
    k = matmul(inc, inc.swapaxes(1, 2))*matmul(delta, delta.swapaxes(1, 2))
    k = k + d[:, :, None]*d[:, None, :]*(4*(y*y).sum(axis=(1, 2), keepdims=True)/n**2 - 4*s/n)
    k = k*(root[:, :, None]*root[:, None, :])*(2/s)**2
    unit = xp.eye(capacity, dtype=y.dtype, **device)
    damping = (k*unit).sum(axis=(1, 2))/count.clip(min=1)
    damping = damping.clip(min=1.e-12)[:, None, None]
    r = root*(d-a[rows, i, j])
    solved, failed = solve(xp, k + unit*damping, damping*r[:, :, None])
    u = xp.zeros_like(flat)
    values = root*solved[..., 0]
    if torch:
        u.scatter_(1, ids, values)
    else:
        u = u.at[rows, ids].set(values)
    return pullback(xp, y, b, s, u.reshape(b.shape))/w.sum().clip(min=1), overflow+failed


def condition(xp, y, a, b, s, w, g, mode):
    if mode == "lm":
        return lm(xp, y, a, b, s, w)
    n = y.shape[1]
    device = {"device": y.device} if xp.__name__ == "torch" else {}
    eye = xp.eye(n, dtype=y.dtype, **device)
    if mode == "graph":
        affinity = xp.exp(-a/.1)*(1-eye)
        degree = affinity.sum(axis=-1, keepdims=True)
        lap = (degree*eye-affinity)/degree.mean(axis=1, keepdims=True).clip(min=1.e-12)
        return solve(xp, eye+10*lap, g)
    k = matmul(g, g.swapaxes(1, 2))
    mu = ((k*eye).sum(axis=(1, 2), keepdims=True)/n).clip(min=1.e-30)
    if mode == "shrink":
        # C(C + 10 mu I)^-1 without an eigenvalue decomposition.
        return solve(xp, k+10*mu*eye, matmul(k, g))
    if mode == "whiten":
        vals, vec = xp.linalg.eigh(k/mu)
        scales = 1/xp.sqrt(1+vals.clip(min=0))
        return matmul(vec*scales[:, None, :], matmul(vec.swapaxes(1, 2), g)), xp.zeros_like(w[0, 0, 0])
    raise ValueError(mode)

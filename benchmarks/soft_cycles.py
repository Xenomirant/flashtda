"""Experimental geometry penalties on finite clouds. No barcode is computed."""
from gradient_surrogates import stop


def lune_weights(d, xp, width):
    # Eliminate the two endpoints as candidate witnesses using infinite diagonals.
    n = d.shape[-1]
    kwargs = {"device": d.device} if xp.__name__ == "torch" else {}
    eye = xp.eye(n, dtype=xp.bool, **kwargs)
    a = xp.where(eye, float("inf"), d)
    first = xp.amin(xp.maximum(a[:, :, None, :], a[:, None, :, :]), axis=-1)
    return xp.where(eye, 0., 1./(1.+xp.exp((d-first)/width)))


def cycle_weights(a, xp):
    # Count closed four-step walks through each side. Remove walks
    # that immediately retrace a step, adding back their intersection.
    two = a @ a
    sq = a*a
    degree = sq.sum(axis=-1)
    sides = a*(two @ a - a*(degree[:, :, None] + degree[:, None, :] - sq))
    # Two distinct common neighbours define a cycle with the diagonal i,j.
    # Ordered choices count it twice, balancing side and diagonal mass.
    diagonal = two*two - sq @ sq
    n = a.shape[-1]
    kwargs = {"device": a.device} if xp.__name__ == "torch" else {}
    eye = xp.eye(n, dtype=xp.bool, **kwargs)
    return xp.where(eye, 0., (sides+diagonal).clip(min=0.))


def penalty(a, b, xp, mode, width=.02):
    d = stop(xp, xp.concatenate((a,b), axis=0))
    if mode == "softnn":
        kwargs = {"device": d.device} if xp.__name__ == "torch" else {}
        eye = xp.eye(d.shape[-1], dtype=xp.bool, **kwargs)
        dist = xp.where(eye, float("inf"), d)
        w = xp.exp((xp.amin(dist, axis=-1, keepdims=True)-dist)/width)
        w = w / w.sum(axis=-1, keepdims=True)
    elif mode == "cycles":
        w = cycle_weights(lune_weights(d, xp, width), xp)
    else:
        raise ValueError(mode)
    weight = w[:len(a)] + w[len(a):]
    return (weight*(a-b)**2).sum()/weight.sum().clip(min=1.e-6)

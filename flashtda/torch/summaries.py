'''Summaries of bars (PyTorch).'''
import torch


def landscapes(bars: torch.Tensor, mask: torch.Tensor, grid: torch.Tensor, levels: int = 3):
    '''
    Persistence landscapes: level k at t is the k-th largest value of max(0, min(t - b, d - t))
    over the bars [b, d].

    Args:
    bars, mask: (..., P, 2) and (..., P), see `flashtda.torch.bars`
    grid: (T,) points t
    levels: number of levels

    Returns a (..., levels, T) tensor
    '''
    tents = torch.minimum(grid - bars[..., 0:1], bars[..., 1:2] - grid).clamp_min(0) * mask[..., None]
    if tents.shape[-2] < levels:
        tents = torch.nn.functional.pad(tents, (0, 0, 0, levels - tents.shape[-2]))
    return tents.topk(levels, dim=-2).values


def total_persistence(bars: torch.Tensor, mask: torch.Tensor, p: float = 1.0, *, positive_only: bool = False):
    """Sum of (death - birth)^p over the bars, shape (...).

    With positive_only, zero-length bars contribute no gradient. Otherwise
    the selected pairing defines a one-sided derivative at a tie for p=1.
    """
    if positive_only:
        mask = mask & (bars[..., 1] > bars[..., 0])
    length = torch.where(mask, bars[..., 1] - bars[..., 0], torch.ones_like(bars[..., 0]))     # 1 on the padding: finite gradient for p < 1
    return (length.pow(p) * mask).sum(dim=-1)


def diagrams(bars: torch.Tensor, mask: torch.Tensor):
    '''
    The bars of every cloud as a NumPy array (k, 2) of [birth, death], the format of other tools
    (ripser's `dgms`, persim, Gudhi, giotto-tda). bars, mask: (B, P, 2) and (B, P), or one cloud
    (P, 2) and (P,), which gives one array. Essential classes are rows with death inf when the
    bars were made with `essential=float("inf")`. No gradient.
    '''
    if bars.dim() == 2:
        return diagrams(bars[None], mask[None])[0]
    b, m = bars.detach().cpu().numpy(), mask.cpu().numpy()
    return [b[i][m[i]] for i in range(b.shape[0])]

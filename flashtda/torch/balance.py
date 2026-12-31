'''
The weight of a topological loss term from gradient norms (PyTorch).

A term added to a segmentation or reconstruction loss pushes the network as hard as its gradient, not its value, says,
and the two scales can be far apart: on CREMI (3-D, Stucki et al. 2024's setting) the Betti matching loss at the
paper's weight pushed the network's output about 2,000 times harder than Dice and cost Dice, though its value was only
50 times Dice's; the weight that matched the pushes lay below the paper's whole grid of weights (2026-12-11).

`balanced_loss` weights the term so that its gradient at the network's output is `ratio` times the base loss's
(GradNorm-like matching, Chen et al. 2018, on the one tensor every parameter's gradient passes): the weight is
ratio * |d base / d output| / |d term / d output|, the norms averaged over steps. The ratio still depends on the data
(3 on CREMI, 30 on TopoMortar in 2-D, each chosen on validation from a few values), but it means the same thing
everywhere, where a weight found for one normalisation, patch size or dataset does not carry over.
'''
import torch

from .._checks import require


def balanced_loss(base: torch.Tensor, term: torch.Tensor, output: torch.Tensor, norms: torch.Tensor | None = None,
                  ratio: float = 1.0, decay: float = 0.9):
    '''
    base + weight * term, the weight making the gradient of the term at `output` `ratio` times that of base.

    Args:
    base, term: scalar losses computed from output (base: e.g. Dice; term: e.g. `betti_matching_loss(...).mean()`)
    output: a tensor both are computed from, usually the network's output (logits); float32 or bfloat16 (in float16
        a loss over many pixels has gradients per pixel that round to zero: pass `out.float()` and compute both from it)
    norms: (2,) the moving averages of the two gradient norms from the previous step (None at the first); keep them
        with the model's checkpoint
    ratio: how hard the term pushes against base; choose it on validation (1 to 30 in our experiments)
    decay: of the moving averages (0: this step's norms only)

    Returns loss (scalar; its gradient is that of base plus weight times that of term, the weight a constant),
    weight (scalar, no gradient; 0 while the term has had no gradient at output), norms (2,) for the next step.
    '''
    require(output.dtype != torch.float16, "output in float16: gradients per pixel round to zero; pass output.float() "
            "and compute both losses from it")
    grads = [torch.autograd.grad(t, output, retain_graph=True, allow_unused=True)[0] if t.requires_grad else None for t in (base, term)]
    now = torch.stack([torch.zeros((), device=output.device) if g is None else g.detach().float().norm() for g in grads])
    if norms is None:
        norms = now
    else:
        norms = norms.to(now.device, now.dtype)
        norms = torch.where(norms > 0, decay * norms + (1 - decay) * now, now)
    weight = torch.where(norms[1] > 0, ratio * norms[0] / norms[1].clamp(min=torch.finfo(norms.dtype).tiny), 0.0)
    return base + weight * term, weight, norms

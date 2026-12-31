'''
JAX backend, the same layers, names and interface as `flashtda.torch` (docs/contract.md):

    mst, h1, h2     kernels: pairs of simplices, no gradient
    bounds          static bounds of the H1 and H2 kernels
    adaptive        batched H1 with on-device retries inside `jit`
    static          bars and subsample averages of one cloud with static shapes, for `jit`
    distances       distance matrices and distances of selected pairs
    bars            [birth, death] values of the pairs, differentiable
    geometry        H1 and H2 endpoint losses and experimental soft relative neighbourhood loss
    summaries       landscapes, total persistence
    rtd, subsample, betti_matching  losses
    balance         the weight of a loss term from gradient norms
'''

'''
PyTorch backend. Layers, each importing only from those above it:

    mst, h1, h2     kernels: pairs of simplices, no gradient
    distances       distance matrices and distances of selected pairs
    bars            [birth, death] values of the pairs, differentiable
    geometry        H1 and H2 endpoint losses and experimental soft relative neighbourhood loss
    summaries       landscapes, total persistence
    rtd, subsample, betti_matching  losses
    balance         the weight of a loss term from gradient norms
'''

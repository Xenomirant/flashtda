'''
Tuning of the JAX kernels: every constant that changes speed or memory but not the result.

The kernels read these values when they are traced (`_tuning.NAME`). A compiled kernel keeps
the values it was traced with, so a change takes effect for shapes or bounds that are traced
afterwards. Every value gives the same pairs.
'''

# Working memory
CHUNK = 1 << 25                    # entries of a temporary formed in pieces (blocks of the rank tables)
BATCH_BYTES = 1 << 31              # bytes of rank tables of the clouds processed at a time (`bounds`, `static`)
SUBSAMPLE_CHUNK = 1 << 26          # entries of the random draws of `subsample.sample_subsets` at a time

# Distances (`distances.pairwise_distances`). Unlike the others this one can change the pairs, among nearly
# equal distances only: above it the Gram matrix orders the edges (as `flashtda.torch._tuning`)
DIFFERENCES_MAX_COORDINATES = 128  # differences of coordinates up to this many coordinates, the centred Gram matrix above
                                   # (float32 clouds: in float64; for finding pairs also without `jax_enable_x64`, which is
                                   # turned on inside `distances._pair_distances`; differentiable distances keep differences)
DIFFERENCES_BLOCK = 16             # coordinates summed per pass over the (n, n) total (`distances._sum_squares`): the
                                   # order of the additions, so the last bits; 8192 points in 3,072 coordinates
                                   # 74 ms at 8, 64 ms at 16, 79 ms at 32 (shared GPU, 2026-12-08)

# Reduction over F2 (`_f2.reduce`)
DENSE_MAX_SIZE = 1 << 26           # GPU: few-round dense reduction up to this many (column, coordinate) entries

# Spanning tree (`mst.mst_edges`)
MINIMAX_MAX_POINTS = {"cpu": 0, "gpu": 32}   # min-max squaring up to this many points; above it Boruvka on
                                   # a GPU (256 x 256 points: 63 -> 0.8 ms against min-max), Prim on the CPU

# H1 (`h1.rips_h1_pairs`)
H1_NEAR = 2                        # nearest vertices x < w tested in the lune table before a candidate is listed: each
                                   # test is a pass over the table, a listed candidate costs ~16 ns in the component rule;
                                   # Gaussian 8192 points 2189 -> 1666 ms, 4096 points 283 -> 181 ms against 8 tests
                                   # (the static kernel inside jit forms a vector per listed candidate: 5 times more)
BIRTH_NEAR = 16                    # vertices of the nearest-neighbour test for births (`h1._last_birth`)
BIRTH_EXACT = 64                   # births: edges that pass the nearest-neighbour test, tested on all vertices at a time
LIST_PIECE = 1 << 16               # candidates listed at a time from a block of the lune table
EXTEND = 16                        # first max_rank: the last birth plus 1 / EXTEND of it; doubled extension on overflow
FILTER_MIN_POINTS = 256            # smaller clouds have few candidates: all are reduced, no component rule

# H2 (`h2.rips_h2_pairs`)
H2_NEAR = 4                        # vertices of the first test of a tetrahedron
APEX = 8                           # H2: deepest vertices of a lune tried as its apex before its graph is formed

# Vectors over F2 as lists of coordinates (`_f2.list_width`), as in the PyTorch backend
PACKED_MAX_BYTES = None            # packed bits up to this many bytes of vectors held at once, lists above;
                                   # None: a quarter of the free memory of the device (8 GB on the CPU)
LIST_WIDTH = 64                    # coordinates per list at first; 4 times more after an overflow
LIST_GAIN = 4                      # lists only when they take this many times less memory than packed bits
H2_STOP_MIN = 500_000_000          # entries of the (rank, vertex) tables (B m n) from which the eager H2 wrappers stop early:
                                   # from 1,024 points of one cloud. Free H100, the clouds of bench_kernels.py, early / whole:
                                   # 1,024 Gaussian points 4.0 s / out of memory (7.3 s in the guarded cells), sphere 2.5 /
                                   # 2.6 s, square 0.23 / 0.21 s; below, the stop costs its extra pass over the forests and
                                   # its restarts: 768 points 1.59 / 1.49 s (Gaussian), 1.53 / 0.89 s (sphere); 512 points
                                   # 0.30 / 0.35, 0.23 / 0.18 s

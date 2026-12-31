'''
Tuning of the PyTorch kernels: every constant that changes speed or memory but not the result.

The kernels read these values at call time (`_tuning.NAME`), so they can be changed for one
run or in a test with `monkeypatch.setattr(_tuning, "NAME", value)`. Every value gives the same
pairs; tests check this for the ones that switch between code paths.

Pairs (cuda, other) are device dependent. On CUDA the cost of a kernel is mostly its number of
operations (each takes about 10 microseconds to launch), so fewer and larger steps win; on
the CPU the cost is the work, so smaller steps that skip work win. The measurements behind a
value are in its comment.
'''
import torch


def on(dev: torch.device, values):
    '''The value of a (cuda, other) pair for the device.'''
    return values[0] if dev.type == "cuda" else values[1]


# Working memory: entries of a temporary that is formed in pieces
CHUNK = 1 << 25                    # 32-128 MB per temporary of int32 or bool entries
SMALL_CHUNK = 1 << 22              # temporaries that are (list of edges, 16 vertices) wide

# Distances (`distances.pairwise_distances`)
DIFFERENCES_MAX_COORDINATES = 128  # differences written out up to this many coordinates (the values of the bars' formula, on every
                                   # device); on CUDA torch.cdist is 6 to 28 times slower below, faster above (784: 7 against 23 ms)
WIDE_GRAM = True                   # clouds of more than DIFFERENCES_MAX_COORDINATES coordinates: distances from the float64 Gram matrix of
                                   # the centred cloud instead of differences (found on real data, 2026-11-22: the differences were all of
                                   # H0 there, 78 ms for 4,096 CIFAR-10 images). False: differences, exact in the precision of the input
DIFFERENCES_CHUNK = 1 << 27        # entries of (rows, n, d) differences at a time

# Spanning tree (`mst.mst_edges`)
MINIMAX_MAX_WORK = 1 << 26         # CUDA: min-max squaring up to B n^3 entries, Boruvka above
MINIMAX_MAX_POINTS = 32            # other devices: min-max squaring up to this many points, Prim above
MINIMAX_CHUNK = 1 << 26            # entries of the (B, n, n, n) temporary of one squaring
BORUVKA_CHECK_WORK = 0             # Boruvka stops after the last merge (one host check per round) from B n^2 entries on.
                                   # Always, since 2026-11-21: on a free H100 the check won in all 14 cases tried (Gaussian and
                                   # uniform points; one cloud of 1,024: 7.4 -> 3.0 ms, of 2,048: 8.4 -> 2.9, 256 clouds of 128:
                                   # 5.1 -> 3.5, of 32: 3.5 -> 2.7): the rounds after the last merge were most of the fixed 8 ms
                                   # of H0. Until then 1 << 24, from a comparison (256 x 128: 5.8 against 10.7 ms) that was
                                   # probably taken on a shared GPU, where a host check waits for the other jobs

# Reduction over F2 (`_f2.reduce`)
DENSE_MAX_SIZE = 1 << 26           # CUDA: few-round dense reduction up to this many (cloud, column,
                                   # coordinate) entries; faster below (1024 points: 35 -> 4.5 ms), slower above
                                   # (4096 Gaussian points: 220 against 76 ms)
ROUNDS_CHECK = 8                   # CUDA rounds of the reduction between host checks (`_f2.reduce_synced_rarely`)
ROUNDS_TABLE = 1 << 24              # CUDA: rounds on all live columns up to this many words (columns x words), compacting rounds above:
                                   # idle H100, clique H1 of 200K points in 4-D (1.7M edges, 130K births) 9.0 -> 0.70 s compacting;
                                   # H1 of 4096 points 491 against 506 ms (rare syncs win more on shared GPUs, where syncs wait)
WHOLE_PRODUCT = 1 << 32            # dense reduction: the product of a round is taken whole up to B n K^2,
                                   # restricted to the columns that change above

# Radius graph (`sparse.radius_graph`); the grid bounds also choose the grid of the sparse Rips builder (`sparse_rips_graph`)
RADIUS_BLOCK = 1 << 28             # entries of the (rows, columns) block of candidate squared distances (1 GB of float32)
RADIUS_GRID_MAX_DIM = 5            # a grid of cells over at most this many coordinates (principal ones above; 3^d neighbouring cells: 243 at d = 5)
RADIUS_PRINCIPAL = False           # above RADIUS_GRID_MAX_DIM dimensions, a grid over principal coordinates: off until its
                                   # guard has a cost model with d in it (a grid candidate gathers 2 d coordinates at random,
                                   # a pair of the blocks is part of a matrix product), measured on embeddings of real models
RADIUS_PCA_SAMPLE = 1 << 14         # points from which the principal directions of a wide cloud are taken (the grid is exact for any directions)
RADIUS_GRID_MIN_POINTS = 1 << 16   # and from this many points; idle H100, Gaussian points in 4-D: 50K 29 against 21 ms
                                   # with blocks, 200K 30 against 302 ms, 1M 35 ms against 7.8 s; 5-D 200K 90 against 309 ms

# Sparse Rips filtration (`sparse_rips.sparse_rips_graph`)
SPARSE_RATIO = 1.25                # points of one round are farther than (covering radius) / ratio from the others: radii up to
                                   # this factor above those of the farthest-point order (ratio^d times more edges), fewer rounds
SPARSE_BATCH = 4096                # farthest points considered per round
SPARSE_BLOCK = 1 << 27             # numbers of a block of differences (new points, points in reach, coordinates)

# Clique H1 (`clique.h1_pairs`)
CLIQUE_SEGMENT = 1 << 15           # generators per segment of `clique._deaths_alive`. A segment costs a fixed number of
                                   # operations and bounds the vectors of its reduction: 2048 was 3 to 7 times slower on graphs
                                   # of one scale (200K points in 4-D: 1.08 s, 0.21 s here), one segment for everything took
                                   # 4.9 GB on a top-64 attention graph where this takes 0.9 GB (sweep of 2026-11-20 over
                                   # radius graphs, clusters, attention graphs and sparse Rips filtrations)
CLIQUE_ALIVE = None                # the deaths by `clique._deaths_alive` (rows of coordinates modulo the dead classes) instead of
                                   # `clique._deaths_packed` (all births as coordinates, packed bits): None: above
                                   # CLIQUE_ALIVE_MIN_GENERATORS generators in the call; True / False: always / never. Same pairs
CLIQUE_ALIVE_MIN_GENERATORS = 1 << 13  # a step of the rows costs about 15 to 25 ms more than packed bits whatever the size (the
                                   # cutoff benchmark of 2026-11-21 was 14 to 26 ms slower on every small cell with rows only).
                                   # 22 graphs on a free H100 (radius graphs in 4, 10 and 50 dimensions, sparse Rips filtrations
                                   # of tori and circles): packed bits are faster in all 17 with at most 8,003 generators (with up
                                   # to 79,737 births), rows in all 5 with 11,469 and more (a torus of 40,000 points: 0.12
                                   # against 1.1 s)

# H1 (`h1.rips_h1_pairs`)
NEAREST = 16                       # vertices of the nearest-neighbour tests (births, first test of witnesses)
ONE_SEGMENT = 1 << 25              # table entries up to which the ranks are not split into segments
EXTEND = 16                        # after the last birth, the next segment adds 1 / EXTEND of the ranks so far
                                   # and doubles (12288 points: 16.0 -> 12.2 s against adding one half)
H1_TABLE_BLOCK = (1 << 27, 1 << 25)  # entries of a block of the (edge, vertex) table; CUDA 8192 points
                                   # 12 -> 7 s, the CPU is slower with large blocks (716 -> 781 ms)
H1_ALIVE = None                    # labels and pairing of the dense H1 kernel by `_f2.Alive` (rows of coordinates modulo the dead
                                   # classes, the algebra of the clique kernel) instead of packed bits: None: from
                                   # H1_ALIVE_MIN_BIRTHS births in a cloud on; True: always; False: packed bits wherever
                                   # they fit (`_f2.packed_fits`; forced, an attention head took 38 GB). Same pairs
H1_ALIVE_MIN_BIRTHS = 1 << 13      # guarded, H100 (bench_sparse_rips.py, 2b167a1), packed bits against rows: below, a step of the
                                   # rows costs more than it saves (256 x 64 points 13 against 35 ms, 2048 Gaussian points, 4,278
                                   # births, 95 against 102 ms, a sphere of 8192 points 108 against 164 ms); above, the rows win
                                   # (4096 Gaussian points, 9,762 births, 491 against 443 ms; attention heads of 4096 tokens with
                                   # 19K to 192K births 1.6 / 8.8 / 8.9 / 58.3 s against 1.3 / 1.1 / 7.5 / 13.7 s, half the memory)
H1_SEARCH_MIN = 1 << 22            # label words from which only the rows the generators reach are formed
LABEL_BLOCK = 1 << 27              # words of a block of label rows (H1 and H2)
H1_GENERATOR_WORDS = 1 << 26       # words of the generator vectors that enter the reduction at once (memory
                                   # on long tied maps: one head of Qwen2.5-7B at 4096 tokens asked for 17.6 GB)

# H2 (`h2.rips_h2_pairs`)
NEAR = 4                           # vertices of the first test of a tetrahedron
APEX = 8                           # vertices of a lune tried first as its apex
FOREST_CHECK = 4                   # passes of the forest propagation between host checks
COMPRESS = 512                     # critical triangles from which compression is used (the pass costs 5-9 ms)
H2_STOP_MIN = 1 << 26              # entries of the (rank, vertex) tables (B m n) from which H2 stops early: about 512 points
                                   # of one cloud. On a free H100, the clouds of bench_kernels.py, whole -> early: Gaussian 16-D
                                   # 512 points 0.40 s and 3.2 GB -> 0.24 s and 1.6 GB, 1,024 points 7.4 s and 65.9 GB -> 2.2 s
                                   # and 8.8 GB; the square 1,024 points 7.7 -> 0.4 GB at equal time; the sphere 1,024 points
                                   # 5.7 -> 4.2 s. Faster or equal in 8 of 9 cells; the sphere of 768 points is slower (1.9 ->
                                   # 2.9 s): its long class dies late, the limit doubles several times and each time the kernel
                                   # runs again. A rule by free memory instead was tried and lost the gains at 512 and 768 points
H2_STOP_AHEAD = 4                  # the first limit is the last birth plus one part in this many of it; it doubles while a
                                   # class has not died
H2_PIECE = (1 << 26, 1 << 24)      # entries of the lune graphs of one piece; CUDA sphere 256 points 50 -> 41 ms
H2_SEARCH_MIN = 1 << 23            # label words from which only the rows the relations reach are formed
H2_LABEL_BLOCKS = (4, 32)          # blocks of label rows: CUDA about 50 passes against 190 with 32 blocks
H2_LABEL_LEAST = (1 << 22, 1 << 12)  # words of the smallest block of labels (a small table is one block on CUDA)

# Vectors over F2 as packed bits or rows of any length (`_f2.packed_fits`)
PACKED_MAX_BYTES = 1 << 30         # packed bits up to this many bytes of vectors held at once, rows of sorted coordinates of any
                                   # length above (`_f2.Rows`, `_f2.Alive`, `_f2.reduce_rows`). A bound on memory, not a speed
                                   # switch (the speed rules are H1_ALIVE_MIN_BIRTHS, CLIQUE_ALIVE_MIN_GENERATORS and the
                                   # compiled kernels). Below the speed rules the packed vectors of the benchmark cells take at
                                   # most 83 MB (2026-12-08). The middle degree of volumes without the compiled kernels: packed
                                   # bits are about twice as fast as rows where both run (noise 64^3, 48k columns: 106 against
                                   # 261 ms; two noise volumes of 96^3, 326k columns: 324 against 563 ms; free H100, 2026-11-26)
                                   # but take the square of the critical cells (1.2 against 0.1 GB; 27.6 against 0.6 GB).
                                   # Until 2026-12-08 a quarter of the free memory with lists of coordinates above, for H1

# Compiled CUDA kernels (`_compiled`, fatbins built by scripts/build_kernels.py)
COMPILED = True                    # False: the tensor kernels only
COMPILED_MAX_EDGES = 4096          # graphs of at most this many edges go to the compiled Kruskal (one thread per graph, about 3
                                   # microseconds per edge on a shared H100, 2026-11-26: two rough 1,024^2 images, 400k edges
                                   # each, took 2.8 s against 0.28 s); provisional, to be set by benchmarks/bench_compiled.py

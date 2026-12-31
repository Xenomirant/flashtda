'''
Vectors over F2 as packed bits (JAX) and their left-to-right reduction with static shapes.
A vector of F2^K is stored in uint32 words, coordinate k is bit k % 32 of word k // 32.
'''
import jax
import jax.numpy as jnp

from . import _tuning

i32 = jnp.int32


def prefix(mask):
    '''Prefix sums of `mask` over bytes of 8 entries, for `select`: the bytes, their numbers of True
    entries and the running totals (the last total is the number of True entries).'''
    assert mask.size < 2 ** 31
    words = jnp.packbits(mask.reshape(-1), bitorder="little")
    ones = jax.lax.population_count(words).astype(i32)
    return words, ones, jnp.cumsum(ones)


def select(words, ones, total, g):
    '''Flat indices of the True entries number g (an int32 array) of the mask given by `prefix`,
    0 where g is beyond their number. Costs a binary search per entry of g.'''
    j = jnp.minimum(jnp.searchsorted(total, g, side="right").astype(i32), words.size - 1)     # byte of the g-th entry
    skip = g - (total[j] - ones[j])                                # True entries of this byte before the g-th entry
    # bit of the g-th entry: the number of prefixes of the byte with at most `skip` set bits
    prefixes = jax.lax.population_count(words[j][..., None] & jnp.asarray([1, 3, 7, 15, 31, 63, 127, 255], jnp.uint8))
    bit = jnp.sum(prefixes.astype(i32) <= skip[..., None], axis=-1).astype(i32)
    return jnp.where(g < total[-1], 8 * j + bit, 0)


def nonzero(mask, size: int):
    '''
    Flat indices of the first `size` True entries of `mask` in increasing order (0 on the padding)
    and the number of True entries. Same as `jnp.nonzero(mask.reshape(-1), size=size, fill_value=0)`
    with a prefix sum over bytes of 8 entries instead of single entries, several times faster
    for a large mask. The cost has a binary search per entry of the result, so a large `size`
    for few True entries is slow: then take `prefix` once and `select` in pieces.
    '''
    words, ones, total = prefix(mask)
    return select(words, ones, total, jnp.arange(size, dtype=i32)), total[-1]


def lows(v):
    '''Highest set coordinate of every row of a (G, W) uint32 array of packed bits, -1 for a zero row.'''
    top = 32 * jnp.arange(v.shape[1], dtype=i32) + 31 - jax.lax.clz(v).astype(i32)
    return jnp.max(jnp.where(v != 0, top, -1), axis=1)


def rounds(vecs, low, max_pairs: int, stop: int):
    '''
    Rounds of the left-to-right reduction with pivot = highest set coordinate: every column whose
    pivot is shared with an earlier column gets the earliest such column added. Runs until there
    are no collisions or at most `stop` nonzero columns. Returns the columns and their pivots.
    '''
    size = vecs.shape[0]
    cols = jnp.arange(size, dtype=i32)

    def step(state):
        vecs, low = state[:2]
        # zero columns write nothing (dropped) and read an extra slot. Masked writes are dropped, never
        # sent to one spare place: thousands of writes to one address cost 70 times more on a GPU
        slot = jnp.where(low >= 0, low, max_pairs)
        src = jnp.full(max_pairs + 1, size, i32).at[jnp.where(low >= 0, low, max_pairs + 1)].min(cols, mode="drop")[slot]
        hit = (low >= 0) & (src != cols)
        vecs = vecs ^ jnp.where(hit[:, None], vecs[src], jnp.uint32(0))
        return vecs, lows(vecs), jnp.any(hit)

    def busy(state):
        return state[2] & (jnp.sum(state[1] >= 0) > stop)

    return jax.lax.while_loop(busy, step, (vecs, low, jnp.array(True)))[:2]


def reduce(vecs, rank, max_pairs: int):
    '''
    Left-to-right reduction of the columns `vecs` (G, W) with the highest set coordinate as the
    pivot, coordinates 0..max_pairs - 1. Most columns turn into zero after a few rounds and at
    most max_pairs remain. Shapes are static, so the rounds run on arrays of decreasing sizes:
    when at most a quarter of the columns is nonzero, these columns move to arrays of a quarter
    of the size (the order of the columns is kept).

    Args:
    rank: (G,) positive integer attached to every column

    Returns the (max_pairs,) array of the ranks of the columns with the pivots 0..max_pairs - 1,
    0 where there is no such column.

    On a GPU, while the bit table (G, max_pairs) has at most `_tuning.DENSE_MAX_SIZE` entries,
    `reduce_dense` is used: its rounds do not grow with the longest chain of additions (4-16
    rounds where these take up to 438, a noisy sphere of 4096 points).
    '''
    if jax.default_backend() != "cpu" and vecs.shape[0] * max_pairs <= _tuning.DENSE_MAX_SIZE:
        return reduce_dense(vecs, rank, max_pairs)
    low = lows(vecs)
    while True:                                                    # unrolled when traced
        small = vecs.shape[0] // 4
        last = small < max_pairs
        vecs, low = rounds(vecs, low, max_pairs, -1 if last else small)
        if last:
            break
        keep, left = nonzero(low >= 0, small)
        alive = jnp.arange(small) < left
        vecs, low, rank = jnp.where(alive[:, None], vecs[keep], jnp.uint32(0)), jnp.where(alive, low[keep], -1), rank[keep]
    return jnp.zeros(max_pairs, rank.dtype).at[jnp.where(low >= 0, low, max_pairs)].set(rank, mode="drop")


def reduce_dense(vecs, rank, max_pairs: int):
    '''
    The reduction of `reduce` (same arguments and result) in few rounds on a (G, max_pairs) table of
    bits: in every round each column gets added, for every coordinate that is the pivot of an
    earlier column, the earliest such column, all in the state at the start of the round, as a
    product of 0/1 matrices modulo 2 (Lemma 9 of notes/correctness.pdf). The rounds stop when the
    pivots are distinct, which makes them the pivots of the left-to-right reduction. The operands
    are 0 and 1, exact in bfloat16, and the sums are accumulated in float32, exact below 2^24:
    a round costs 2.9 ms against 21 ms with float32 operands at full precision (20000 x 3000
    bits, H100), with the same result. The rounds are few on H1 generators (at most 16 in the
    PyTorch measurements) but not in general: a random dense table of bits takes hundreds.
    '''
    G = vecs.shape[0]
    k = jnp.arange(max_pairs, dtype=i32)
    j = jnp.arange(G, dtype=i32)
    M = ((vecs[:, k // 32] >> (k % 32).astype(jnp.uint32)) & 1).astype(bool)

    def owners(M):
        low = jnp.max(jnp.where(M, k, -1), axis=1)
        return low, jnp.full(max_pairs, G, i32).at[jnp.where(low >= 0, low, max_pairs)].min(j, mode="drop")

    def busy(state):
        M = state
        low, owner = owners(M)
        return jnp.any((low >= 0) & (owner[jnp.maximum(low, 0)] < j))      # a pivot owned by an earlier column

    def round_(M):
        low, owner = owners(M)
        add = M & (owner[None, :] < j[:, None])                    # coordinates owned by an earlier column
        rows = M[jnp.minimum(owner, G - 1)] & (owner < G)[:, None]
        product = jnp.matmul(add.astype(jnp.bfloat16), rows.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        return M ^ (jnp.mod(product, 2.0) == 1.0)

    M = jax.lax.while_loop(busy, round_, M)
    low, owner = owners(M)
    return jnp.where(owner < G, rank[jnp.minimum(owner, G - 1)], 0).astype(rank.dtype)


def reduce_blocks(column, count, size: int, width: int, max_pairs: int, stop):
    '''
    The reduction of `reduce` (same result) on columns formed `size` at a time, in order: `column(start)`
    gives the columns start..start + size - 1 as (size, width) packed bits, zero beyond `count`, and
    their ranks. A block is reduced against the columns that own a pivot so far (a table of max_pairs
    columns) and within itself: in every round a column whose pivot is owned gets the owner added, and
    otherwise, when an earlier column of the block shares its pivot, the earliest such column. Every
    addition is of an earlier column, so the pivots are those of the left-to-right reduction. As in
    `reduce`, the rounds move to arrays of a quarter of the size when at most a quarter of the columns
    is nonzero. The blocks stop at `count` or when `stop` pivots are owned (no later column can own
    one). Memory: the table and one block, not all the columns (the relations of a Gaussian cloud of
    1,024 points in H2: 51 million columns, 26 GB).
    '''
    def rounds_(vecs, low, table, owner, stop_at):
        cols = jnp.arange(vecs.shape[0], dtype=i32)

        def step(state):
            vecs, low = state[:2]
            slot = jnp.where(low >= 0, low, max_pairs)
            mine = (low >= 0) & (owner[slot] > 0)
            src = jnp.full(max_pairs + 1, vecs.shape[0], i32).at[jnp.where((low >= 0) & ~mine, low, max_pairs + 1)].min(cols, mode="drop")[slot]
            hit = (low >= 0) & ~mine & (src != cols)
            add = jnp.where(mine[:, None], table[slot], jnp.where(hit[:, None], vecs[jnp.minimum(src, vecs.shape[0] - 1)], jnp.uint32(0)))
            vecs = vecs ^ add
            return vecs, lows(vecs), jnp.any(mine | hit)

        return jax.lax.while_loop(lambda state: state[2] & (jnp.sum(state[1] >= 0) > stop_at), step, (vecs, low, jnp.array(True)))[:2]

    def block(state):
        start, table, owner, owned = state
        vecs, rank = column(start)
        low = lows(vecs)
        while True:                                                # unrolled when traced, as in `reduce`
            small = vecs.shape[0] // 4
            last = small < max_pairs
            vecs, low = rounds_(vecs, low, table, owner, -1 if last else small)
            if last:
                break
            keep, left = nonzero(low >= 0, small)
            alive = jnp.arange(small) < left
            vecs, low, rank = jnp.where(alive[:, None], vecs[keep], jnp.uint32(0)), jnp.where(alive, low[keep], -1), rank[keep]
        at = jnp.where(low >= 0, low, max_pairs + 1)                # the pivots are distinct now
        return (start + size, table.at[at].set(vecs, mode="drop"), owner.at[at].set(rank, mode="drop"),
                owned + jnp.sum(low >= 0, dtype=i32))

    state = (jnp.zeros((), i32), jnp.zeros((max_pairs + 1, width), jnp.uint32), jnp.zeros(max_pairs + 1, i32), jnp.zeros((), i32))
    return jax.lax.while_loop(lambda state: (state[0] < count) & (state[3] < stop), block, state)[2][:max_pairs]


# Vectors as short lists of coordinates (as in the PyTorch backend, `flashtda.torch._f2.vectors`):
# labels and generators have few set coordinates, so packed bits are mostly zeros when the births
# are many. A list is an int32 row of distinct coordinates in decreasing order, padded with -1.

def list_add(a, b):
    '''Sum over F2 of lists (N, C): (N, C) sum and (N,) flag where it has more than C coordinates (cut).'''
    C = a.shape[1]
    x = -jnp.sort(-jnp.concatenate((a, b), axis=1), axis=1)       # decreasing, padding last
    twice = (x[:, 1:] == x[:, :-1]) & (x[:, 1:] >= 0)
    gone = jnp.pad(twice, ((0, 0), (1, 0))) | jnp.pad(twice, ((0, 0), (0, 1)))
    x = -jnp.sort(-jnp.where(gone, -1, x), axis=1)
    return x[:, :C], x[:, C] >= 0


def list_units(k, ok, width: int):
    '''Lists of the unit vectors of coordinates k (zero where ok is False).'''
    return jnp.full((k.shape[0], width), -1, i32).at[:, 0].set(jnp.where(ok, k, -1).astype(i32))


def _list_rounds(vecs, over, max_pairs: int, stop: int):
    '''`rounds` on lists: until no collision or at most `stop` nonzero columns; returns the columns
    and the overflow flag.'''
    size = vecs.shape[0]
    cols = jnp.arange(size, dtype=i32)

    def step(state):
        vecs, over = state[0], state[2]
        low = vecs[:, 0]
        slot = jnp.where(low >= 0, low, max_pairs)
        src = jnp.full(max_pairs + 1, size, i32).at[jnp.where(low >= 0, low, max_pairs + 1)].min(cols, mode="drop")[slot]
        hit = (low >= 0) & (src != cols)
        added, cut = list_add(vecs, vecs[jnp.minimum(src, size - 1)])
        return jnp.where(hit[:, None], added, vecs), jnp.any(hit), over | jnp.any(cut & hit)

    def busy(state):
        return state[1] & (jnp.sum(state[0][:, 0] >= 0) > stop)

    vecs, _, over = jax.lax.while_loop(busy, step, (vecs, jnp.array(True), over))
    return vecs, over


def reduce_lists(vecs, rank, max_pairs: int):
    '''`reduce` (same result, same compaction to a quarter) on columns given as lists; returns the
    ranks of the owners and an overflow flag (a sum had more coordinates than the lists hold: the
    result is then not valid and the caller repeats with wider lists).'''
    over = jnp.array(False)
    while True:                                                    # unrolled when traced
        small = vecs.shape[0] // 4
        last = small < max_pairs
        vecs, over = _list_rounds(vecs, over, max_pairs, -1 if last else small)
        if last:
            break
        keep, left = nonzero(vecs[:, 0] >= 0, small)
        alive = jnp.arange(small) < left
        vecs, rank = jnp.where(alive[:, None], vecs[keep], -1), rank[keep]
    low = vecs[:, 0]
    return jnp.zeros(max_pairs, rank.dtype).at[jnp.where(low >= 0, low, max_pairs)].set(rank, mode="drop"), over


def list_width(K: int, count: int, width: int | None = None):
    '''
    None (packed bits) or the width of lists for `count` vectors of F2^K held at once, for the
    eager wrappers: packed bits, which are faster, unless they take more than
    `_tuning.PACKED_MAX_BYTES` (by default a quarter of the free memory of the device, 8 GB on the
    CPU); then lists of `width` coordinates (first `_tuning.LIST_WIDTH`) if those take
    `_tuning.LIST_GAIN` times less. After an overflow the caller asks again with 4 times the width.
    '''
    width = width or _tuning.LIST_WIDTH
    words = (K + 31) // 32
    budget = _tuning.PACKED_MAX_BYTES
    if budget is None:
        stats = jax.devices()[0].memory_stats() or {}
        budget = (stats["bytes_limit"] - stats["bytes_in_use"]) // 4 if "bytes_limit" in stats else 8 << 30
    if 4 * words * count > budget and _tuning.LIST_GAIN * width <= words:
        return width
    return None

'''
Vectors over F2 as packed bits (PyTorch) and their left-to-right reduction.

A vector of F2^K is stored in int64 words of 53 bits each (24 on MPS), coordinate k is bit
k % bits of word k // bits. Addition is a xor of words. Such a word converts to float64
(float32 on MPS) exactly, so `frexp` gives its highest bit.
'''
import torch

from . import _compiled, _tuning


def word_bits(device: torch.device):
    '''Bits used per int64 word on the device.'''
    return 24 if device.type == "mps" else 53                      # MPS has no float64


def unit(k: torch.Tensor, bits: int):
    '''Word index and word value of the unit vectors of the coordinates k.'''
    return k // bits, torch.ones_like(k) << (k % bits)


def lows(v: torch.Tensor, bits: int):
    '''Highest set coordinate of every row of a (G, W) tensor of packed bits, -1 for a zero row.'''
    e = torch.frexp(v.double() if bits > 24 else v.float())[1]     # 1 + highest bit of a word, 0 for an empty word
    return ((e > 0) * (e + bits * torch.arange(v.shape[1], device=v.device))).amax(dim=1) - 1


def reduce(vecs: torch.Tensor, cloud: torch.Tensor, B: int, K: int, bits: int):
    '''
    Left-to-right reduction of the columns `vecs` (G, W), in place, with the highest set
    coordinate as the pivot. In every round each column whose pivot is shared with an earlier
    column of its cloud gets the earliest such column added.

    Args:
    cloud: (G,) cloud of every column, columns of different clouds never meet
    B, K: number of clouds and of coordinates per cloud

    Returns the (B * K,) tensor `owner`: owner[cloud * K + k] is the column with pivot k in
    that cloud, G if there is none.

    A round is about fifteen small operations and the number of rounds is the longest chain of
    additions of a column (up to 438 at 4096 points). On CUDA `reduce_dense` is used while its
    table has at most `_tuning.DENSE_MAX_SIZE` entries: up to there it is faster on an idle H100 (one
    cloud of 1024 points 35 -> 4.5 ms, 2048 Gaussian points 42 -> 24 ms), above it the rounds
    are (4096 Gaussian points: 76 ms against 220 ms).
    '''
    G, dev = vecs.shape[0], vecs.device
    # The rounds below as two kernels each, when the compiled kernels are there. Idle H100, 2026-11-30: ahead of the dense
    # table in all 19 cases tried (H1 and H2 of Gaussian and circle clouds of 64 to 2,048 points, 3-35 %; sixteen rough
    # 32^3 volumes 11.9 -> 0.9 ms for the reduction), so they come first.
    if G and vecs.is_contiguous() and _compiled.available(dev):
        return _compiled.reduce(vecs, cloud, B, K, bits)
    if dev.type == "cuda" and G and B * max(int(torch.bincount(cloud, minlength=B).max()), K) * K <= _tuning.DENSE_MAX_SIZE:
        return reduce_dense(vecs, cloud, B, K, bits)
    if dev.type == "cuda" and G and G * vecs.shape[1] <= _tuning.ROUNDS_TABLE:
        return reduce_synced_rarely(vecs, cloud, B, K, bits)
    return reduce_compacting(vecs, cloud, B, K, bits)


def reduce_compacting(vecs: torch.Tensor, cloud: torch.Tensor, B: int, K: int, bits: int):
    '''The rounds of `reduce` on the colliding columns only, compacted in every round (two host
    synchronisations per round): the work follows the collisions, which wins on the CPU and for
    large tables on CUDA.'''
    G, dev = vecs.shape[0], vecs.device
    low = lows(vecs, bits)
    key = torch.where(low >= 0, cloud * K + low, low)             # pivot of a column as cloud * K + k, -1 for a zero column
    owner = torch.full((B * K,), G, dtype=torch.long, device=dev)  # earliest column of every pivot
    idx = torch.nonzero(low >= 0)[:, 0]                            # columns whose pivot is new in this round
    new = key[idx]
    while True:
        old = owner.clone()
        owner.scatter_reduce_(0, new, idx, reduce="amin")
        # colliding columns: new pivots that are not the earliest, and owners replaced by an earlier column
        idx = torch.cat((idx[owner[new] != idx], old[(owner < old) & (old < G)]))
        if idx.numel() == 0:
            return owner
        k = key[idx]
        v = vecs[idx] ^ vecs[owner[k]]
        low = lows(v, bits)
        new = k - k % K + low
        vecs[idx], key[idx] = v, torch.where(low >= 0, new, low)
        keep = torch.nonzero(low >= 0)[:, 0]
        idx, new = idx[keep], new[keep]


def reduce_dense(vecs: torch.Tensor, cloud: torch.Tensor, B: int, K: int, bits: int):
    '''
    The reduction of `reduce` with the same arguments and result, in few rounds, on a
    (B, columns, K) table of single bits. In every round each column gets added, for every
    set coordinate that is the pivot of an earlier column of its cloud, the earliest such
    column, all in the state at the start of the round: a product of 0/1 matrices modulo 2.
    Only earlier columns are added, and at the end no column has a coordinate owned by an
    earlier one, so the pivots are distinct and are those of the left-to-right reduction
    (Lemma 9 of notes/correctness.pdf). The columns added were themselves cleared in the
    rounds before, which makes the rounds few (16 at most in all segments of a cloud of up to
    4096 points). The table and the product are more work than `reduce` does, so the CPU and
    large problems keep `reduce`.
    '''
    G, dev = vecs.shape[0], vecs.device
    order = torch.argsort(cloud, stable=True)                      # the order of the columns within a cloud is kept
    start = torch.searchsorted(cloud[order], torch.arange(B, device=dev))
    pos = torch.empty_like(order)
    pos[order] = torch.arange(G, device=dev) - start[cloud[order]]
    n = int(pos.max()) + 1                                         # most columns of a cloud
    k = torch.arange(vecs.shape[1] * bits, device=dev)
    P = torch.zeros((B, n, k.shape[0]), dtype=torch.bool, device=dev)
    piece = max(1, _tuning.CHUNK // k.shape[0])                    # columns per piece of the wider temporaries
    for i in range(0, G, piece):
        P[cloud[i:i + piece], pos[i:i + piece]] = (vecs[i:i + piece, k // bits] >> (k % bits) & 1).bool()
    full, P, k, j = P, P[:, :, :K], (k[:K] + 1).int(), torch.arange(n, device=dev)
    while True:
        low = (P * k).amax(dim=2).long() - 1                       # -1 for a zero column
        # zero columns write the neutral n at a spread place (one shared place is slow on a GPU)
        owner = torch.full((B, K + 1), n, device=dev).scatter_reduce(1, torch.where(low >= 0, low, j % max(K, 1)), torch.where(low >= 0, j, n).expand(B, n), reduce="amin")[:, :K]
        # Distinct pivots are the pivots of the left-to-right reduction (proof of Lemma 9), so
        # the rounds stop there; the coordinates below the pivots need not be cleared
        if not bool(((low >= 0) & (owner.gather(1, low.clamp(min=0)) < j)).any()):
            break
        add = P & (owner[:, None, :] < j[:, None])                 # coordinates owned by an earlier column
        if B * n * K * K <= _tuning.WHOLE_PRODUCT:                 # a small product, taken whole
            if not add.any():
                break
            rows = torch.gather(P, 1, owner.clamp(max=n - 1)[:, :, None].expand(B, K, K)) & (owner < n)[:, :, None]
            P ^= (add.float() @ rows.float()) % 2 == 1
            continue
        # Few columns change and few coordinates are used, so the product is taken on these
        # (up to the largest number in a cloud; the other places are zero in `add`)
        change, used = add.any(dim=2), add.any(dim=1)
        nc, nu = int(change.sum(dim=1).max()), int(used.sum(dim=1).max())
        if nc == 0:
            break
        c = torch.sort(change, dim=1, descending=True, stable=True).indices[:, :nc, None].expand(B, nc, K)
        u = torch.sort(used, dim=1, descending=True, stable=True).indices[:, :nu]
        rows = P.gather(1, owner.gather(1, u).clamp(max=n - 1)[:, :, None].expand(B, nu, K)).float()
        add = add.gather(1, c).gather(2, u[:, None, :].expand(B, nc, nu)).float()
        P.scatter_(1, c, P.gather(1, c) ^ ((add @ rows) % 2 == 1))
    for i in range(0, G, piece):
        vecs[i:i + piece] = (full[cloud[i:i + piece], pos[i:i + piece]].view(-1, vecs.shape[1], bits) * (1 << torch.arange(bits, device=dev))).sum(dim=2)
    column = torch.full((B, n + 1), G, device=dev)
    column[cloud, pos] = torch.arange(G, device=dev)
    return torch.gather(column, 1, owner).flatten()


def reduce_synced_rarely(vecs: torch.Tensor, cloud: torch.Tensor, B: int, K: int, bits: int):
    '''
    The rounds of `reduce` (same arguments and result) on all live columns with fixed shapes, as
    in the JAX backend: no host synchronisation inside a round, one every `_tuning.ROUNDS_CHECK`
    rounds, where the rounds stop when no column changed and the columns are compacted when at
    most half of them are still nonzero (the order of the columns is kept, so every column still
    gets the earliest column with its pivot added). The compacting rounds sync twice per round: 540
    rounds at 4096 Gaussian points took 2.7 of 4.3 s on a shared H100, where syncs wait. Every round
    here passes over all live columns, so it is used for small tables only (`_tuning.ROUNDS_TABLE`):
    on a clique table of 130K births it took 9.0 s against 0.70 s compacting on an idle H100.
    '''
    G, dev = vecs.shape[0], vecs.device
    idx = torch.arange(G, device=dev)                              # column of every working row
    w, base = vecs.clone(), cloud * K
    low = lows(w, bits)
    key = torch.where(low >= 0, base + low, -1)
    while True:
        for _ in range(_tuning.ROUNDS_CHECK):
            pos = torch.arange(w.shape[0], device=dev)
            # earliest row of every pivot; zero rows write the neutral value at a spread place
            owner = torch.full((B * K,), w.shape[0], dtype=torch.long, device=dev).scatter_reduce(
                0, torch.where(key >= 0, key, pos % (B * K)), torch.where(key >= 0, pos, w.shape[0]), "amin")
            src = owner[key.clamp(min=0)]
            hit = (key >= 0) & (src != pos)
            w ^= torch.where(hit[:, None], w[src.clamp(max=w.shape[0] - 1)], 0)
            low = lows(w, bits)
            key = torch.where(low >= 0, base + low, -1)
        if not bool(hit.any()):
            break
        live = key >= 0
        if 2 * int(live.sum()) <= w.shape[0]:                      # compact, keeping the order
            vecs[idx[~live]] = 0
            w, base, key, idx = w[live], base[live], key[live], idx[live]
    vecs[idx] = w
    owner = torch.full((B * K,), G, dtype=torch.long, device=dev)
    live = key >= 0
    owner[key[live]] = idx[live]                                   # the pivots are distinct now
    return owner


class Packed:
    '''Vectors of F2^K as packed bits, for the label tables and generators of the kernels.'''

    def __init__(self, K: int, device: torch.device):
        self.bits, self.device = word_bits(device), device
        self.width = max(1, (K + self.bits - 1) // self.bits)

    def zeros(self, n: int):
        return torch.zeros((n, self.width), dtype=torch.long, device=self.device)

    def units(self, k: torch.Tensor):
        out = self.zeros(k.shape[0])
        out[torch.arange(k.shape[0], device=self.device), k // self.bits] = 1 << (k % self.bits)
        return out

    def add(self, a: torch.Tensor, b: torch.Tensor):
        return a ^ b

    def reduce(self, vecs: torch.Tensor, cloud: torch.Tensor, B: int, K: int):
        return reduce(vecs, cloud, B, K, self.bits)


class Rows:
    '''
    Vectors of F2^K as rows of sorted coordinates of any length, in one buffer that grows by
    doubling; rows are only appended. Row 0 is the zero vector. `epoch` is a number attached to
    every row by its user (when it was last brought up to date).
    '''

    def __init__(self, device: torch.device):
        self.start = torch.zeros(1024, dtype=torch.long, device=device)
        self.count = torch.zeros(1024, dtype=torch.long, device=device)
        self.epoch = torch.zeros(1024, dtype=torch.long, device=device)
        self.coords = torch.zeros(4096, dtype=torch.long, device=device)
        self.rows, self.used = 1, 0

    @staticmethod
    def _room(t: torch.Tensor, size: int):
        if size <= t.shape[0]:
            return t
        return torch.cat((t, torch.zeros(max(size, 2 * t.shape[0]) - t.shape[0], dtype=t.dtype, device=t.device)))

    def append(self, count: torch.Tensor, coords: torch.Tensor, epoch: int):
        '''Appends rows given by their numbers of coordinates (m,) and their coordinates in a row; returns their indices (m,).'''
        m, e = count.shape[0], coords.shape[0]
        self.start, self.count, self.epoch = (self._room(t, self.rows + m) for t in (self.start, self.count, self.epoch))
        self.coords = self._room(self.coords, self.used + e)
        self.start[self.rows:self.rows + m] = self.used + torch.cumsum(count, 0) - count
        self.count[self.rows:self.rows + m] = count
        self.epoch[self.rows:self.rows + m] = epoch
        self.coords[self.used:self.used + e] = coords
        self.rows, self.used = self.rows + m, self.used + e
        return torch.arange(self.rows - m, self.rows, device=count.device)

    def gather(self, ids: torch.Tensor):
        '''The entries of the rows `ids` (m,): for every entry the place of its row in `ids` and its coordinate, row after row.'''
        count = self.count[ids]
        seg = torch.repeat_interleave(torch.arange(ids.shape[0], device=ids.device), count)
        within = torch.arange(seg.shape[0], device=ids.device) - (torch.cumsum(count, 0) - count)[seg]
        return seg, self.coords[self.start[ids][seg] + within]

    def last(self, ids: torch.Tensor):
        '''The largest coordinate of the rows `ids`, -1 for the zero vector.'''
        count = self.count[ids]
        return torch.where(count > 0, self.coords[(self.start[ids] + count - 1).clamp(min=0)], -1)


def xor_rows(m: int, K: int, parts):
    '''
    Sums over F2 of m vectors of F2^K given by entries: `parts` is a list of (row, coordinate) pairs
    of tensors, and row i of the result is the sum of all entries with row i (an entry present an
    even number of times cancels). One sort of the entries. Returns the numbers of coordinates (m,)
    and the coordinates, row after row, sorted: the arguments of `Rows.append`.
    '''
    key = torch.sort(torch.cat([row for row, _ in parts]) * K + torch.cat([coord for _, coord in parts])).values
    if key.numel() == 0:
        return torch.zeros(m, dtype=torch.long, device=key.device), key
    first = torch.ones_like(key, dtype=torch.bool)
    first[1:] = key[1:] != key[:-1]
    run = torch.cumsum(first, 0) - 1
    key = key[first & (torch.bincount(run) % 2 == 1)[run]]         # one entry of every run of odd length
    return torch.bincount(key // K, minlength=m), key % K


def reduce_rows(column: torch.Tensor, coordinate: torch.Tensor, cloud: torch.Tensor, B: int, K: int, columns: bool = False):
    '''
    The rounds of `reduce_compacting` (same result) for a sparse matrix given by its entries (column, coordinate), on
    rows of any length (`Rows`): the pivot of a column is its largest coordinate, and a round adds to every column
    whose pivot an earlier column of its cloud has the earliest such column, by one sort of the entries of both
    (`xor_rows`). Memory follows the entries: lists of one width for every column (removed 2026-12-08) needed a sort
    of 28.9 GB on the Morse matrix of 192^3 voxels of noise, which fills in few columns. Returns owner (B * K,); with
    `columns` also the reduced columns as entries (column, coordinate).
    '''
    G, dev = cloud.shape[0], cloud.device
    rows = Rows(dev)
    at = rows.append(*xor_rows(G, K, [(column, coordinate)]), 0)   # the row of every column
    owner = torch.full((B * K,), G, dtype=torch.long, device=dev)
    low = rows.last(at)
    idx = torch.nonzero(low >= 0)[:, 0]
    new = cloud[idx] * K + low[idx]
    while True:
        old = owner.clone()
        owner.scatter_reduce_(0, new, idx, reduce="amin")
        idx = torch.cat((idx[owner[new] != idx], old[(owner < old) & (old < G)]))
        if idx.numel() == 0:
            return (owner, *rows.gather(at)) if columns else owner
        k = cloud[idx] * K + rows.last(at[idx])
        parts = [rows.gather(at[idx]), rows.gather(at[owner[k]])]
        at[idx] = rows.append(*xor_rows(idx.shape[0], K, parts), 0)
        low = rows.last(at[idx])
        keep = low >= 0
        idx, new = idx[keep], (k - k % K + low)[keep]
        if rows.used > (1 << 22) and rows.used > 4 * int(rows.count[at].sum()):   # rows are only appended: drop the replaced ones
            seg, coords = rows.gather(at)
            rows = Rows(dev)
            at = rows.append(torch.bincount(seg, minlength=G), coords, 0)


def reduce_entries(column: torch.Tensor, coordinate: torch.Tensor, cloud: torch.Tensor, B: int, K: int, columns: bool = False,
                   race: bool = False):
    '''
    `reduce` of the matrix with the entries (column, coordinate), columns in `cloud` (G,): the column that owns every
    coordinate of every cloud (B * K,), G for none. With the compiled kernels: rounds on sparse columns at every size
    (`_compiled.reduce_sparse`; memory follows the entries; within 9 % of packed bits on small matrices and far ahead on
    large ones, idle H100, 2026-11-30). Without: packed bits while they fit (`packed_fits`), rows of any length
    above (`reduce_rows`). Entries are distinct. For the Morse matrices of volumes (a rough one: a column per 5 voxels,
    about 3 entries per column) and the relations of `clique.h2_pairs`. With `columns` also the reduced columns as
    entries (column, coordinate), by the rows where there are no compiled kernels (any reduced form spans the same).
    `race`: with the compiled kernels, against the anti-transpose (`_compiled.reduce_sparse`).
    '''
    G, dev = cloud.shape[0], cloud.device
    if _compiled.available(dev):
        return _compiled.reduce_sparse(column, coordinate, cloud, B, K, columns, race)
    if columns or not packed_fits(K, G, dev):
        return reduce_rows(column, coordinate, cloud, B, K, columns)
    bits = word_bits(dev)
    W = -(-K // bits)
    word, value = unit(coordinate, bits)
    vecs = torch.zeros(G * W, dtype=torch.long, device=dev).index_add_(0, column * W + word, value).view(G, W)
    return reduce(vecs, cloud, B, K, bits)


class Alive:
    '''
    The pairing in degree 1 with every vector kept modulo the classes that have died (Lemma 13 of
    notes/correctness.pdf), fed in steps: the state of `clique._deaths_alive` and of the dense H1
    kernel, whose segments end when every class has died.

    Rows are numbered by the caller (cloud * span + rank; row 0 is the zero vector). A row is the
    label of an edge: the unit vector of a coordinate for a birth, the sum of the labels of two
    earlier rows `sa`, `sc` where `lune` is set, zero otherwise. The caller fills `lune`, `sa`, `sc`
    for the rows a step can reach before the step. Coordinates are the births in the order given,
    in which the ranks of a cloud must not decrease.

    A class that dies is from then on the sum of the live classes in the rest of the column that
    killed it: the substitution Z. A label formed in an earlier step has its dead coordinates
    replaced through Z when a later step reads it, and is stored again. So the columns of a step
    hold live coordinates only and are reduced among themselves: every column gets added, for every
    coordinate that is the pivot of an earlier column of the step, that column, all at once (the
    rounds of Lemma 9, on rows of coordinates), until no column has such a coordinate.
    '''

    def __init__(self, rows: int, births: torch.Tensor):
        dev, K = births.device, births.shape[0]
        self.K = K
        self.lune = torch.zeros(rows, dtype=torch.bool, device=dev)
        self.formed = torch.zeros(rows, dtype=torch.bool, device=dev)
        self.sa = torch.zeros(rows, dtype=torch.long, device=dev)
        self.sc = torch.zeros(rows, dtype=torch.long, device=dev)
        self.local = torch.full((rows,), -1, dtype=torch.long, device=dev)   # place of a row among those being formed
        self.L = Rows(dev)                                         # labels
        self.slot = torch.zeros(rows, dtype=torch.long, device=dev)
        self.slot[births] = self.L.append(torch.ones(K, dtype=torch.long, device=dev), torch.arange(K, device=dev), 0)
        self.Z = Rows(dev)                                         # of a dead coordinate: the live classes it is the sum of
        self.zrow = torch.zeros(K, dtype=torch.long, device=dev)
        self.dead = torch.zeros(K, dtype=torch.bool, device=dev)
        self.epoch = 0

    def _replaced(self, ids: torch.Tensor, table: Rows, gone: torch.Tensor):
        '''For the rows `ids` of `table`: which of them hold a coordinate of `gone` (indices into ids),
        and these rows with every such coordinate replaced through Z, as counts and coordinates.'''
        seg, co = table.gather(ids)
        hit = gone[co]
        which = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        which[seg[hit]] = True
        which = torch.nonzero(which)[:, 0]
        if which.numel() == 0:
            return which, None, None
        seg, co = table.gather(ids[which])
        hit = gone[co]
        zs, zc = self.Z.gather(self.zrow[co[hit]])
        return which, *xor_rows(which.shape[0], self.K, [(seg[~hit], co[~hit]), (seg[hit][zs], zc)])

    def advance(self, g0: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor, segment: int):
        '''
        The generators with the rows g0, g1, g2 (G,) (each is the sum of these three labels), in
        the order of the reduction and after those of the calls before, at most `segment` at a
        time. Returns the coordinates that die and, for each, the index of the generator that
        kills it.
        '''
        coords, killers = [], []
        for i in range(0, g0.shape[0], max(1, segment)):
            coord, at = self._step(g0[i:i + segment], g1[i:i + segment], g2[i:i + segment])
            coords.append(coord), killers.append(at + i)
        empty = g0[:0]
        return (torch.cat(coords), torch.cat(killers)) if coords else (empty, empty)

    def _step(self, g0: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor):
        dev, K, L, Z, slot, epoch = g0.device, self.K, self.L, self.Z, self.slot, self.epoch
        # the rows to form: those the generators need that are sums and are not formed yet
        front = torch.unique(torch.cat((g0, g1, g2)))
        front = front[self.lune[front] & ~self.formed[front]]
        rows = []
        while front.numel():
            self.formed[front] = True
            rows.append(front)
            front = torch.unique(torch.cat((self.sa[front], self.sc[front])))
            front = front[self.lune[front] & ~self.formed[front]]
        rows = torch.cat(rows) if rows else g0[:0]
        n = rows.shape[0]
        sa, sc = self.sa[rows], self.sc[rows]
        self.local[rows] = torch.arange(n, device=dev)
        la, lc = self.local[sa], self.local[sc]
        # labels of earlier steps that this one reads: dead coordinates replaced, stored again
        used = torch.unique(torch.cat((sa[la < 0], sc[lc < 0], g0, g1, g2)))
        used = used[(self.local[used] < 0) & (L.epoch[slot[used]] < epoch) & (L.count[slot[used]] > 0)]
        L.epoch[slot[used]] = epoch
        which, count, coords = self._replaced(slot[used], L, self.dead)
        if which.numel():
            slot[used[which]] = L.append(count, coords, epoch)
        # the new labels, level by level: a row after the rows of this step it is the sum of
        level = torch.zeros(n, dtype=torch.long, device=dev)
        while n:
            deeper = torch.maximum(torch.where(la >= 0, level[la.clamp(min=0)] + 1, 0), torch.where(lc >= 0, level[lc.clamp(min=0)] + 1, 0))
            if torch.equal(deeper, level):
                break
            level = deeper
        by_level, p = torch.argsort(level, stable=True), 0
        for size in (torch.bincount(level).tolist() if n else []):
            sel = by_level[p:p + size]
            slot[rows[sel]] = L.append(*xor_rows(size, K, [L.gather(slot[sa[sel]]), L.gather(slot[sc[sel]])]), epoch)
            p += size
        self.local[rows] = -1
        # the generators of the step and their reduction (columns in the order given)
        G = g0.shape[0]
        C = Rows(dev)
        at = C.append(*xor_rows(G, K, [L.gather(slot[g]) for g in (g0, g1, g2)]), 0)
        while True:
            low = C.last(at)
            pivots, first = torch.unique(low, return_inverse=True)  # owner of a pivot: the earliest column that has it
            owner = torch.full((pivots.shape[0],), G, dtype=torch.long, device=dev).scatter_reduce(0, first, torch.arange(G, device=dev), "amin")
            seg, co = C.gather(at)
            pos = torch.searchsorted(pivots, co).clamp(max=pivots.shape[0] - 1)
            add = (pivots[pos] == co) & (owner[pos] < seg)         # a coordinate owned by an earlier column
            if not bool(add.any()):
                break
            change = torch.zeros(G, dtype=torch.bool, device=dev)
            change[seg[add]] = True
            cols = torch.nonzero(change)[:, 0]
            place = torch.empty(G, dtype=torch.long, device=dev)
            place[cols] = torch.arange(cols.shape[0], device=dev)
            os_, oc = C.gather(at[owner[pos[add]]])
            keep = change[seg]
            at[cols] = C.append(*xor_rows(cols.shape[0], K, [(place[seg[keep]], co[keep]), (place[seg[add]][os_], oc)]), 0)
        self.epoch += 1
        died = torch.nonzero(low >= 0)[:, 0]                       # columns that kill a class: their pivot
        if died.numel() == 0:
            return died, died
        coord = low[died]
        # Z of the new deaths: the column without its pivot, then without the other new deaths
        seg, co = C.gather(at[died])
        rest = co != coord[seg]
        self.zrow[coord] = Z.append(torch.bincount(seg[rest], minlength=died.shape[0]), co[rest], 0)
        fresh = torch.zeros(K, dtype=torch.bool, device=dev)
        fresh[coord] = True
        while True:                                                # a replacement holds only smaller coordinates: this ends
            which, count, coords = self._replaced(self.zrow[coord], Z, fresh)
            if which.numel() == 0:
                break
            self.zrow[coord[which]] = Z.append(count, coords, 0)
        # Z of the earlier deaths: their new deaths replaced (one pass: the new rows hold live classes only)
        old = torch.nonzero(self.dead)[:, 0]
        old = old[Z.count[self.zrow[old]] > 0]
        which, count, coords = self._replaced(self.zrow[old], Z, fresh)
        if which.numel():
            self.zrow[old[which]] = Z.append(count, coords, 0)
        self.dead |= fresh
        return coord, died


def packed_fits(K: int, count: int, device: torch.device):
    '''
    Whether `count` vectors of F2^K held at once as packed bits take at most `_tuning.PACKED_MAX_BYTES`. The kernels
    use packed bits while they fit (and while the births are few, the speed rule of each kernel), rows of sorted
    coordinates of any length above (`Rows`, `Alive`, `reduce_rows`), whose memory follows the set coordinates. The
    bound is fixed, not a share of the free memory: a library that runs next to a model does not size itself by what
    is free.
    '''
    return 8 * Packed(K, device).width * count <= _tuning.PACKED_MAX_BYTES

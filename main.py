"""Exact fastest solver for the 4x4 sliding 15-puzzle.

Reads every board in the single /input/<id>.in file (four lines of four
integers per board, boards back to back, 0 is the blank) and writes the
minimum number of single-tile slides for each board, one per line, to
/output/<id>.out.  MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the
directories when the local grader mounts them elsewhere.

Method: A* search (deepest-first tie-breaking inside one f layer) with
an admissible heuristic that is the maximum of three additive disjoint
pattern-database (PDB) bounds over three partitions of the 15 tiles
into groups of five:

  * blank-inclusive PDBs for (1,2,5,6,9) (3,4,7,8,12) (10,11,13,14,15):
    for each group, the exact abstract distance where moving a tile of
    the group costs 1 and moving any other tile costs 0, with the blank
    cell part of the abstract state;
  * collapsed PDBs for (1,2,3,5,6) (4,7,8,11,12) (9,10,13,14,15) and
    for (1,2,5,9,13) (3,4,7,8,12) (6,10,11,14,15): the same abstract
    distance minimised over the blank cell, so it depends only on the
    five tile cells.

Every real move slides exactly one tile, so it is charged 1 in exactly
one group of a partition and 0 in the others; hence each partition sum
never exceeds the true remaining moves, and neither does their maximum.
A* therefore returns a proven optimum: it stops only when the goal is
popped with the smallest f in the frontier, and a board reached again
with fewer moves is re-opened (the collapsed bounds can be inconsistent,
so no board is ever closed for good).

The tables are precomputed by breadth-first search over each abstract
space and stored in tables.txt as base64 compressed text, as the excess over
the group's Manhattan distance: half the excess packed in nibbles for
the blank-inclusive tables (the excess is always even), the excess
itself in bytes for the collapsed tables.  A board is a 64-bit integer
of 4-bit cells; the three heuristic index packs are maintained
incrementally in one 192-bit integer, so a neighbour costs one addition
plus seven table lookups.
"""

import base64
import heapq
import lzma
import os
import zlib

GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))

NEIGH = []
for _i in range(16):
    _r, _c = divmod(_i, 4)
    _ns = []
    if _r > 0:
        _ns.append(_i - 4)
    if _r < 3:
        _ns.append(_i + 4)
    if _c > 0:
        _ns.append(_i - 1)
    if _c < 3:
        _ns.append(_i + 1)
    NEIGH.append(tuple(_ns))
NEIGH = tuple(NEIGH)

# Partitions of the tiles; the first uses blank-inclusive tables, the
# other two collapsed tables.
PART_BLANK = ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15))
PART_COLL_A = ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15))
PART_COLL_B = ((1, 2, 5, 9, 13), (3, 4, 7, 8, 12), (6, 10, 11, 14, 15))

# Index-pack layout (one integer, updated by a single addition per move):
#   bits   0..71   blank-inclusive fields, 24 bits per group:
#                  p0<<20 | p1<<16 | p2<<12 | p3<<8 | p4<<4 | blank
#   bits  72..131  collapsed A fields, 20 bits per group:
#                  p0<<16 | p1<<12 | p2<<8 | p3<<4 | p4
#   bits 132..191  collapsed B fields, same form
# where pi is the cell holding the i-th tile of the group.
def _tile_places(part):
    places = [None] * 16
    for g, tiles in enumerate(part):
        for i, t in enumerate(tiles):
            places[t] = (g, i)
    return places

_PLACE_BLANK = _tile_places(PART_BLANK)
_PLACE_A = _tile_places(PART_COLL_A)
_PLACE_B = _tile_places(PART_COLL_B)

# MOVES[blank] = tuple of (cell, cell_shift, deltas, manhattan_deltas)
# beside the blank; deltas[t] is the index-pack change when tile t slides
# from cell into the blank, manhattan_deltas[t] its Manhattan change.
MOVES = []
for _blank in range(16):
    _entries = []
    for _p in NEIGH[_blank]:
        _deltas = [0] * 16
        _mds = [0] * 16
        for _t in range(1, 16):
            _g, _i = _PLACE_BLANK[_t]
            _d = (_blank - _p) << (24 * _g + 20 - 4 * _i)
            for _gg in range(3):
                _d += (_p - _blank) << (24 * _gg)
            _g, _i = _PLACE_A[_t]
            _d += (_blank - _p) << (72 + 20 * _g + 16 - 4 * _i)
            _g, _i = _PLACE_B[_t]
            _d += (_blank - _p) << (132 + 20 * _g + 16 - 4 * _i)
            _deltas[_t] = _d
            _gr, _gc = divmod(_t - 1, 4)
            _mds[_t] = (abs(_blank // 4 - _gr) + abs(_blank % 4 - _gc)
                        - abs(_p // 4 - _gr) - abs(_p % 4 - _gc))
        _entries.append((_p, 4 * _p, tuple(_deltas), tuple(_mds)))
    MOVES.append(tuple(_entries))
MOVES = tuple(MOVES)

_TABLES = None


def load_tables():
    """Return (blank_tables, collapsed_a, collapsed_b, tile_info).

    tile_info[t] = (shift_a, table_a, shift_b, table_b): where tile t's
    collapsed fields sit in the index pack and which delta tables hold
    them, for the incremental collapsed-bound update.
    """
    global _TABLES
    if _TABLES is not None:
        return _TABLES
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        lines = fh.read().split()
    raw = [lzma.decompress(base64.b64decode(line)) for line in lines[:3]]
    raw += [zlib.decompress(base64.b64decode(line)) for line in lines[3:9]]
    blank_tables = tuple(raw[0:3])
    coll_a = tuple(raw[3:6])
    coll_b = tuple(raw[6:9])
    tile_info = [None] * 16
    for t in range(1, 16):
        ga, _ = _PLACE_A[t]
        gb, _ = _PLACE_B[t]
        tile_info[t] = (72 + 20 * ga, coll_a[ga], 132 + 20 * gb, coll_b[gb])
    _TABLES = (blank_tables, coll_a, coll_b, tuple(tile_info))
    return _TABLES


def solve(board_cells, tables):
    """Minimum slides for one board given as 16 cells in row order."""
    blank_tables, coll_a, coll_b, tile_info = tables
    bt0, bt1, bt2 = blank_tables
    board = 0
    pos = [0] * 16
    man = 0
    for i, t in enumerate(board_cells):
        board |= t << (4 * i)
        pos[t] = i
        if t:
            gr, gc = divmod(t - 1, 4)
            man += abs(i // 4 - gr) + abs(i % 4 - gc)
    if board == GOAL:
        return 0
    blank = pos[0]
    idxpack = 0
    s_blank = 0
    for g, tiles in enumerate(PART_BLANK):
        field = blank
        for i, t in enumerate(tiles):
            field |= pos[t] << (20 - 4 * i)
        idxpack |= field << (24 * g)
        table = blank_tables[g]
        s_blank += (table[field >> 1] >> ((field & 1) << 2)) & 15
    d_a = 0
    for g, tiles in enumerate(PART_COLL_A):
        field = 0
        for i, t in enumerate(tiles):
            field |= pos[t] << (16 - 4 * i)
        idxpack |= field << (72 + 20 * g)
        d_a += coll_a[g][field]
    d_b = 0
    for g, tiles in enumerate(PART_COLL_B):
        field = 0
        for i, t in enumerate(tiles):
            field |= pos[t] << (16 - 4 * i)
        idxpack |= field << (132 + 20 * g)
        d_b += coll_b[g][field]
    h = man + 2 * s_blank
    if man + d_a > h:
        h = man + d_a
    if man + d_b > h:
        h = man + d_b
    # Heap key packs f, then deepest g first, then the state the
    # neighbour update needs: manhattan, blank, collapsed excesses and
    # the previous blank cell (16 at the start), so the move straight
    # back is never generated.
    heap = [((h << 35) | (127 << 28) | (man << 21) | (blank << 17)
             | (d_a << 11) | (d_b << 5) | 16, board, idxpack)]
    best = {board: 0}
    best_get = best.get
    push = heapq.heappush
    pop = heapq.heappop
    moves = MOVES
    while heap:
        key, board, idxpack = pop(heap)
        g = 127 - ((key >> 28) & 127)
        if best_get(board) != g:
            continue
        if board == GOAL:
            return g
        blank = (key >> 17) & 15
        man = (key >> 21) & 127
        d_a = (key >> 11) & 63
        d_b = (key >> 5) & 63
        prev = key & 31
        ng = g + 1
        key_base = ((127 - ng) << 28) | blank
        for p, shift, deltas, mds in moves[blank]:
            if p == prev:
                continue
            t = (board >> shift) & 15
            nb = board ^ (t << shift) ^ (t << (4 * blank))
            old = best_get(nb)
            if old is not None and old <= ng:
                continue
            nidx = idxpack + deltas[t]
            i0 = nidx & 0xFFFFFF
            i1 = (nidx >> 24) & 0xFFFFFF
            i2 = (nidx >> 48) & 0xFFFFFF
            s = (((bt0[i0 >> 1] >> ((i0 & 1) << 2)) & 15)
                 + ((bt1[i1 >> 1] >> ((i1 & 1) << 2)) & 15)
                 + ((bt2[i2 >> 1] >> ((i2 & 1) << 2)) & 15))
            nman = man + mds[t]
            nh = nman + 2 * s
            shift_a, table_a, shift_b, table_b = tile_info[t]
            nd_a = (d_a - table_a[(idxpack >> shift_a) & 0xFFFFF]
                    + table_a[(nidx >> shift_a) & 0xFFFFF])
            if nman + nd_a > nh:
                nh = nman + nd_a
            nd_b = (d_b - table_b[(idxpack >> shift_b) & 0xFFFFF]
                    + table_b[(nidx >> shift_b) & 0xFFFFF])
            if nman + nd_b > nh:
                nh = nman + nd_b
            best[nb] = ng
            push(heap, (key_base | ((ng + nh) << 35) | (nman << 21)
                        | (p << 17) | (nd_a << 11) | (nd_b << 5),
                        nb, nidx))
    return -1  # unreachable: every board here is solvable


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    tables = None
    for name in names:
        with open(os.path.join(in_dir, name), "rb") as fh:
            nums = list(map(int, fh.read().split()))
        boards = [nums[i:i + 16] for i in range(0, len(nums), 16)]
        answers = []
        for board in boards:
            if tables is None:
                tables = load_tables()
            answers.append(str(solve(board, tables)))
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()

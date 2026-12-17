#!/usr/bin/env python3
"""Futoshiki Blitz solver.

Bitmask domains + queue-driven constraint propagation:
  * a singleton value is removed from its row and column peers,
  * an inequality a < b trims a below b's maximum and b above a's minimum
    (bounds propagate through empty cells, not just filled ones),
  * longest inequality chains give initial lower/upper bounds per cell.
Search branches on the minimum-remaining-values cell (degree tie-break).
Reads the single batch file from MAKEFUN_INPUT_DIR (default /input) and
writes the solved grids to the matching .out file in MAKEFUN_OUTPUT_DIR
(default /output).  Falls back to stdin/stdout when no input file exists,
which keeps the brief's sample command working locally.
"""
import os
import sys
from collections import deque

# LT[k]: bits for values < k ; GT[k]: bits for values > k  (value v -> bit v-1)
LT = [0] * 10
GT = [0] * 10
for _k in range(1, 10):
    LT[_k] = (1 << (_k - 1)) - 1
    GT[_k] = ((1 << 9) - 1) ^ ((1 << _k) - 1)

POPCOUNT = [bin(i).count("1") for i in range(256)]


def solve(n, givens, ineqs):
    """givens: flat list of n*n ints (0 = empty). ineqs: list of (a, b), a < b.
    Returns flat list of solved values."""
    nn = n * n
    full = (1 << n) - 1
    dom = [full] * nn
    for i, g in enumerate(givens):
        if g:
            dom[i] = 1 << (g - 1)

    # Longest-chain bounds from the inequality DAG.
    lo = [1] * nn
    hi = [n] * nn
    for _ in range(n):
        changed = False
        for a, b in ineqs:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] > hi[b] - 1:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break
    for i in range(nn):
        dom[i] &= ((1 << hi[i]) - 1) ^ ((1 << (lo[i] - 1)) - 1)

    peers = [[] for _ in range(nn)]
    for r in range(n):
        for c in range(n):
            i = r * n + c
            peers[i] = [r * n + cc for cc in range(n) if cc != c] + \
                       [rr * n + c for rr in range(n) if rr != r]
    less_than = [[] for _ in range(nn)]    # cells that must exceed i
    greater_than = [[] for _ in range(nn)]  # cells that must be below i
    for a, b in ineqs:
        less_than[a].append(b)
        greater_than[b].append(a)
    degree = [len(less_than[i]) + len(greater_than[i]) for i in range(nn)]

    def propagate(dom, queue):
        """Queue-driven propagation; mutates dom. False on contradiction."""
        in_queue = [False] * nn
        for i in queue:
            in_queue[i] = True
        q = deque(queue)
        while q:
            i = q.popleft()
            in_queue[i] = False
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:  # singleton: remove from peers
                for p in peers[i]:
                    if dom[p] & d:
                        dom[p] &= ~d
                        if dom[p] == 0:
                            return False
                        if not in_queue[p]:
                            q.append(p)
                            in_queue[p] = True
            # i < b  =>  b > min(i)
            mn = (d & -d).bit_length()  # smallest value in d
            keep = GT[mn]
            for b in less_than[i]:
                nd = dom[b] & keep
                if nd != dom[b]:
                    if nd == 0:
                        return False
                    dom[b] = nd
                    if not in_queue[b]:
                        q.append(b)
                        in_queue[b] = True
            # a < i  =>  a < max(i)
            mx = d.bit_length()  # largest value in d
            keep = LT[mx]
            for a in greater_than[i]:
                nd = dom[a] & keep
                if nd != dom[a]:
                    if nd == 0:
                        return False
                    dom[a] = nd
                    if not in_queue[a]:
                        q.append(a)
                        in_queue[a] = True
        return True

    units = ([[r * n + c for c in range(n)] for r in range(n)] +
             [[r * n + c for r in range(n)] for c in range(n)])

    def hidden_singles(dom):
        """Assignments forced because a value fits in one cell of a unit."""
        forced = []
        for unit in units:
            seen_once = 0
            seen_twice = 0
            for i in unit:
                seen_twice |= seen_once & dom[i]
                seen_once |= dom[i]
            singles = seen_once & ~seen_twice
            if singles:
                for i in unit:
                    bit = dom[i] & singles
                    if bit and dom[i] != bit:
                        forced.append((i, bit))
        return forced

    def search(dom):
        forced = hidden_singles(dom)
        if forced:
            child = dom[:]
            for i, bit in forced:
                if not child[i] & bit:
                    return None
                child[i] = bit
            if propagate(child, [i for i, _ in forced]):
                return search(child)
            return None
        # Pick MRV cell (fewest values > 1), highest inequality degree breaks ties.
        best = -1
        best_key = None
        for i in range(nn):
            d = dom[i]
            if d & (d - 1):
                key = (POPCOUNT[d], -degree[i])
                if best_key is None or key < best_key:
                    best_key = key
                    best = i
                    if key[0] == 2 and degree[i] >= 4:
                        break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(child, [best]):
                solved = search(child)
                if solved is not None:
                    return solved
        return None

    if not propagate(dom, list(range(nn))):
        return givens  # unreachable for valid puzzles
    solved = search(dom)
    return [d.bit_length() for d in solved]


def run(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        sol = solve(n, givens, ineqs)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(in_dir):
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            result = run(data)
            out_name = name[:-3] + ".out"
            with open(os.path.join(out_dir, out_name), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()

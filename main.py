"""Exact shortest paths for a batch of queries on one directed graph.

Reads the case from /input/<id>.in (MAKEFUN_INPUT_DIR overrides the
directory) and writes one answer per query to /output/<id>.out.

Method: group queries by source (or by target on the reversed graph,
whichever has fewer distinct endpoints) and run one Dijkstra search
per distinct endpoint, stopping as soon as every target asked from
that endpoint is settled. When every edge weight is small (<= 64),
Dial's bucket algorithm replaces the binary heap. Distances live in
one list reused across searches; only touched entries are reset.
All arithmetic is exact integer arithmetic.
"""

import os
from heapq import heappop, heappush


def solve(data):
    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]
    e_end = 3 + 3 * m
    sources = nums[e_end::2]
    targets = nums[e_end + 1::2]

    # Search from whichever side has fewer distinct endpoints.
    rev = len(set(targets)) < len(set(sources))
    if rev:
        sources, targets = targets, sources

    adj = [[] for _ in range(n)]
    max_w = 0
    it = iter(nums[3:e_end])
    if rev:
        for u, v, w in zip(it, it, it):
            adj[v].append((u, w))
            if w > max_w:
                max_w = w
    else:
        for u, v, w in zip(it, it, it):
            adj[u].append((v, w))
            if w > max_w:
                max_w = w
    del nums

    # Group query indices by search endpoint.
    groups = {}
    for i, s in enumerate(sources):
        g = groups.get(s)
        if g is None:
            groups[s] = [i]
        else:
            g.append(i)

    answers = [-1] * q
    inf = 1 << 62
    dist = [inf] * n
    mark = bytearray(n)
    small = max_w <= 64
    width = max_w + 1

    for s, idxs in groups.items():
        # Distinct targets still needed from this endpoint.
        need = {}
        for i in idxs:
            t = targets[i]
            g = need.get(t)
            if g is None:
                need[t] = [i]
                mark[t] = 1
            else:
                g.append(i)
        left = len(need)
        touched = [s]
        dist[s] = 0

        if small:
            buckets = [[] for _ in range(width)]
            buckets[0].append(s)
            pending = 1
            d = 0
            while pending:
                bucket = buckets[d % width]
                while bucket:
                    u = bucket.pop()
                    pending -= 1
                    if dist[u] != d:
                        continue
                    if mark[u]:
                        mark[u] = 0
                        for i in need[u]:
                            answers[i] = d
                        left -= 1
                        if not left:
                            break
                    for v, w in adj[u]:
                        nd = d + w
                        if nd < dist[v]:
                            if dist[v] == inf:
                                touched.append(v)
                            dist[v] = nd
                            buckets[nd % width].append(v)
                            pending += 1
                if not left:
                    break
                # Jump over empty buckets: queued distances span at
                # most max_w, so the next nonempty bucket in circular
                # order holds the next distance.
                for k in range(1, width):
                    if buckets[(d + k) % width]:
                        d += k
                        break
                else:
                    d += 1
        else:
            heap = [(0, s)]
            while heap:
                d, u = heappop(heap)
                if dist[u] != d:
                    continue
                if mark[u]:
                    mark[u] = 0
                    for i in need[u]:
                        answers[i] = d
                    left -= 1
                    if not left:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        if dist[v] == inf:
                            touched.append(v)
                        dist[v] = nd
                        heappush(heap, (nd, v))

        for t in need:
            mark[t] = 0
        for u in touched:
            dist[u] = inf

    return "\n".join(map(str, answers)) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        out = solve(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(out)
    else:
        import sys

        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()

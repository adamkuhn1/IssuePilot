"""Exact and near-duplicate detection.

Why it matters: GitHub has many re-filed issues, cross-posted issues, and bot-generated
issues with near-identical text (e.g. "Test X failed on main"). If copies land in both the
training and test split, the test score measures memorisation. We therefore cluster
near-duplicates *before* splitting and keep a single representative (the earliest).

Near-duplicates are found with MinHash + locality-sensitive hashing (LSH) over word
3-gram shingles, then verified with exact Jaccard similarity. This is O(n) in memory and
roughly linear in time, unlike all-pairs cosine similarity which is O(n^2).
"""
from __future__ import annotations

import hashlib
import re
import zlib
from collections import defaultdict
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

_TOKEN = re.compile(r"[a-z0-9_]+")
_MERSENNE = np.uint64((1 << 61) - 1)
_MAX_HASH = np.uint64((1 << 32) - 1)


def normalize_for_hash(text: str) -> str:
    return " ".join(_TOKEN.findall(text.lower()))


def exact_key(title: str, body: str) -> str:
    return hashlib.sha1(normalize_for_hash(f"{title} {body[:5000]}").encode()).hexdigest()


def shingles(text: str, k: int = 3, max_tokens: int = 600) -> Set[int]:
    toks = _TOKEN.findall(text.lower())[:max_tokens]
    if len(toks) < k:
        return {zlib.crc32(" ".join(toks).encode())} if toks else set()
    return {zlib.crc32(" ".join(toks[i:i + k]).encode()) for i in range(len(toks) - k + 1)}


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def minhash_signatures(shingle_sets: Sequence[Set[int]], num_perm: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_MERSENNE), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(_MERSENNE), size=num_perm, dtype=np.uint64)
    sigs = np.full((len(shingle_sets), num_perm), _MAX_HASH, dtype=np.uint64)
    for i, s in enumerate(shingle_sets):
        if not s:
            continue
        h = np.fromiter(s, dtype=np.uint64, count=len(s))
        # (a*h + b) mod p, computed in uint64 (wraps, which is fine for hashing purposes).
        ph = ((np.outer(a, h) + b[:, None]) % _MERSENNE) & _MAX_HASH
        sigs[i] = ph.min(axis=1)
    return sigs


def near_duplicate_clusters(texts: Sequence[str], threshold: float = 0.8, num_perm: int = 128,
                            bands: int = 16, seed: int = 0) -> Tuple[np.ndarray, List[Tuple[int, int, float]]]:
    """Cluster texts whose word-3-gram Jaccard similarity is >= `threshold`.

    Returns (cluster_id per text, list of verified (i, j, jaccard) pairs).
    With 16 bands x 8 rows the LSH S-curve threshold is ~(1/16)^(1/8) ≈ 0.71, so pairs at
    Jaccard >= 0.8 are found with high probability; every candidate is verified exactly.
    """
    rows = num_perm // bands
    sets = [shingles(t) for t in texts]
    sigs = minhash_signatures(sets, num_perm=num_perm, seed=seed)
    uf = _UnionFind(len(texts))
    verified: List[Tuple[int, int, float]] = []
    seen: Set[Tuple[int, int]] = set()
    for band in range(bands):
        buckets: Dict[bytes, List[int]] = defaultdict(list)
        block = sigs[:, band * rows:(band + 1) * rows]
        for i in range(len(texts)):
            if sets[i]:
                buckets[block[i].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            if len(members) > 200:
                # Large bucket (e.g. hundreds of templated "Release X.Y checklist" issues): verifying all
                # pairs is quadratic, so verify every member against the first one only.
                pairs_iter = [(members[0], m) for m in members[1:]]
            else:
                pairs_iter = [(members[x], members[y]) for x in range(len(members)) for y in range(x + 1, len(members))]
            for i, j in pairs_iter:
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                inter = len(sets[i] & sets[j])
                jac = inter / (len(sets[i]) + len(sets[j]) - inter)
                if jac >= threshold:
                    uf.union(i, j)
                    verified.append((i, j, jac))
    clusters = np.array([uf.find(i) for i in range(len(texts))])
    return clusters, verified

"""GSE341480. Seal, synthetic calibration and train-only analysis. See PREREG_GSE341480.md."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import itertools
import json
import math
import struct
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp, ndtri, softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import partitions  # noqa: E402
import power  # noqa: E402

NAME = "gse341480"
SOURCE_SHA256 = "4590b81794b9f2f178bef89c153560b547349d0ce13ea974a95fc8153be1996d"
SPEC = partitions.PARTITIONED[NAME]
MAP = HERE / SPEC["fixed_file"]
STRUCT = MAP.with_name("gse341480_structure.json")
OUT = HERE / "results_gse341480"
POOL_OUT = HERE / "results_gse341480_pool"
FIRST_SHA256 = "53e418a41df0d335ece23c537b42041e76c8b81417f9f0825f03b8a7f80ed906"
POOL_SEED = 20261226
TRAIN_OUT = HERE / "results_gse341480_train"
POOL_SHA256 = "9a346cd5c947b2077eea4fe993a506f91656461634e4a1320a7fd0430e16a6a2"
REG_SHA256 = "97bb53e8d637932ae0e7a4b086a49b739f74233e7de348e139c8654f72b17c1d"
TRAIN_SEED = 20261227
FRACTIONS = (0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 2)
POWER_REPS = 2000
BENCH = OUT / "bench.json"
PARTS = ("train", "A", "B", "C")
SEED, DRAWS = 20261225, 9999
PROFILES = ("equal", "skew")
NULLS = ("iid_equal", "iid_skew", "equal", "skew", "ages", "brain_region", "four")
PLANTS = tuple(f"{p}_{d}_{v}" for p in PROFILES for d in ("up", "down") for v in ("1.5", "2", "3"))
STRESS = (
    tuple(f"capture_{q}_{odds}" for q in (5, 10, 20) for odds in (1, 2))
    + tuple(f"{kind}_{rate}" for kind in ("collision", "merge", "error") for rate in (1, 5))
    + ("batch",)
)
ARMS = NULLS + PLANTS + STRESS
REPS = {arm: 10000 if arm in NULLS else 2000 for arm in ARMS}
FIELDS = ("mouse", "clone_index", "injection_date", "region")
SETTINGS = dict(
    seed=SEED,
    reps=REPS,
    draws=DRAWS,
    arms=list(ARMS),
    salt=SPEC["salt"],
    profiles=list(PROFILES),
    caps=[120, 60],
    seconds=5,
    extension_seconds=60,
    quantile_method="higher",
    bench=100,
    max_size=[3, 6],
    alpha=0.05,
    max_null=0.06,
    min_power=0.8,
)


def require(condition, message="invalid input"):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def hashes(*, sealing=False):
    # Git on Windows may change checkout line endings.
    return {
        name: digest((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
        for name in (
            "gse341480_test.py",
            *(("partitions.py", "sealed.py") if sealing else ()),
            "lit/novelty/GSE341480.md",
            "power.py",
            "PREREG_GSE341480.md",
            "DRAFT_GSE341480_TEST_2026-12-25.md",
        )
    }


def save(path, obj):
    body = canonical(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(body)


class XDR:
    """Restricted R serialization v2/v3. Symbols are structural references.
    Column names follow the vectors, so first scan for the schema, then project.
    R sources: src/main/serialize.c WriteItem and src/main/altclasses.c.
    """

    def __init__(self, stream):
        self.stream = stream
        self.symbols = []
        require(self.read(2) == b"X\n", "expected XDR")
        version = self.word()
        require(version in (2, 3), "unsupported R version")
        self.skip(8)
        if version == 3:
            self.skip(self.length())

    def read(self, n):
        raw = self.stream.read(n)
        require(len(raw) == n, "truncated XDR")
        return raw

    def word(self):
        return struct.unpack(">i", self.read(4))[0]

    def length(self):
        n = self.word()
        require(0 <= n <= 100_000_000, "invalid vector length")
        return n

    def skip(self, n):
        end = self.stream.tell() + n
        require(self.stream.seek(n, 1) == end, "truncated payload")

    def payload(self, field, n):
        # Only this method reads selected values. Framing and symbol names use read().
        require(field in (*FIELDS, "row.names", "names"), "forbidden column")
        return self.read(n)

    def char(self, field=None, symbol=False):
        require(self.word() & 255 == 9, "not a character element")
        n = self.word()
        if n == -1:
            require(not field and not symbol, "missing string")
            return None
        require(n >= 0, "bad string length")
        if symbol:
            return self.read(n)
        if field:
            return self.payload(field, n).decode("utf8")
        self.skip(n)
        return None

    def symbol(self, flags=None):
        if flags is None:
            flags = self.word()
        if flags & 255 == 255:
            ref = (flags >> 8) or self.word()
            require(1 <= ref <= len(self.symbols), "invalid symbol reference")
            return self.symbols[ref - 1]
        require(flags & 255 == 1, "expected symbol")
        name = self.char(symbol=True)
        self.symbols.append(name)
        return name

    def attrs(self, wanted):
        found = {}
        flags = self.word()
        while flags & 255 == 2:
            require(flags & 1024 and not flags & 512, "bad attribute list")
            key = self.symbol()
            field = wanted.get(key)
            value = self.vector(field)
            if field:
                require(key not in found, "duplicate attribute")
                found[key] = value
            flags = self.word()
        require(flags & 255 in (0, 254), "unterminated attributes")
        return found

    def rest(self):
        # Remaining elements of an ALTREP descriptor or wrapper state.
        flags = self.word()
        while flags & 255 == 2:
            require(not flags & 1536, "unsupported tagged state")
            flags = self.word()
            if flags & 255 in (1, 255):
                # Package symbol in a class descriptor.
                self.symbol(flags)
            else:
                self.vector(None, flags)
            flags = self.word()
        if flags & 255 not in (0, 254):
            self.vector(None, flags)

    def altrep(self, field):
        require(self.word() & 255 == 2, "bad ALTREP class")
        kind = self.symbol()
        self.rest()
        if kind in (b"compact_intseq", b"compact_realseq"):
            seq = self.vector(field)
            if field:
                require(len(seq) == 3, "invalid compact sequence")
                n, start, step = seq
                require(int(n) == n and 0 <= n <= 10_000_000 and step in (-1, 1), "bad sequence")
                return [start + i * step for i in range(int(n))]
            return None
        require(
            kind
            in (
                b"deferred_string",
                b"wrap_integer",
                b"wrap_real",
                b"wrap_string",
                b"wrap_logical",
                b"wrap_raw",
                b"wrap_complex",
            ),
            "unsupported ALTREP",
        )
        flags = self.word()
        require(flags & 255 == 2 and not flags & 1536, "bad ALTREP state")
        values = self.vector(field)
        if kind == b"deferred_string" and field:
            options = self.vector(field)
            require(len(options) >= 1, "missing scipen")
            return [deferred(v, int(options[0])) for v in values]
        self.rest()
        return values

    def vector(self, field, flags=None):
        if flags is None:
            flags = self.word()
        kind = flags & 255
        if kind == 238:
            values = self.altrep(field)
        elif kind in (10, 13, 14, 15, 24):
            n = self.length()
            width = {10: 4, 13: 4, 14: 8, 15: 16, 24: 1}[kind]
            if field:
                require(kind in (13, 14), "not a structural numeric vector")
                dtype = ">i4" if kind == 13 else ">f8"
                values = np.frombuffer(self.payload(field, n * width), dtype=dtype).tolist()
            else:
                self.skip(n * width)
                values = None
        elif kind == 16:
            n = self.length()
            if field:
                values = [self.char(field) for _ in range(n)]
            else:
                for _ in range(n):
                    self.char()
                values = None
        elif kind == 19 and not field:
            for _ in range(self.length()):
                self.vector(None)
            values = None
        elif kind in (0, 254) and not field:
            return None
        else:
            raise ValueError("unsupported R object")
        if kind == 238 or flags & 512:
            attrs = self.attrs({b"levels": field} if field in FIELDS else {})
            if b"levels" in attrs:
                levels = attrs[b"levels"]
                require(
                    all(isinstance(i, int) and 1 <= i <= len(levels) for i in values), "factor code"
                )
                values = [levels[i - 1] for i in values]
        return values

    def frame(self, names=None):
        flags = self.word()
        require(flags & 255 == 19 and flags & 512, "expected attributed frame")
        n = self.length()
        require(names is None or n == len(names), "schema changed")
        columns = {}
        for i in range(n):
            key = names[i] if names and names[i] in FIELDS else None
            v = self.vector(key)
            if key:
                columns[key] = v
        attrs = self.attrs({b"names": "names"} if names is None else {b"row.names": "row.names"})
        require(not self.stream.read(1), "trailing XDR")
        if names is None:
            schema = attrs[b"names"]
            require(
                n == len(schema) == len(set(schema)) and set(FIELDS) <= set(schema), "bad names"
            )
            return schema
        rows = attrs[b"row.names"]
        if len(rows) == 2 and rows[0] == -2147483648:
            require(isinstance(rows[1], int) and abs(rows[1]) == len(columns["mouse"]), "row count")
            rows = range(1, abs(rows[1]) + 1)
        return rows, columns


def deferred(v, scipen):
    if isinstance(v, int):
        return identifier(v)
    require(math.isfinite(v), "missing deferred key")
    fixed = np.format_float_positional(v, trim="-")
    sci = np.format_float_scientific(v, trim="-")
    return sci if len(fixed) > len(sci) + scipen else fixed


def identifier(v):
    if isinstance(v, str):
        require(bool(v), "empty key")
        return v
    require(math.isfinite(v) and not (isinstance(v, int) and v == -2147483648), "missing key")
    return str(int(v)) if int(v) == v else repr(v)


def structure_rows(raw, schema=None):
    # Reuse immutable verified compressed bytes. No uncompressed frame is retained.
    if schema is None:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            schema = XDR(stream).frame()
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        rows, columns = XDR(stream).frame(schema)
    for record in zip(rows, *(columns[k] for k in FIELDS), strict=True):
        yield tuple(map(identifier, record))


def split(rows):
    sizes = Counter()
    ages = {}
    regions = {}
    brains = {}
    seen = set()
    for cell, mouse, clone, age, region in rows:
        require((mouse, cell) not in seen, "duplicate cell key")
        seen.add((mouse, cell))
        require(ages.setdefault(mouse, age) == age, "multiple labelling ages")
        u = partitions.gse341480_key(mouse, clone)
        brains[u] = mouse
        sizes[u] += 1
        if regions.setdefault(u, region) != region:
            regions[u] = None
    strata = {u: (ages[b], b, regions[u]) for u, b in brains.items()}
    assignment = partitions.balanced_split(sizes, salt=SPEC["salt"], strata=strata)
    records = {partitions.gse341480_digest(u): PARTS.index(p) for u, p in assignment.items()}
    require(len(records) == len(sizes), "unit digest collision")
    blob = b"".join(key + bytes([records[key]]) for key in sorted(records))
    anon = {b: i for i, b in enumerate(sorted(ages, key=partitions.gse341480_digest))}
    counts = Counter(
        (ages[b], anon[b], regions[u], sizes[u], assignment[u]) for u, b in brains.items()
    )
    return blob, [list(k) + [v] for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))]


def validate(rows):
    require(
        all(
            p in PARTS and isinstance(n, int) and n > 0 and isinstance(c, int) and c > 0
            for a, b, r, n, p, c in rows
        ),
        "bad structural counts",
    )
    require(len(set(tuple(x[:-1]) for x in rows)) == len(rows), "duplicate structural bin")
    require(
        len({b for a, b, *_ in rows}) == len({(a, b) for a, b, *_ in rows}) == 27, "brain count"
    )
    require(
        sum(n * c for a, b, r, n, p, c in rows) == 416390 and sum(x[-1] for x in rows) == 288826,
        "source totals",
    )
    expected = [2308, 9593, 727, 6171, 423, 5212, 515, 1212]
    totals = Counter()
    sizes = Counter()
    mixed = 0
    for a, _b, r, n, _p, c in rows:
        if n >= 3:
            totals[a] += c
            sizes[min(n, 6)] += c
            if r is None:
                mixed += c
    require(
        sorted(totals.values()) == sorted(expected)
        and mixed == 6500
        and sizes == {3: 12477, 4: 5705, 5: 3007, 6: 4972},
        "eligibility mismatch",
    )


def seal(path, expected):
    require(expected.lower() == SOURCE_SHA256, "wrong registered SHA256")
    require(not MAP.exists() and not STRUCT.exists(), "existing seal")
    path = path.resolve(strict=True)
    require(
        path.suffix.lower() == ".rds"
        and path.parent == HERE.parent / "data" / "ext_gse341480" / "raw",
        "unexpected metadata location",
    )
    raw = path.read_bytes()
    require(digest(raw) == SOURCE_SHA256, "source SHA256 mismatch")
    try:
        blob, rows = split(structure_rows(raw))
    except Exception:
        raise ValueError("structure parsing failed, no seal written") from None
    validate(rows)
    receipt = dict(
        settings=SETTINGS,
        inputs=hashes(sealing=True),
        source_sha256=SOURCE_SHA256,
        map_sha256=digest(blob),
        rows=rows,
    )
    MAP.parent.mkdir(parents=True, exist_ok=True)
    with MAP.open("xb") as f:
        f.write(blob)
    save(STRUCT, receipt)
    print("map bytes", len(blob), "structure SHA256", digest(canonical(receipt)))


# Pair coordinates are 00,11,22,01,02,12.
def pairs(x):
    a, b, c = x.T
    return np.column_stack((x * (x - 1) // 2, a * b, a * c, b * c))


@lru_cache(None)
def compositions(n, k=3):
    if k == 1:
        return np.array([[n]])
    return np.array([(i, *tail) for i in range(n + 1) for tail in compositions(n - i, k - 1)])


LOGFACT = gammaln(np.arange(121) + 1)


def enumerate_three(totals):
    aa, bb, cc, ab, ac, bc = totals
    mass = np.full(min(ab, ac, bc) + 1, -np.inf)
    for t in range(ab % 2, len(mass), 2):
        if (ac - t) % 2 or (bc - t) % 2:
            continue
        d, e, f = (ab - t) // 2, (ac - t) // 2, (bc - t) // 2
        # x, y, z count AAB, AAC, BBC. Pure triples use three like pairs each.
        x, y, z = np.ogrid[: d + 1, : e + 1, : f + 1]
        a, b, c = aa - x - y, bb - d + x - z, cc - e + y - f + z
        mask = (a >= 0) & (a % 3 == 0) & (b >= 0) & (b % 3 == 0) & (c >= 0) & (c % 3 == 0)
        if not mask.any():
            continue
        i, j, k = np.nonzero(mask)
        cols = (
            i,
            d - i,
            j,
            e - j,
            k,
            f - k,
            (aa - i - j) // 3,
            (bb - d + i - k) // 3,
            (cc - e + j - f + k) // 3,
        )
        mass[t] = (
            t * math.log(6)
            + (d + e + f) * math.log(3)
            - LOGFACT[t]
            + logsumexp(-sum(LOGFACT[v] for v in cols))
        )
    require(np.isfinite(mass).any(), "empty fiber")
    return softmax(mass)


@lru_cache(None)
def transitions(n):
    comp = compositions(n)
    rows = []
    for x, v in zip(comp, pairs(comp), strict=True):
        mult = math.factorial(n) // math.prod(math.factorial(i) for i in x)
        rows.append((tuple(map(int, v)), mult, int(min(x) > 0)))
    return tuple(tuple(row for row in rows if row[0][j]) for j in range(6))


class BudgetExceeded(Exception):
    pass


def dynamic(n, totals, deadline=None):
    # Select one distinguished occurrence of a scarce pair. For each possible
    # containing clone j its relative multiplicity is orderings_j * pairs_j.
    # Divide by the remaining total of that pair (ordered sequences up to m!).
    choices = transitions(n)
    memo = {(0,) * 6: np.ones(1)}

    def visit(target):
        if target in memo:
            return memo[target]
        if deadline and time.perf_counter() > deadline:
            raise BudgetExceeded
        m = sum(target) // math.comb(n, 2)
        j = min((j for j, t in enumerate(target) if t), key=lambda j: target[j])
        out = np.zeros(m + 1)
        for v, w, hit in choices[j]:
            if any(a > b for a, b in zip(v, target, strict=True)):
                continue
            rest = tuple(b - a for a, b in zip(v, target, strict=True))
            out[hit : hit + m] += w * v[j] * visit(rest)
        out /= target[j]
        memo[target] = out
        return out

    try:
        weight = visit(totals)
        require(weight.sum() > 0 and np.isfinite(weight).all(), "bad DP mass")
        return weight / weight.sum()
    finally:
        memo.clear()


@lru_cache(32768)
def distribution(n, totals):
    return enumerate_three(totals) if n == 3 else dynamic(n, totals, DEADLINE)


DEADLINE = None


@lru_cache(None)
def model(n, shares, like=2.0, theta=1.0, fav=-1):
    x = compositions(n, len(shares))
    w = x @ np.log(shares) - gammaln(x + 1).sum(1)
    w += math.log(like) * (x * (x - 1) // 2).sum(1)
    if fav >= 0:
        w += math.log(2) * (x[:, fav] * (x[:, fav] - 1) // 2)
    w += math.log(theta) * (x.min(1) > 0)
    return x, softmax(w)


@lru_cache(None)
def capture(n, percent, odds):
    # Marginalize parent compositions. Given m recovered cells and a parent,
    # weights are products of binomial coefficients times capture odds.
    size = round(n * 100 / percent)
    parent, pr = model(size, (1 / 3,) * 3, 2 ** (2 / (size - 1)))
    observed = compositions(n)
    kernel = np.ones((len(parent), len(observed)))
    for j in range(3):
        from scipy.special import comb

        kernel *= comb(parent[:, None, j], observed[:, j])
    kernel *= odds ** observed[:, 0]
    return observed, pr @ (kernel / kernel.sum(axis=1, keepdims=True))


@lru_cache(256)
def order(n):
    # Keep synthetic order pinned to this code and the seal salt alone.
    salt = SPEC["salt"]
    return np.argsort([hashlib.sha256(f"{salt}:{i}".encode()).digest()[:12] for i in range(n)])


def layout(rows):
    bins = defaultdict(lambda: [0, 0])
    ages = {a: i for i, a in enumerate(sorted({x[0] for x in rows}))}
    regions = {r: i for i, r in enumerate(sorted({x[2] for x in rows if x[2] is not None}))}
    for age, b, r, n, p, c in rows:
        if r is not None and 3 <= n <= 6 and p in ("train", "A"):
            bins[ages[age], b, regions[r], n][int(p == "A")] += c
    return [(key, *v) for key, v in sorted(bins.items())]


def generate(rng, arm, grid):
    groups = defaultdict(list)
    data = {}
    shift = {}
    for key, nt, na in grid:
        age, b, r, n = key
        shares = (0.6, 0.3, 0.1) if "skew" in arm or arm == "ages" else (1 / 3,) * 3
        if arm == "four":
            shares = (0.25,) * 4
        if arm == "ages" and age % 2:
            shares = shares[::-1]
        fav = (b + r) % 3 if arm == "brain_region" else -1
        if arm == "batch":
            if b not in shift:
                shift[b] = int(rng.integers(3))
            fav = shift[b]
        groups[n, shares, fav].append((key, nt, na))
    for (n, shares, fav), items in groups.items():
        count = sum(t + a for _, t, a in items)
        if arm.startswith("capture"):
            _, q, o = arm.split("_")
            x, pr = capture(n, int(q), int(o))
        else:
            theta = 1.0
            if arm in PLANTS:
                _, direction, value = arm.split("_")
                theta = float(value) ** (1 if direction == "up" else -1)
            x, pr = model(n, shares, 1 if arm.startswith("iid") else 2, theta, fav)
        calls = x[rng.choice(len(x), count, p=pr)]
        if arm.startswith(("collision", "error", "merge")):
            kind, rate = arm.split("_")
            idx = np.flatnonzero(rng.random(count) < int(rate) / 100)
            if kind == "merge":
                # One extra unrelated cell in a merged slot, one constituent called.
                idx = idx[rng.random(len(idx)) < 0.5]
            old = (rng.integers(n, size=(len(idx), 1)) >= calls[idx].cumsum(1)).sum(1)
            new = (
                (old + rng.integers(1, 3, len(idx))) % 3
                if kind == "error"
                else rng.integers(3, size=len(idx))
            )
            calls[idx, old] -= 1
            calls[idx, new] += 1
        if arm == "batch":
            # A hidden shared shift affects only a subset inside each stratum.
            idx = np.flatnonzero(rng.random(count) < 0.5)
            base, prob = model(n, shares)
            calls[idx] = base[rng.choice(len(base), len(idx), p=prob)]
        i = 0
        for key, nt, na in items:
            data[key] = (nt, calls[i : i + nt].sum(0), calls[i + nt : i + nt + na])
            i += nt + na
    return data


def choose(data):
    k = len(next(iter(data.values()))[1])
    triples = list(itertools.combinations(range(k), 3))
    if k == 3:
        return triples[0]
    require(k >= 3, "too few types")

    def exact(t):
        return sum(
            Fraction(int(n) * math.prod(int(freq[j]) for j in t), int(freq.sum()) ** 3)
            for n, freq, _ in data.values()
            if freq.sum()
        )

    return max(triples, key=exact)


def condition(data, cap, triple, *, ordered=False):
    denominators = Counter()
    blocks = []
    for (_, b, _, n), (_, _, calls) in data.items():
        if not len(calls):
            continue
        denominators[b] += len(calls)
        if ordered or calls.shape[1] > 3:
            calls = calls[:, triple]
            calls = calls[calls.sum(1) == n]
        if len(calls) < 2:
            continue
        if not ordered:
            calls = calls[order(len(calls))]
        for block in np.array_split(calls, math.ceil(len(calls) / cap)):
            totals = tuple(map(int, pairs(block).sum(0)))
            if min(totals[3:]) == 0:
                continue
            prob = distribution(n, totals)
            support = np.flatnonzero(prob)
            obs = int((block.min(1) > 0).sum())
            require(prob[obs] > 0, "missing observed table")
            if len(support) > 1:
                blocks.append((b, len(block), obs, support, prob[support]))
    return denominators, blocks


def score(data, cap, rng, *, pooled=False):
    if pooled:
        require(all(k[3] == 3 for k in data), "pool requires size three")
    denominators, blocks = condition(data, cap, choose(data))
    return score_blocks(denominators, blocks, rng, pooled)


def score_blocks(denominators, blocks, rng, pooled):
    eligible = sum(denominators.values())
    if not blocks:
        result = dict(g=0.0, p=1.0, brains=0, clones=0, influence=False, loo={}, stopped=True)
        if pooled:
            result.update(
                s=0.0, p_s=1.0, eligible=eligible, s_per_clone=0.0, s_influence=False, s_loo={}
            )
        return result
    # Accumulate integer counts by brain before centering, including on ties.
    scores = []
    if pooled:
        counts = np.zeros(DRAWS + 1)
        means = []
        observed = {}
    for b, denom in sorted(denominators.items()):
        draws = np.zeros(DRAWS + 1)
        mean = 0.0
        for brain, _, obs, x, p in blocks:
            if b != brain:
                continue
            mean += x @ p
            draws[0] += obs
            draws[1:] += x[np.searchsorted(np.cumsum(p)[:-1], rng.random(DRAWS))]
        scores.append((draws - mean) / denom)
        if pooled:
            counts += draws
            means.append(mean)
            observed[b] = float(draws[0] - mean)
    arr = np.array(scores)
    values = arr.mean(0)
    g = float(values[0])
    p = (1 + int(np.count_nonzero(abs(values[1:]) >= abs(g) - 1e-14))) / (DRAWS + 1)
    loo = {
        str(b): float((arr[:, 0].sum() - v) / (len(scores) - 1))
        for b, v in zip(sorted(denominators), arr[:, 0], strict=True)
        if len(scores) > 1
    }
    result = dict(
        g=g,
        p=p,
        brains=len({x[0] for x in blocks}),
        clones=sum(x[1] for x in blocks),
        influence=any(v * g < 0 or (g != 0 and abs(v) <= abs(g) / 2) for v in loo.values()),
        loo=loo,
        stopped=False,
    )
    if pooled:
        # Center the integer totals once so identical totals always tie.
        centered = counts - math.fsum(means)
        s = float(centered[0])
        p_s = (1 + int(np.count_nonzero(abs(centered[1:]) >= abs(s) - 1e-12))) / (DRAWS + 1)
        rate = s / eligible
        s_loo = {
            str(b): (s - value) / (eligible - denominators[b])
            for b, value in observed.items()
            if eligible > denominators[b]
        }
        result.update(
            s=s,
            p_s=p_s,
            eligible=eligible,
            s_per_clone=rate,
            s_loo=s_loo,
            s_influence=any(
                v * rate < 0 or (rate != 0 and abs(v) <= abs(rate) / 2) for v in s_loo.values()
            ),
        )
    return result


def simulate(grid, arm, i, designs, bench=False, *, pooled=False):
    global DEADLINE
    start = time.perf_counter()
    seed = POOL_SEED if pooled else SEED
    streams = np.random.SeedSequence([seed, ARMS.index(arm) + len(ARMS) * int(bench), i]).spawn(3)
    data = generate(np.random.default_rng(streams[0]), arm, grid)
    output = {}
    for s, cap in designs.items():
        DEADLINE = (
            start + 5
            if bench
            else (time.perf_counter() + SETTINGS["extension_seconds"] if s == "6" else None)
        )
        try:
            sample = {k: v for k, v in data.items() if k[3] <= int(s)}
            rng = np.random.default_rng(streams[1 if s == "3" else 2])
            output[s] = score(sample, cap, rng, pooled=pooled)
            if DEADLINE and time.perf_counter() > DEADLINE:
                raise BudgetExceeded
        except BudgetExceeded:
            if bench or s != "6":
                raise
            output[s] = {"invalid": "timeout"}
        finally:
            DEADLINE = None
    return output, time.perf_counter() - start


def select_caps(times):
    selected = {}
    require(set(times) == {"3", "6"}, "benchmark designs")
    for s, options in times.items():
        require(set(options) == {"120", "60"}, "benchmark caps")
        for cap in ("120", "60"):
            by_profile = options[cap]
            require(set(by_profile) == set(PROFILES), "benchmark profiles")
            passes = True
            for values in by_profile.values():
                require(
                    len(values) == 100 and all(math.isfinite(t) and t >= 0 for t in values),
                    "benchmark runs",
                )
                passes &= np.percentile(values, 95, method="higher") <= 5
            if passes:
                selected.setdefault(s, int(cap))
    if "3" not in selected:
        return {}
    return selected


def benchmark(grid):
    times = {}
    for s in ("3", "6"):
        times[s] = {}
        for cap in (120, 60):
            distribution.cache_clear()
            profiles = {}
            for arm in PROFILES:
                values = []
                for i in range(100):
                    try:
                        _, elapsed = simulate(grid, arm, i, {s: cap}, True)
                    except BudgetExceeded:
                        elapsed = 5.001  # right-censored after violating the threshold
                    values.append(elapsed)
                profiles[arm] = values
                print(
                    s,
                    cap,
                    arm,
                    "95th percentile",
                    np.percentile(values, 95, method="higher"),
                    flush=True,
                )
            times[s][str(cap)] = profiles
    return times


def read_json(path):
    def unique(items):
        require(len(dict(items)) == len(items), "duplicate JSON key")
        return dict(items)

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def inputs():
    receipt = read_json(STRUCT)
    # The old settings and file hashes describe seal creation, not the current analysis.
    require(receipt["settings"]["salt"] == SPEC["salt"], "seal salt mismatch")
    require(receipt["source_sha256"] == SOURCE_SHA256, "source SHA256 mismatch")
    require(digest(MAP.read_bytes()) == receipt["map_sha256"], "map SHA256 mismatch")
    validate(receipt["rows"])
    return layout(receipt["rows"]), dict(
        settings=SETTINGS,
        inputs=hashes(),
        structure=digest(canonical(receipt["rows"])),
        source=receipt["source_sha256"],
        map=receipt["map_sha256"],
    )


def check_bench(meta):
    # Commit adc27f2 reproduces the first run. Its benchmark binds the pre-amendment hashes.
    result = read_json(BENCH)
    require(result["meta"] == meta, "benchmark inputs")
    caps = select_caps(result["seconds"])
    require(caps == result["caps"] and caps, "failed or inconsistent benchmark")
    return dict(**meta, benchmark=digest(canonical(result)), caps=caps)


def pool_meta(meta):
    raw = (OUT / "summary.json").read_bytes()
    require(digest(raw) == FIRST_SHA256, "first summary SHA256 mismatch")
    first = json.loads(raw)
    caps = {"3": 120}
    require(first["decision"] == "stop" and first["meta"]["caps"] == caps, "first design")
    for key in ("map", "structure", "source"):
        require(first["meta"][key] == meta[key], f"first {key} mismatch")
    settings = {
        k: SETTINGS[k]
        for k in ("arms", "reps", "draws", "salt", "profiles", "alpha", "max_null", "min_power")
    }
    settings.update(seed=POOL_SEED, primary="S", max_size=[3], caps=[120])
    return dict(meta, settings=settings, caps=caps, first_summary_sha256=FIRST_SHA256)


def piece(grid, meta, arm, start, end, *, directory=None):
    require(arm in ARMS and 0 <= start < end <= REPS[arm], "arm or range")
    pooled = "first_summary_sha256" in meta
    root = directory or (POOL_OUT if pooled else OUT)
    prefix = "pool" if pooled else "piece"
    path = root / f"{prefix}_{arm}_{start}_{end}.json"
    require(not path.exists(), "existing piece")
    rows = []
    for i in range(start, end):
        scores, elapsed = simulate(grid, arm, i, meta["caps"], pooled=pooled)
        rows.append([i, scores, elapsed])
    body = dict(meta=meta, arm=arm, start=start, end=end, rows=rows)
    save(path, dict(**body, checksum=digest(canonical(body))))
    return path


def collect(paths, meta):
    pooled = "first_summary_sha256" in meta
    prefix = "pool" if pooled else "piece"
    grouped = {arm: {} for arm in ARMS}
    checks = {}
    for path in paths:
        x = read_json(path)
        checksum = x.pop("checksum")
        require(digest(canonical(x)) == checksum and x["meta"] == meta, "mismatched piece")
        checks[path.name] = checksum
        arm, start, end = x["arm"], x["start"], x["end"]
        require(
            arm in ARMS and 0 <= start < end <= REPS[arm] and len(x["rows"]) == end - start,
            "piece range",
        )
        require(path.name == f"{prefix}_{arm}_{start}_{end}.json", "piece identity")
        for i, (idx, results, elapsed) in enumerate(x["rows"], start):
            require(i == idx and i not in grouped[arm], "duplicate or shifted replicate")
            require(set(results) == set(meta["caps"]) and elapsed >= 0, "piece designs")
            for design, v in results.items():
                if design == "6" and v == {"invalid": "timeout"}:
                    continue
                require(
                    0 < v["p"] <= 1 and abs(v["g"]) <= 1 and (not v["stopped"] or v["p"] == 1),
                    "invalid score",
                )
                if pooled:
                    require(
                        0 < v["p_s"] <= 1
                        and v["eligible"] >= v["clones"] >= 0
                        and abs(v["s"]) <= v["clones"]
                        and v["s_per_clone"] == v["s"] / max(1, v["eligible"])
                        and (not v["stopped"] or (v["p_s"] == 1 and v["s"] == 0)),
                        "invalid pooled score",
                    )
            grouped[arm][i] = (results, elapsed)
    require(all(len(group) == REPS[a] for a, group in grouped.items()), "incomplete simulation")
    return grouped, checks


def stats(arm, results, *, pooled=False):
    from scipy.stats import binomtest

    require(len(results) == REPS[arm], "wrong replicate count")
    complete = [r for r in results if r != {"invalid": "timeout"}]
    overruns = len(results) - len(complete)
    p = np.array([r["p_s" if pooled else "p"] for r in complete])
    g = np.array([r["g"] for r in complete])
    # Inverse normal implementations differ by a few ulps at the exact cutoff.
    # A Monte Carlo p of 500/10000 must never become a rejection.
    z = np.where(p == 0.05, power.z_crit(0.05, True), -ndtri(p))
    # Include conservative decisions in the gate only. No imputed G or sensitivity scores.
    rejected = int(np.count_nonzero(p < 0.05))
    if arm in NULLS:
        z = np.append(z, np.full(overruns, np.inf))
        rejected += overruns
    elif arm in PLANTS:
        z = np.append(z, np.full(overruns, -np.inf))
    rate = ci = g_ci = None
    if len(z):
        rate = power.sim_power(z, 1.0, alpha=0.05, one_sided=True)
        require(rejected == round(rate * len(z)), "power conversion")
        ci = list(binomtest(rejected, len(z)).proportion_ci())
    if len(g) > 1:
        half = 1.96 * g.std(ddof=1) / math.sqrt(len(g))
        g_ci = [g.mean() - half, g.mean() + half]
    report = dict(
        replicates=REPS[arm],
        overruns=overruns,
        completed=len(complete),
        rate_denominator=len(z),
        rate=rate,
        ci95=ci,
        mean_g=g.mean() if len(g) else None,
        g_ci95=g_ci,
        **{
            k: float(np.mean([r[k] for r in complete])) if complete else None
            for k in ("brains", "clones", "stopped", "influence")
        },
    )
    if pooled:
        for key in ("s", "s_per_clone"):
            values = np.array([r[key] for r in complete])
            mean = values.mean()
            report[f"mean_{key}"] = mean
            half = 1.96 * values.std(ddof=1) / math.sqrt(len(values)) if len(values) > 1 else None
            report[f"{key}_ci95"] = None if half is None else [mean - half, mean + half]
        report.update(
            g_rate=float(np.mean([r["p"] < 0.05 for r in complete])),
            s_influence=float(np.mean([r["s_influence"] for r in complete])),
            eligible=float(np.mean([r["eligible"] for r in complete])),
        )
    return report


def decision(table):
    minimum = {}
    passed = {}
    for s, arms in table.items():
        require(set(arms) == set(ARMS), "missing arm")
        minimum[s] = min(arms[a]["rate"] for a in PLANTS if a.endswith("_2"))
        passed[s] = minimum[s] >= 0.8 and all(arms[a]["rate"] <= 0.06 for a in NULLS)
    if passed.get("6") and minimum["6"] > minimum["3"]:
        return "3-6"
    return "3" if passed["3"] else "stop"


def summarize(meta):
    pooled = "first_summary_sha256" in meta
    root, pattern = (POOL_OUT, "pool_*") if pooled else (OUT, "piece_*")
    grouped, checks = collect(sorted(root.glob(pattern)), meta)
    table = {
        s: {
            arm: stats(arm, [group[i][0][s] for i in range(REPS[arm])], pooled=pooled)
            for arm, group in grouped.items()
        }
        for s in meta["caps"]
    }
    sensitivity = {}
    for s, arms in table.items():
        means = [arms[a]["mean_s_per_clone" if pooled else "mean_g"] for a in STRESS]
        sensitivity[s] = None if None in means else max(map(abs, means))
    seconds = {a: sum(v[1] for v in g.values()) for a, g in grouped.items()}
    save(
        root / "summary.json",
        dict(
            meta=meta,
            pieces=checks,
            stats=table,
            seconds=seconds,
            decision=decision(table),
            sensitivity=sensitivity,
        ),
    )
    print("synthetic decision", decision(table))


def selftest():
    # Exhaust all ordered pairs of compositions and check an informative size-three fiber.
    for n in range(3, 7):
        comp = compositions(n)
        mult = [math.factorial(n) // math.prod(math.factorial(j) for j in x) for x in comp]
        vectors = pairs(comp)
        m = 4 if n == 3 else 2
        refs = defaultdict(lambda m=m: np.zeros(m + 1))
        for ids in itertools.product(range(len(comp)), repeat=m):
            key = tuple(map(int, vectors[list(ids)].sum(0)))
            t = int((comp[list(ids)].min(1) > 0).sum())
            refs[key][t] += math.prod(mult[i] for i in ids)
        for key, ref in refs.items():
            got = distribution(n, key)
            np.testing.assert_allclose(
                np.pad(got, (0, m + 1 - len(got))), ref / ref.sum(), atol=1e-12
            )
    grid = [((i % 2, i, 0, 3), 100, 50) for i in range(4)]
    a = simulate(grid, "equal", 0, {"3": 60})[0]
    require(a == simulate(grid, "equal", 0, {"3": 60})[0], "replay")
    require(a["3"]["brains"] > 0, "known signal path")
    print("synthetic selftest passed", canonical(dict(settings=SETTINGS, inputs=hashes())).decode())


class TrainProjection(XDR):
    """Read selected rows only, including sparse references into a factor dictionary."""

    def project(self, schema, keep):
        self.keep = keep
        self.used = None
        self.row_count = len(keep)
        flags = self.word()
        require(flags & 255 == 19 and flags & 512 and self.length() == len(schema))
        for name in schema:
            if name == "celltype_broad":
                values = self.vector("calls")
                require(self.used is None and len(values) == sum(keep), "unresolved factor")
                return values
            self.vector(None)
        raise ValueError("missing frozen column")

    def vector(self, field, flags=None):
        if field not in ("calls", "dictionary"):
            return super().vector(field, flags)
        flags = self.word() if flags is None else flags
        kind = flags & 255
        dictionary = field == "dictionary"
        if kind == 238 and not dictionary:
            # Only identity wrappers can preserve row positions.
            require(self.word() & 255 == 2 and self.symbol() in (b"wrap_integer", b"wrap_string"))
            self.rest()
            state = self.word()
            require(state & 255 == 2 and not state & 1536)
            values = self.vector(field)
            self.rest()
        else:
            n = self.length()
            require(dictionary or n == self.row_count, "row alignment")
            if kind == 13 and not dictionary:
                values = []
                for selected in self.keep:
                    if selected:
                        code = self.word()
                        require(code == -2147483648 or code > 0, "invalid factor")
                        values.append(None if code == -2147483648 else code)
                    else:
                        self.skip(4)
                self.used = set(values) - {None}
            else:
                require(kind == 16, "unsupported type encoding")
                values = {}
                for i in range(n):
                    if (i + 1 in self.used) if dictionary else self.keep[i]:
                        require(self.word() & 255 == 9, "invalid string")
                        size = self.word()
                        require(size >= -1)
                        values[i + 1] = self.read(size).decode("utf8") if size >= 0 else None
                    else:
                        self.char()
                if dictionary:
                    require(values.keys() == self.used, "unresolved factor")
                else:
                    values = list(values.values())
        if kind == 238 or flags & 512:
            wanted = {b"levels": "dictionary"} if not dictionary and self.used is not None else {}
            attrs = self.attrs(wanted)
            if b"levels" in attrs:
                values = [attrs[b"levels"].get(code) for code in values]
                self.used = None
        return values


def train_meta():
    _, meta = inputs()
    require(meta["inputs"]["PREREG_GSE341480.md"] == REG_SHA256, "registration mismatch")
    raw = (POOL_OUT / "summary.json").read_bytes()
    require(digest(raw) == POOL_SHA256, "pooled summary mismatch")
    archived = json.loads(raw)
    require(archived["decision"] == "3" and archived["meta"]["caps"] == {"3": 120})
    for key in ("source", "map", "structure"):
        require(archived["meta"][key] == meta[key], "seal mismatch")
    meta["settings"] = dict(
        seed=TRAIN_SEED,
        draws=DRAWS,
        cap=120,
        reps=POWER_REPS,
        fractions=list(FRACTIONS),
        salt=SPEC["salt"],
    )
    meta["pool_sha256"] = POOL_SHA256
    meta["inputs"].update({k: hashes(sealing=True)[k] for k in ("partitions.py", "sealed.py")})
    return meta


def structural_counts(rows, parts):
    counts = Counter()
    for age, brain, region, n, part, count in rows:
        if n == 3 and region is not None and part in parts:
            counts[age, brain, region] += count
    return counts


def oracle_counts(part):
    require(part in ("A", "B", "AB"), "unsupported structure")
    meta = train_meta()
    rows = read_json(STRUCT)["rows"]
    require(digest(canonical(rows)) == meta["structure"])
    counts = structural_counts(rows, tuple(part))
    return {"brains": len({b for _, b, _ in counts})}


def project_train(raw, meta):
    import pandas as pd

    require(digest(raw) == SOURCE_SHA256, "source SHA256 mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        schema = XDR(stream).frame()
    rows = list(structure_rows(raw, schema))
    blob, counts = split(rows)
    require(
        digest(blob) == meta["map"] and digest(canonical(counts)) == meta["structure"],
        "reconstructed seal mismatch",
    )
    keys = [partitions.gse341480_key(b, c) for _, b, c, _, _ in rows]
    selected = partitions.train_only(NAME, pd.DataFrame({"unit": keys}), "unit")
    expected = {blob[i : i + 12] for i in range(0, len(blob), 13) if blob[i + 12] == 0}
    require(
        {partitions.gse341480_digest(u) for u in selected.unit.unique()} == expected,
        "training key mismatch",
    )
    keep = np.zeros(len(rows), dtype=bool)
    keep[selected.index] = True
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        values = TrainProjection(stream).project(schema, keep)
    anon = {
        b: i for i, b in enumerate(sorted({r[1] for r in rows}, key=partitions.gse341480_digest))
    }
    clones = defaultdict(list)
    for i, value in zip(selected.index, values, strict=True):
        _, brain, _, age, region = rows[i]
        clones[keys[i]].append((age, anon[brain], region, value))
    return clones


def train_data(clones):
    groups = defaultdict(list)
    all_calls, eligible_calls = Counter(), Counter()
    missing_cells = missing_clones = missing_eligible = missing_eligible_cells = 0
    for unit, cells in clones.items():
        missing = sum(c[3] is None for c in cells)
        missing_cells += missing
        missing_clones += int(missing > 0)
        calls = [] if missing else [c[3] for c in cells]
        all_calls.update(calls)
        if len(cells) == 3 and len({c[2] for c in cells}) == 1:
            missing_eligible += int(missing > 0)
            missing_eligible_cells += missing
            eligible_calls.update(calls)
            groups[cells[0][:3]].append((partitions.gse341480_digest(unit), calls))

    def profile(counter):
        return {k: dict(count=v, share=v / sum(counter.values())) for k, v in counter.items()}

    labels = sorted(eligible_calls)
    report = dict(
        cells=sum(map(len, clones.values())),
        clones=len(clones),
        missing_cells=missing_cells,
        missing_clones=missing_clones,
        types=len(all_calls),
        calls=profile(all_calls),
        eligible=sum(map(len, groups.values())),
        missing_eligible=missing_eligible,
        missing_eligible_cells=missing_eligible_cells,
        eligible_types=len(labels),
        eligible_calls=profile(eligible_calls),
    )
    data = {}
    index = {label: i for i, label in enumerate(labels)}
    for key, items in sorted(groups.items()):
        calls = np.zeros((len(items), len(labels)), dtype=int)
        for i, (_, values) in enumerate(sorted(items)):
            for label in values:
                calls[i, index[label]] += 1
        data[(*key, 3)] = (len(items), calls.sum(0), calls)
    return labels, data, report


def tilted(block, beta):
    _, _, obs, x, p = block
    w = np.log(p) + beta * x
    norm = logsumexp(w)
    prob = np.exp(w - norm)
    mean = x @ prob
    return obs - mean, ((x - mean) ** 2) @ prob, beta * obs - norm


def fit_beta(blocks):
    from scipy.optimize import brentq

    def gradient(beta):
        return math.fsum(tilted(block, beta)[0] for block in blocks)

    if not blocks or gradient(-4) <= 0 or gradient(4) >= 0:
        return None
    return brentq(gradient, -4, 4)


def cross_validate(data, triple):
    gains = []
    different = empty = 0
    for brain in sorted({key[1] for key in data}):
        fit = {k: v for k, v in data.items() if k[1] != brain}
        test = {k: v for k, v in data.items() if k[1] == brain}
        if not fit or np.count_nonzero(sum(v[1] for v in fit.values())) < 3:
            return dict(pass_cv=False, reason="insufficient fold types")
        chosen = choose(fit)
        different += int(chosen != triple)
        beta = fit_beta(condition(fit, 120, chosen, ordered=True)[1])
        if beta is None:
            return dict(pass_cv=False, reason="no interior fold fit")
        blocks = condition(test, 120, chosen, ordered=True)[1]
        empty += int(not blocks)
        gains.append(math.fsum(tilted(block, beta)[2] for block in blocks))
    total = math.fsum(gains)
    return dict(
        pass_cv=total > 0,
        gain=total,
        folds=len(gains),
        empty=empty,
        changed=different,
        improved=sum(v > 0 for v in gains),
    )


def support_stop(types, clones, brains):
    if types < 3:
        return "fewer than three eligible types"
    if clones < 400 or brains < 10:
        return "insufficient informative support"
    return None


def retained(value, triple):
    selected = value[2][:, triple]
    return selected[selected.sum(1) == 3]


def pair_model(data, triple, beta):
    from scipy.optimize import minimize

    x = compositions(3)
    design = pairs(x)[:, :5].astype(float)  # Sixth coordinate fixed by the total.
    offset = -gammaln(x + 1).sum(1)
    base = offset + beta * (x.min(1) > 0)
    counts = {k: retained(v, triple) for k, v in data.items()}
    total = np.vstack(list(counts.values()))
    prior = (pairs(total)[:, :5].sum(0) + design.mean(0)) / (len(total) + 1)
    model = []
    for key, rows in counts.items():
        if not len(rows):
            continue
        target = (pairs(rows)[:, :5].sum(0) + prior) / (len(rows) + 1)

        def objective(w, target=target):
            logits = base + design @ w
            return logsumexp(logits) - target @ w, softmax(logits) @ design - target

        fit = minimize(objective, np.zeros(5), jac=True, method="BFGS", options={"gtol": 1e-8})
        require(np.max(abs(fit.jac)) < 1e-6, "pair fit failed")
        model.append(
            dict(
                stratum=list(key[:3]),
                retention=len(rows) / data[key][0],
                logits=(offset + design @ fit.x).tolist(),
            )
        )
    return model


def analyse_train(clones):
    labels, data, report = train_data(clones)
    if len(labels) < 3:
        return dict(report, stop=support_stop(len(labels), 0, 0))
    triple = choose(data)
    denom, blocks = condition(data, 120, triple, ordered=True)
    score_train = score_blocks(denom, blocks, np.random.default_rng([TRAIN_SEED, 0]), True)
    histogram = Counter(tuple(map(int, row)) for v in data.values() for row in retained(v, triple))
    mixture = math.fsum(tilted(block, math.log(3 * math.sqrt(10) / 8))[0] for block in blocks)
    report.update(
        triple=[labels[i] for i in triple],
        blocks=len(blocks),
        score=score_train,
        composition={str(k): histogram[tuple(k)] for k in compositions(3).tolist()},
        mixture_residual=mixture,
        compatible_positive=score_train["s"] > 0 and mixture <= 0,
    )
    stop = support_stop(len(labels), score_train["clones"], score_train["brains"])
    if stop:
        return dict(report, stop=stop)
    beta = fit_beta(blocks)
    if beta is None or beta == 0:
        return dict(report, stop="no nonzero interior fit")
    cv = cross_validate(data, triple)
    scores, residuals, information = Counter(), Counter(), Counter()
    for block in blocks:
        b = block[0]
        scores[b] += tilted(block, 0)[0]
        u, info, _ = tilted(block, beta)
        residuals[b] += u
        information[b] += info
    # E[U_b²] approximately I_b + tau² I_b² under small independent brain shifts.
    variance = max(
        0.0,
        (sum(v * v for v in residuals.values()) - sum(information.values()))
        / sum(v * v for v in information.values()),
    )
    scaled = [scores[b] * len(denom) / sum(denom.values()) for b in denom]
    report.update(
        beta=beta,
        multiplier=math.exp(beta),
        cv=cv,
        brain_sd=float(np.std(scaled, ddof=1)),
        shift_sd=math.sqrt(variance),
        model=pair_model(data, triple, beta),
    )
    return report


def train_read(meta):
    target = TRAIN_OUT / "train.json"
    require(not target.exists(), "train report exists")
    folder = HERE.parent / "data" / "ext_gse341480" / "raw"
    files = list(folder.glob("*_metadata.rds"))
    require(
        len(files) == 1 and files[0].resolve(strict=True).parent == folder, "expected one raw file"
    )
    try:
        clones = project_train(files[0].read_bytes(), meta)
        report = analyse_train(clones)
    except Exception:
        raise ValueError("train projection or analysis failed") from None
    save(target, dict(meta=meta, report=report))
    print("train aggregate saved", report.get("stop", "ready for power"))


def power_grid(report, counts):
    by_key = {tuple(row["stratum"]): row for row in report["model"]}
    keys = sorted(counts)
    brains = {b: i for i, b in enumerate(sorted({k[1] for k in keys}))}
    n = np.array([counts[k] for k in keys])
    retain = np.array([by_key.get(k, {}).get("retention", 0) for k in keys])
    logits = np.array([by_key.get(k, {}).get("logits", [0.0] * 10) for k in keys])
    index = np.array([brains[k[1]] for k in keys])
    return keys, n, retain, logits, index


def simulate_power(report, grid, target, level, i):
    keys, n, retain, logits, index = grid
    seed = np.random.SeedSequence([TRAIN_SEED, 1 if target == "A" else 2, level, i])
    generation, draws = map(np.random.default_rng, seed.spawn(2))
    shift = generation.normal(0, report["shift_sd"], int(index.max() + 1))
    x = compositions(3)
    beta = report["beta"] * FRACTIONS[level] + shift[index]
    cdf = softmax(logits + beta[:, None] * (x.min(1) > 0), axis=1).cumsum(1)
    sizes = generation.binomial(n, retain)
    data = {}
    for j, key in enumerate(keys):
        calls = np.zeros((int(n[j]), 3), dtype=int)
        calls[: sizes[j]] = x[np.searchsorted(cdf[j, :-1], generation.random(sizes[j]))]
        data[(*key, 3)] = (0, None, calls)
    # Exchangeable simulated rows already occupy random digest order.
    denom, blocks = condition(data, 120, (0, 1, 2), ordered=True)
    result = score_blocks(denom, blocks, draws, True)
    return result["p_s"], result["s"], result["clones"], result["brains"]


def power_point(report, counts, target, level):
    grid = power_grid(report, counts)
    p, s, clones, brains = np.array(
        [simulate_power(report, grid, target, level, i) for i in range(POWER_REPS)]
    ).T
    z = np.where(p == 0.05, power.z_crit(0.05, True), -ndtri(p))
    rate = power.sim_power(z, 1.0, alpha=0.05, one_sided=True)
    require(round(rate * len(p)) == int(np.count_nonzero(p < 0.05)), "power conversion")
    return dict(
        fraction=FRACTIONS[level],
        beta=report["beta"] * FRACTIONS[level],
        power=rate,
        mean_s=s.mean(),
        se_s=s.std(ddof=1) / math.sqrt(len(s)),
        mean_clones=clones.mean(),
        mean_brains=brains.mean(),
        stopped=int(np.count_nonzero(clones == 0)),
    )


def assess_power(report, points, counts):
    null, half = points[0], points[FRACTIONS.index(0.5)]
    mde = next((abs(row["beta"]) for row in points[1:] if row["power"] >= 0.8), None)
    varies = bool(
        math.copysign(1, report["beta"]) * (half["mean_s"] - null["mean_s"])
        > 2 * math.hypot(null["se_s"], half["se_s"])
    )
    selection = dict(
        power=dict(
            effect=abs(report["score"]["s_per_clone"]) / 2,
            sd=report["brain_sd"],
            alpha=0.05,
            one_sided=False,
            min_power=0.8,
            sources=dict(
                effect="train.json score.s_per_clone, absolute half",
                sd="train.json brain_sd, scaled brain contributions",
            ),
        ),
        readout_gate={
            "pass": varies,
            "binary_split": False,
            "why_not_binary": "Conditional total given six pair counts",
        },
    )
    h14, refusal = power.gate(selection, counts, strict=True)
    passed = (
        report["cv"]["pass_cv"]
        and not refusal
        and null["power"] <= 0.06
        and half["power"] >= 0.8
        and mde is not None
        and mde <= abs(half["beta"])
    )
    return dict(
        points=points,
        mde80=mde,
        counts=counts,
        h14=h14,
        refusal=refusal,
        selection=selection,
        passed=bool(passed),
    )


def train_power(meta, args):
    raw = (TRAIN_OUT / "train.json").read_bytes()
    saved = json.loads(raw)
    require(saved["meta"] == meta and "stop" not in saved["report"], "stale or stopped train scan")
    report = saved["report"]
    bound = dict(meta, train_sha256=digest(raw))
    rows = read_json(STRUCT)["rows"]
    require(digest(canonical(rows)) == meta["structure"])
    summary = {}
    for target in ("A", "AB"):
        counts = structural_counts(rows, tuple(target))
        if args.mode == "trainpower" and args.target != target:
            continue
        points = []
        for level, fraction in enumerate(FRACTIONS):
            path = TRAIN_OUT / f"power_{target}_{level}.json"
            identity = dict(meta=bound, target=target, level=level)
            if args.mode == "trainpower":
                if args.level == level:
                    require(not path.exists(), "existing power point")
                    point = power_point(report, counts, target, level)
                    body = dict(identity, point=point)
                    save(path, dict(body, checksum=digest(canonical(body))))
                    return
            else:
                body = read_json(path)
                checksum = body.pop("checksum")
                require(checksum == digest(canonical(body)), "power checksum")
                point = body.pop("point")
                require(
                    body == identity
                    and point["fraction"] == fraction
                    and point["beta"] == report["beta"] * fraction,
                    "mismatched power point",
                )
                points.append(point)
        summary[target] = assess_power(report, points, oracle_counts(target))
        summary[target]["eligible"] = sum(counts.values())
    decision = "request A approval" if summary["A"]["passed"] else "open, no look"
    save(TRAIN_OUT / "summary.json", dict(meta=bound, targets=summary, decision=decision))
    print(decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    seal_cmd = sub.add_parser("seal")
    seal_cmd.add_argument("path", type=Path)
    seal_cmd.add_argument("sha256")
    for name in ("selftest", "bench", "summarize", "sumpool", "train", "sumtrain"):
        sub.add_parser(name)
    train_cmd = sub.add_parser("trainpower")
    train_cmd.add_argument("target", choices=("A", "AB"))
    train_cmd.add_argument("level", type=int, choices=range(len(FRACTIONS)))
    for name in ("sim", "simpool"):
        sim = sub.add_parser(name)
        sim.add_argument("arm", choices=(*ARMS, "all", "nulls"))
        sim.add_argument("start", type=int)
        sim.add_argument("end", type=int)
        if name == "simpool":
            sim.add_argument("--temporary", action="store_true", help="single-arm smoke only")
    args = parser.parse_args()
    if args.mode == "seal":
        seal(args.path, args.sha256)
    elif args.mode == "selftest":
        selftest()
    elif args.mode == "train":
        train_read(train_meta())
    elif args.mode in ("trainpower", "sumtrain"):
        train_power(train_meta(), args)
    else:
        grid, meta = inputs()
        if args.mode == "bench":
            require(not BENCH.exists(), "existing benchmark")
            selftest()
            times = benchmark(grid)
            caps = select_caps(times)
            save(BENCH, dict(meta=meta, seconds=times, caps=caps))
            print("selected caps", caps)
            require(caps, "no valid base design")
        else:
            meta = pool_meta(meta) if args.mode in ("sumpool", "simpool") else check_bench(meta)
            if args.mode in ("summarize", "sumpool"):
                summarize(meta)
                return
            if args.mode == "simpool" and args.temporary:
                require(args.arm in ARMS, "single arm required")
                with tempfile.TemporaryDirectory() as folder:
                    path = piece(grid, meta, args.arm, args.start, args.end, directory=Path(folder))
                    rows = read_json(path)["rows"]
                    print(len(rows), "sets, seconds/set", sum(r[2] for r in rows) / len(rows))
                return
            if args.arm in ("all", "nulls"):
                arms = ARMS if args.arm == "all" else NULLS
                require(0 <= args.start < args.end <= min(REPS[a] for a in arms), "group range")
                with ProcessPoolExecutor(max_workers=4) as pool:
                    jobs = [pool.submit(piece, grid, meta, a, args.start, args.end) for a in arms]
                    for job in jobs:
                        job.result()
            else:
                piece(grid, meta, args.arm, args.start, args.end)


if __name__ == "__main__":
    main()

"""Balanced seal by family for data/dryad_s2t5t (H24; PREREG_DRYAD.md, 2026-12-04).

Eligible families: no repeated slice, slices 1..100 all present with Area and Mean2
non-blank, and no LastIndex code within those slices. Nothing after slice 100 is read
except the Slice number (for the repeated-slice rule). Every family gets size 1, so the
split uses keys and table only. Prints counts and the map hash, never a key or file name.
Usage: python -I experiments/dryad_seal.py
"""
import collections, csv, hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "dryad_s2t5t")
MAP = os.path.join(HERE, "partition_maps", "partition_dryad_family.tsv")
SALT = "cellware-dryad-family-v1"
N = 100
COLS = ("Position", "LineageID", "Slice", "Area", "Mean2", "LastIndex")
PARTS = ("train", "A", "B", "C")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tables():
    """The loose tracking tables in sorted file order, each checked against SHA256SUMS."""
    with open(os.path.join(DATA, "SHA256SUMS"), encoding="utf-8") as fh:
        sums = {p: s for s, p in (line.rstrip("\n").split("  ", 1) for line in fh if line.strip())}
    found = []
    for f in sorted(os.listdir(DATA)):
        if not f.lower().endswith(".txt"):
            continue
        with open(os.path.join(DATA, f), newline="", encoding="utf-8", errors="replace") as fh:
            head = next(csv.reader(fh, delimiter="\t"), [])
        if all(c in head for c in COLS):
            assert sha(os.path.join(DATA, f)) == sums[f], "input hash"
            found.append(os.path.join(DATA, f))
    assert len(found) == 4, "table count"
    return found


def eligible(path):
    """(Position, LineageID) keys of the eligible families of one table."""
    seen, early, bad = collections.defaultdict(set), collections.defaultdict(set), set()
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh, delimiter="\t")
        head = next(r)
        ix = {c: head.index(c) for c in COLS}
        for row in r:
            key = (row[ix["Position"]], row[ix["LineageID"]])
            s = int(float(row[ix["Slice"]]))
            if s in seen[key]:
                bad.add(key)
            seen[key].add(s)
            if s <= N and row[ix["Area"]].strip() and row[ix["Mean2"]].strip() \
                    and int(float(row[ix["LastIndex"]])) == 0:
                early[key].add(s)
    full = set(range(1, N + 1))
    return [k for k, v in early.items() if k not in bad and v == full], len(seen)


def main():
    assert not os.path.exists(MAP), "map exists: a seal is never redrawn"
    strata, families = {}, {}
    for i, path in enumerate(tables(), 1):
        keys, families[f"T{i}"] = eligible(path)
        for pos, lin in keys:
            strata[f"T{i}:{pos}:{lin}"] = f"T{i}"
    sys.path.insert(0, HERE)
    import partitions  # noqa: PLC0415

    mp = partitions.balanced_split({u: 1 for u in strata}, SALT, strata)
    with open(MAP, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# Dryad families 2026-12-04: eligible families (window {N}), balanced_split salt {SALT}, "
                 "strata table, size 1\n")
        for u in sorted(mp):
            fh.write(f"{u}\t{mp[u]}\n")
    count = collections.Counter((strata[u], p) for u, p in mp.items())
    for t in sorted(families):
        print(t, "families", families[t], "eligible", sum(count[(t, p)] for p in PARTS),
              " ".join(f"{p} {count[(t, p)]}" for p in PARTS))
    print("ALL eligible", len(mp), " ".join(f"{p} {sum(count[(t, p)] for t in families)}" for p in PARTS))
    print("map_sha256", sha(MAP))


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        sys.exit(f"failed: {e}")
    except Exception as e:  # never echo a path or a field value
        sys.exit(f"failed: {type(e).__name__}")

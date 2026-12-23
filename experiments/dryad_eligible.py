"""Eligibility counts per table for data/dryad_s2t5t: structure only.

Tables are picked by their columns and labelled T1.. (with a family ID column) and
A1.. (archived, family = contiguous chain), in sorted file order. File names are
never printed. Identical archive members (same CRC) are counted once.

Prints, per table: families; families with key problems; families dead at start;
and for each window N and horizon H: eligible, resolved (reached H or ended by
death before H, not split), censored (left before H), unresolved (record ends
before H without such a code). No endpoint, no split, no measured value.
Usage: python -I experiments/dryad_eligible.py [DATA_DIR]
"""
import csv, io, os, sys, zipfile

WINDOWS = (50, 100, 200)
HORIZONS = (500, 1000, 2000)
TRACKED = ("Position", "LineageID", "Slice", "Area", "Mean2", "LastIndex")
ARCHIVED = ("Label", "Slice", "Area", "Mean", "PreviousCell", "LastIndex")
KEYS = ("families", "key_problem", "dead_at_start")


def summarise(rows):
    """rows: list of (slice, fields_present, code) for one family."""
    rows.sort()
    slices = [r[0] for r in rows]
    if len(set(slices)) != len(slices):
        return "key_problem"
    if rows[0][2] == 3 and rows[0][0] == 1:
        return "dead_at_start"
    end, code = slices[-1], 0
    for s, _, c in rows:
        if c:
            end, code = s, c
            break
    run = 0
    for s, present, _ in rows:
        if s != run + 1 or not present:
            break
        run = s
    return run, end, code


def add(tally, rows):
    tally["families"] += 1
    r = summarise(rows)
    if isinstance(r, str):
        tally[r] += 1
        return
    run, end, code = r
    for n in WINDOWS:
        if run < n or (code and end <= n):
            continue
        for h in HORIZONS:
            if end >= h or code in (2, 3):
                kind = "resolved"
            elif code == 4:
                kind = "censored"
            else:
                kind = "unresolved"
            t = tally[(n, h)]
            t["eligible"] += 1
            t[kind] += 1


def new_tally():
    t = {k: 0 for k in KEYS}
    for n in WINDOWS:
        for h in HORIZONS:
            t[(n, h)] = dict(eligible=0, resolved=0, censored=0, unresolved=0)
    return t


def count(reader, head, tracked):
    cols = TRACKED if tracked else ARCHIVED
    ix = {c: head.index(c) for c in cols}
    tally, bad = new_tally(), 0
    families, chain, last = {}, [], None
    for row in reader:
        try:
            s = int(float(row[ix["Slice"]]))
            code = int(float(row[ix["LastIndex"]]))
            present = bool(row[ix["Area"]].strip()) and bool(row[ix["Mean2" if tracked else "Mean"]].strip())
        except (ValueError, IndexError):
            bad += 1
            continue
        if tracked:
            families.setdefault((row[ix["Position"]], row[ix["LineageID"]]), []).append((s, present, code))
        else:
            label = row[ix["Label"]]
            if chain and (label != last[0] or s <= last[1] or row[ix["PreviousCell"]].strip() in ("0", "0.0")):
                add(tally, chain)
                chain = []
            chain.append((s, present, code))
            last = (label, s)
    if chain:
        add(tally, chain)
    for rows in families.values():
        add(tally, rows)
    return tally, bad


def report(name, tally, bad):
    print(f"{name}: " + " ".join(f"{k} {tally[k]}" for k in KEYS) + f" unreadable_rows {bad}")
    for n in WINDOWS:
        for h in HORIZONS:
            print(f"{name} N {n} H {h}: " + " ".join(f"{k} {v}" for k, v in tally[(n, h)].items()))


def tables(root):
    """Yield (tracked, header, reader) for each distinct table, tracked tables first."""
    names = sorted(os.listdir(root))
    for f in names:
        if f.lower().endswith(".txt"):
            with open(os.path.join(root, f), newline="", encoding="utf-8", errors="replace") as fh:
                r = csv.reader(fh, delimiter="\t")
                head = next(r, [])
                if all(c in head for c in TRACKED):
                    yield True, head, r
    seen = set()
    for f in names:
        if not f.lower().endswith(".zip"):
            continue
        with zipfile.ZipFile(os.path.join(root, f)) as z:
            members = [i for i in z.infolist() if not i.is_dir()]
            if len(members) != 1 or members[0].CRC in seen:
                continue
            with z.open(members[0]) as raw:
                r = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline=""), delimiter="\t")
                head = next(r, [])
                if all(c in head for c in ARCHIVED):
                    seen.add(members[0].CRC)
                    yield False, head, r


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dryad_s2t5t")
    done = {True: 0, False: 0}
    total = {True: new_tally(), False: new_tally()}
    for tracked, head, reader in tables(root):
        done[tracked] += 1
        name = f"{'T' if tracked else 'A'}{done[tracked]}"
        tally, bad = count(reader, head, tracked)
        report(name, tally, bad)
        for k, v in tally.items():
            if k in KEYS:
                total[tracked][k] += v
            else:
                for kk, vv in v.items():
                    total[tracked][k][kk] += vv
    for tracked, name in ((True, "ALL_T"), (False, "ALL_A")):
        report(name, total[tracked], 0)
    print(f"tables T {done[True]} A {done[False]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never echo a path or a field value
        sys.exit(f"failed: {type(e).__name__}")

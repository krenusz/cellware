"""Dedup check before proposing a Cellware candidate.

Usage: python dedup.py TERM [TERM ...]
Each TERM (name, paper DOI, deposit DOI, accession, set id) is searched,
case-insensitive, across the whole experiments/ tree (text files; data/, .git,
partition_maps/ and results*/ skipped so no partition or result rows print;
files over 5 MB are skipped with a WARNING line) and the Claude memory dir. For every COVERAGE.tsv hit the row's
id, status, novelty and question are printed, so "seen" can be judged per
question, not per dataset. Exit 0 = no hit anywhere (new), 1 = seen.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY = os.path.expanduser("~/.claude/projects/E--/memory")
SKIP_DIRS = {".git", ".venv", "data", "__pycache__", "node_modules", "partition_maps"}
SKIPPED = []
EXTS = {".md", ".tsv", ".json", ".py", ".txt", ".csv", ".yml", ".yaml"}
MAX_BYTES = 5_000_000


def iter_files(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith("results")]
        for f in filenames:
            p = os.path.join(dirpath, f)
            if os.path.splitext(f)[1].lower() not in EXTS:
                continue
            if os.path.getsize(p) > MAX_BYTES:
                SKIPPED.append(p)
                continue
            yield p


def coverage_rows(term):
    path = os.path.join(HERE, "COVERAGE.tsv")
    t = term.lower()
    with open(path, encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return [r for r in rows if any(t in (v or "").lower() for v in r.values())]


def search(term, roots):
    t = term.lower()
    hits = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for p in iter_files(root):
            if os.path.basename(p) == "dedup.py":
                continue
            try:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    for i, line in enumerate(fh, 1):
                        if t in line.lower():
                            hits.append((p, i, line.strip()[:160]))
            except OSError:
                pass
    return hits


def rel(f):
    try:
        return os.path.relpath(f, HERE)
    except ValueError:
        return f.replace(MEMORY, "memory")


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    seen_any = False
    for term in argv:
        hits = search(term, [HERE, MEMORY])
        cov = coverage_rows(term)
        def rank(f):
            b = os.path.basename(f)
            for i, k in enumerate(("COVERAGE", "RETRO", "EXPERIMENT_LOG", "FOCUS", "WRITEUP", "SCREEN", "feedback_", "project_")):
                if b.startswith(k):
                    return (i, b)
            return (99, b)
        files = sorted({h[0] for h in hits}, key=rank)
        verdict = "SEEN" if hits else "NEW"
        seen_any |= bool(hits)
        print(f"== {term}: {verdict} ({len(hits)} lines in {len(files)} files)")
        for r in cov:
            print(f"   COVERAGE {r.get('id')} [{r.get('status')}/{r.get('novelty')}]: {(r.get('question') or '')[:200]}")
        for f in files[:12]:
            first = next(h for h in hits if h[0] == f)
            print(f"   {rel(f)}:{first[1]}  {first[2]}")
        if len(files) > 12:
            print(f"   ... {len(files) - 12} more files")
    for p in sorted(set(SKIPPED)):
        print(f"WARNING: skipped (> {MAX_BYTES // 1_000_000} MB, not searched): {rel(p)}")
    return 1 if seen_any else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

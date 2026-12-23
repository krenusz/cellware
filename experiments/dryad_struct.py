"""Structure-only inventory of data/dryad_s2t5t (no values, no statistics).

Unzips any .zip in place (once), writes SHA256SUMS, and prints per file: name, bytes,
and for tables (csv/tsv/txt/xlsx) the column names, row count and number of distinct
values per column. Cell values are never printed.
Usage: python -I experiments/dryad_struct.py [DATA_DIR]
"""
import csv, hashlib, os, sys, zipfile

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dryad_s2t5t")

for z in [f for f in os.listdir(root) if f.lower().endswith(".zip")]:
    zipfile.ZipFile(os.path.join(root, z)).extractall(root)

files = []
for d, _, fs in os.walk(root):
    for f in fs:
        if f != "SHA256SUMS":
            files.append(os.path.join(d, f))
files.sort()

sums, total = [], 0
for p in files:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    rel = os.path.relpath(p, root).replace("\\", "/")
    sums.append(f"{h.hexdigest()}  {rel}")
    total += os.path.getsize(p)
open(os.path.join(root, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
print(f"files {len(files)} bytes {total}")


def table_rows(p):
    ext = p.lower().rsplit(".", 1)[-1]
    if ext in ("csv", "tsv", "txt", "tab"):
        with open(p, newline="", encoding="utf-8", errors="replace") as fh:
            sample = fh.read(65536); fh.seek(0)
            delim = "\t" if sample.count("\t") > sample.count(",") else ","
            yield from csv.reader(fh, delimiter=delim)
    elif ext in ("xlsx", "xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True)
        for ws in wb.worksheets:
            yield ["#sheet", ws.title]
            for r in ws.iter_rows(values_only=True):
                yield ["" if v is None else str(v) for v in r]


for p in files:
    rel = os.path.relpath(p, root).replace("\\", "/")
    print(f"\n== {rel} bytes {os.path.getsize(p)}")
    try:
        header, n, distinct = None, 0, None
        for row in table_rows(p):
            if row[:1] == ["#sheet"]:
                if header is not None:
                    print("  rows", n, "distinct", [len(s) for s in distinct])
                print("  sheet", row[1]); header, n, distinct = None, 0, None
                continue
            if header is None:
                header = row; distinct = [set() for _ in row]
                print("  columns", header)
                continue
            n += 1
            for i, v in enumerate(row[:len(distinct)]):
                if len(distinct[i]) <= 100000:
                    distinct[i].add(v)
        if header is not None:
            print("  rows", n, "distinct", [len(s) for s in distinct])
    except Exception as e:
        print("  not a readable table:", type(e).__name__)

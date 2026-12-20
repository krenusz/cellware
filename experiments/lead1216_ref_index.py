"""LEAD-1216-M5N: deterministic transcript file and kallisto index from RefSeq 103.

Pre-registration: EXPERIMENT_LOG.md, section LEAD-1216-M5N. Annotation and genome only; no read, no expression value.
No gene name is printed or written. Amendment 2: every registered total is a hard stop, and the finished index is tested
with pieces of its own transcripts (91 letters, a new piece every 61 letters, so every 31-letter word is inside a piece).

    uv run python -I -X utf8 experiments/lead1216_ref_index.py selftest
    uv run python -I -X utf8 experiments/lead1216_ref_index.py count               # local, annotation only
    python -I experiments/lead1216_ref_index.py build experiments/results_lead1216/ref_index_a.json   # Actions, Linux
    uv run python -I -X utf8 experiments/lead1216_ref_index.py compare             # local, after both builds
"""

import gzip
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import Counter
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "experiments/results_lead1216"
REF = ROOT / "data/lead1216_ref_meta/refseq103"
GTF = REF / "GCF_003339765.1_Mmul_10_genomic.gtf.gz"
MAP = REF / "name_to_geneid.tsv"
MAP_SHA = "0b8eb3ee2919f190baea8cdc5a19e965bfe3468d5d1b8a3ddee613db664e3144"
OUT_COUNT = RES / "ref_index_count_2026-12-20.json"
OUT_A, OUT_B = RES / "ref_index_a.json", RES / "ref_index_b.json"
OUT_COMPARE = RES / "ref_index_compare_2026-12-20.json"

NCBI = "https://ftp.ncbi.nlm.nih.gov/genomes/all/annotation_releases/9544/103/GCF_003339765.1_Mmul_10/"
KB = ("https://files.pythonhosted.org/packages/8d/83/cff389c2ff7f934d6fb6d131122eb92b8b0d1532dd8e6736dfb995ea181a/"
      "kb_python-0.31.0.tar.gz")
# name -> (url, algorithm, expected hash)
FETCH = {
    "annotation.gtf.gz": (NCBI + GTF.name, "sha256", "2fe11d44f5e3978959f73fbbbc5122dd70a124135a4643630b814e1c5c04ef74"),
    "genome.fna.gz": (NCBI + "GCF_003339765.1_Mmul_10_genomic.fna.gz", "md5", "58462b2760f47a97ab82bf87987ba151"),
    "kb.tar.gz": (KB, "sha256", "693d69a13886224f5a785fd05327ad5aeaf4483a1c4d3f529f208864891631b3"),
}
BINARIES = {
    "kallisto": ("kb_python/bins/linux/kallisto/kallisto", "468279d9babd8293ce6751d636685a5ef66c4201"),
    "bustools": ("kb_python/bins/linux/bustools/bustools", "5fe37e589a044578e708b7a5b77256f055c37614"),
}
K = 31
CLIP = 10
PIECE = 91
STEP = PIECE - K + 1
LAYOUT = "0,0,16:0,16,28:1,0,0"  # barcode (here: transcript number), UMI, cDNA
# registered totals (EXPERIMENT_LOG, LEAD-1216-M5N recount under amendment 1)
EXPECTED = {
    "rows": {"exon_rows": 1016515, "exon_rows_linked_by_gene_id": 37, "exon_rows_without_geneid": 37, "gene_rows": 40307},
    "contigs_with_transcripts": 407,
    "transcripts": 88315,
    "genes_with_transcripts": 34640,
    "genes_with_transcripts_but_no_gene_row": 0,
    "genes_without_exon_rows": {"pseudogene": 5664},
    "transcript_ids_on_several_contigs_or_strands": 0,
    "transcript_ids_with_several_geneids": 0,
    "overlapping_exons": {"transcripts": 0, "transcripts_with_a_repeated_exon": 0},
    "transcripts_under_31_nt": 928,
    "genes_with_no_transcript_of_31_nt": 0,
}
EXPECTED_MAP = {  # only where the frozen map is at hand (local count)
    "frozen_map_genes": 34093,
    "frozen_map_genes_without_exon_rows": {},
    "frozen_map_genes_with_a_transcript_of_31_nt": 34093,
}
ATTR = re.compile(r'\s*(\w+) "((?:[^"\\]|\\.)*)";')
COMPLEMENT = str.maketrans("ACGTUMRWSYKVHDBN", "TGCAAKYWSRMBDHVN")
NON_ACGT = re.compile("[^ACGT]")


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def attributes(text):
    attrs, pos = {}, 0
    while m := ATTR.match(text, pos):
        attrs.setdefault(m.group(1), []).append(m.group(2))
        pos = m.end()
    if text[pos:].strip():
        raise SystemExit("annotation row with an attribute text that does not parse")
    return attrs


def add(groups, gid, place):
    contig, strand, name, span = place
    groups.setdefault(contig, {}).setdefault((name, gid, strand), []).append(span)


def read_transcripts(path):
    """{contig: {(transcript_id, GeneID, strand): [(start, end)]}}, {GeneID: biotypes} from gene rows, row counts."""
    groups, genes, owners, loose, seen = {}, {}, {}, [], Counter()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) != 9:
                raise SystemExit("annotation row without 9 columns")
            if cols[2] not in ("gene", "exon"):
                continue
            attrs = attributes(cols[8])
            ids = {v.split(":", 1)[1] for v in attrs.get("db_xref", []) if v.startswith("GeneID:")}
            if len(ids) > 1 or any(not i.isdigit() for i in ids):
                raise SystemExit("row with several or non-numeric GeneIDs")
            gid = next(iter(ids), None)
            seen[f"{cols[2]}_rows"] += 1
            if cols[2] == "gene":
                if gid is None:
                    seen["gene_rows_without_geneid"] += 1
                    continue
                genes.setdefault(gid, set()).update(attrs.get("gene_biotype", []))
                for local in attrs.get("gene_id", []):
                    owners.setdefault(local, set()).add(gid)
                continue
            names = {v for v in attrs.get("transcript_id", []) if v}
            if len(names) != 1:
                seen["exon_rows_without_one_transcript_id"] += 1
                continue
            if cols[6] not in "+-":
                raise SystemExit("exon row without a strand")
            if not 1 <= int(cols[3]) <= int(cols[4]):
                raise SystemExit("exon row with reversed coordinates")
            place = cols[0], cols[6], next(iter(names)), (int(cols[3]), int(cols[4]))
            if gid is None:  # amendment 1: linked through gene_id once all gene rows are read
                seen["exon_rows_without_geneid"] += 1
                loose.append((attrs.get("gene_id", []), place))
            else:
                add(groups, gid, place)
    for local, place in loose:
        found = owners.get(local[0], ()) if len(local) == 1 else ()
        if len(found) == 1:
            seen["exon_rows_linked_by_gene_id"] += 1
            add(groups, next(iter(found)), place)
    for contig in groups.values():
        for exons in contig.values():
            exons.sort()
    return groups, genes, seen


def overlapping(exons):
    return any(b[0] <= a[1] for a, b in pairwise(exons))


def ordered(contig):
    return sorted(contig.items(), key=lambda kv: (kv[1][0][0], max(e for _, e in kv[1]), kv[0][2], kv[0][0], int(kv[0][1])))


def tally_biotypes(genes, ids):
    return dict(sorted(Counter("|".join(sorted(genes.get(g, ()))) or "none" for g in ids).items()))


def read_map(path):
    if digest(path) != MAP_SHA:
        raise SystemExit("frozen map hash differs")
    return {line.rstrip("\n").split("\t")[2] for line in open(path, encoding="utf-8").readlines()[1:]}


def count_summary(gtf_path, mapped):
    groups, genes, seen = read_transcripts(gtf_path)
    lengths, places, owners = {}, {}, {}
    overlaps = Counter()
    for contig, members in groups.items():
        for (name, gid, strand), exons in members.items():
            lengths.setdefault(gid, []).append(sum(e - s + 1 for s, e in exons))
            places.setdefault(name, set()).add((contig, strand))
            owners.setdefault(name, set()).add(gid)
            if overlapping(exons):
                overlaps["transcripts"] += 1
                overlaps["transcripts_with_a_repeated_exon"] += len(set(exons)) < len(exons)
    without = set(genes) - set(lengths)
    long_enough = {g for g, v in lengths.items() if max(v) >= K}
    return {
        "rows": dict(sorted(seen.items())),
        "contigs_with_transcripts": len(groups),
        "transcripts": sum(map(len, groups.values())),
        "genes_with_transcripts": len(lengths),
        "genes_with_transcripts_but_no_gene_row": len(set(lengths) - set(genes)),
        "genes_without_exon_rows": tally_biotypes(genes, without),
        "transcript_ids_on_several_contigs_or_strands": sum(len(v) > 1 for v in places.values()),
        "transcript_ids_with_several_geneids": sum(len(v) > 1 for v in owners.values()),
        "overlapping_exons": {k: overlaps[k] for k in ("transcripts", "transcripts_with_a_repeated_exon")},
        "transcripts_under_31_nt": sum(n < K for v in lengths.values() for n in v),
        "genes_with_no_transcript_of_31_nt": len(set(lengths) - long_enough),
        "frozen_map_genes": len(mapped),
        "frozen_map_genes_without_exon_rows": tally_biotypes(genes, mapped & without),
        "frozen_map_genes_with_a_transcript_of_31_nt": len(mapped & long_enough),
    }


def check_totals(summary, expected=EXPECTED):
    wrong = sorted(k for k, v in expected.items() if summary[k] != v)
    if wrong:
        raise SystemExit("totals differ from the registered ones: " + ", ".join(wrong))


def usable_part(spliced):
    return spliced.rstrip("A") if spliced.endswith("A" * CLIP) else spliced


def pieces(sequence):
    """Pieces that together hold every 31-letter word without an ambiguous letter."""
    for run in re.finditer(rf"[ACGT]{{{K},}}", sequence):
        text = run.group()
        for start in range(0, max(1, len(text) - K + 1), STEP):
            if len(text) - start >= K:
                yield text[start:start + PIECE]


def contigs(path):
    name, parts = None, []
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts).upper()
                name, parts = line[1:].split()[0], []
            else:
                parts.append(line.strip())
    if name is not None:
        yield name, "".join(parts).upper()


def write_transcripts(gtf_path, genome_path, fasta_path, table_path):
    groups, genes, seen = read_transcripts(gtf_path)
    if seen["exon_rows_without_one_transcript_id"] or seen["exon_rows_without_geneid"] != seen["exon_rows_linked_by_gene_id"]:
        raise SystemExit("exon row that cannot be assigned to one transcript and one GeneID")
    left, stats, emitted, number, met = set(groups), Counter(), set(), 0, set()
    with (open(fasta_path, "w", encoding="ascii", newline="\n") as fasta,
          open(table_path, "w", encoding="utf-8", newline="\n") as table):
        for contig, sequence in contigs(genome_path):
            if contig in met:
                raise SystemExit("contig twice in the genome file")
            met.add(contig)
            if contig not in left:
                continue
            left.remove(contig)
            for (_, gid, strand), exons in ordered(groups[contig]):
                if overlapping(exons):
                    raise SystemExit("overlapping exons inside one transcript")
                if exons[0][0] < 1 or exons[-1][1] > len(sequence):
                    raise SystemExit("exon outside its contig")
                spliced = "".join(sequence[s - 1:e] for s, e in exons)
                if strand == "-":
                    spliced = spliced.translate(COMPLEMENT)[::-1]
                number += 1
                fasta.write(f">T{number:07d}\n{spliced}\n")
                table.write(f"T{number:07d}\t{gid}\n")
                usable = usable_part(spliced)
                odd = len(NON_ACGT.findall(spliced))
                stats["clipped_poly_a"] += spliced.endswith("A" * CLIP)
                stats["transcripts_with_non_acgt"] += odd > 0
                stats["non_acgt_letters"] += odd
                stats["transcripts_under_31_nt_after_clipping"] += len(usable) < K
                stats["transcript_letters"] += len(spliced)
                if next(pieces(usable), None):
                    emitted.add(gid)
    if left:
        raise SystemExit("contig of the annotation missing from the genome file")
    keys = ("clipped_poly_a", "transcripts_with_non_acgt", "non_acgt_letters", "transcripts_under_31_nt_after_clipping",
            "transcript_letters")
    return {"transcripts": number, "rows": dict(sorted(seen.items())), **{k: stats[k] for k in keys},
            "genes_emitted": len(emitted), "biotype_emitted": tally_biotypes(genes, emitted),
            "emitted_geneids": sorted(map(int, emitted))}


def fetch(folder):
    out = {}
    for name, (url, algorithm, expected) in FETCH.items():
        with urllib.request.urlopen(url, timeout=120) as r, open(folder / name, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        if digest(folder / name, algorithm) != expected:
            raise SystemExit(f"download differs from the recorded hash: {name}")
        out[name] = {"bytes": (folder / name).stat().st_size, "sha256": digest(folder / name)}
    return out


def extract_binaries(archive, folder):
    out = {}
    with tarfile.open(archive) as tar:
        for name, (suffix, blob) in BINARIES.items():
            members = [m for m in tar.getmembers() if m.isfile() and m.name.split("/", 1)[-1] == suffix]
            if len(members) != 1:
                raise SystemExit(f"{name} not found once in the package")
            data = tar.extractfile(members[0]).read()
            if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != blob:
                raise SystemExit(f"{name} differs from the recorded git blob")
            (folder / name).write_bytes(data)
            (folder / name).chmod(0o755)
            out[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return out


def read_fasta(path):
    with open(path, encoding="ascii") as f:
        for name in f:
            yield name[1:].strip(), next(f).strip()


def probes(_, sequence):
    """(text, must return its transcript). A clipped transcript also gets its raw last 31 letters, which must not return it."""
    usable = usable_part(sequence)
    for piece in pieces(usable):
        yield piece, True
    tail = sequence[-K:]
    if usable != sequence and len(tail) == K and not NON_ACGT.search(tail) and tail not in usable:
        yield tail, False


def write_probes(fasta, barcode_path, cdna_path, make):
    """One read pair per probe; barcode = 2 * transcript position + (1 if it must not return the transcript), in base 4."""
    sent = Counter()
    with open(barcode_path, "w", newline="\n") as r1, open(cdna_path, "w", newline="\n") as r2:
        for position, (_, sequence) in enumerate(read_fasta(fasta)):
            for text, good in make(position, sequence):
                number = 2 * position + (not good)
                barcode = "".join("ACGT"[number >> 2 * i & 3] for i in reversed(range(16)))
                r1.write(f"@r\n{barcode}ACGTACGTACGT\n+\n{'F' * 28}\n")
                r2.write(f"@r\n{text}\n+\n{'F' * len(text)}\n")
                sent[number] += 1
    return sent


def read_probes(text_lines, class_lines, table, sent):
    """What the index returns for the probes, and (descriptive) the genes with a probe that only they explain."""
    pairs, returned = Counter(), Counter()
    for line in text_lines:
        barcode, _, ec, count = line.split()[:4]
        number = 0
        for letter in barcode:
            number = number * 4 + "ACGT".index(letter)
        if len(barcode) != 16 or int(count) < 1 or number not in sent:
            raise RuntimeError("read record that was never sent")
        pairs[int(ec), number] += int(count)
        returned[number] += int(count)
    if any(n > sent[number] for number, n in returned.items()):
        raise RuntimeError("more reads returned than sent")
    by_class = {}
    for (ec, number), count in pairs.items():
        by_class.setdefault(ec, []).append((number, count))
    own, genes_alone, left = Counter(), set(), set(by_class)
    for line in class_lines:
        ec, members = line.split()
        if int(ec) not in by_class:
            continue
        left.discard(int(ec))
        members = set(map(int, members.split(",")))
        if min(members) < 0 or max(members) >= len(table):
            raise RuntimeError("transcript position outside the table")
        genes = {table[m][1] for m in members}
        for number, count in by_class[int(ec)]:
            if number >> 1 in members:
                own[number] += count
                if len(genes) == 1:
                    genes_alone |= genes
    if left:
        raise RuntimeError("read class missing from the class table")
    good, bad = {n >> 1 for n in sent if not n & 1}, {n >> 1 for n in sent if n & 1}
    found, wrong = {n >> 1 for n in own if not n & 1}, {n >> 1 for n in own if n & 1}
    return {"probes_sent": sum(n for k, n in sent.items() if not k & 1),
            "probes_that_return_their_transcript": sum(n for k, n in own.items() if not k & 1),
            "transcripts_expected": len(good), "transcripts_found": len(found),
            "transcripts_expected_but_not_found": len(good - found),
            "clipped_transcripts_probed": len(bad), "clipped_transcripts_returned_by_their_raw_end": len(wrong),
            "emitted_geneids": sorted({int(table[i][1]) for i in found}),
            "countable_geneids": sorted(map(int, genes_alone))}


def run_tool(command, tmp, log):
    run = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    log[Path(command[0]).name + " " + command[1]] = {
        "exit_code": run.returncode, "log": [s.replace(str(tmp), "<tmp>") for s in run.stderr.splitlines() if s.strip()][-30:]}
    if run.returncode:
        raise RuntimeError(f"{command[1]} failed")
    return run


def test_index(tools, index, fasta, table_path, folder, log, make=probes):
    """Send the probes through the pinned binaries, with the strand setting of the real counting step."""
    folder.mkdir()
    table = [line.split() for line in open(table_path, encoding="utf-8")]
    if [name for name, _ in read_fasta(fasta)] != [name for name, _ in table]:
        raise RuntimeError("transcript file and table differ")
    sent = write_probes(fasta, folder / "r1.fastq", folder / "r2.fastq", make)
    out = folder / "bus"
    run_tool([tools / "kallisto", "bus", "-i", index, "-o", out, "-x", LAYOUT, "--fr-stranded", "-t", "1",
              folder / "r1.fastq", folder / "r2.fastq"], folder, log)
    run_tool([tools / "bustools", "text", "-o", folder / "bus.txt", out / "output.bus"], folder, log)
    if (out / "transcripts.txt").read_text().split() != [name for name, _ in table]:
        raise RuntimeError("the index holds other transcripts than the table")
    with open(folder / "bus.txt") as text, open(out / "matrix.ec") as classes:
        found = read_probes(text, classes, table, sent)
    if found["transcripts_expected_but_not_found"] or found["clipped_transcripts_returned_by_their_raw_end"]:
        raise RuntimeError("the index returns other transcripts than predicted: "
                           + json.dumps({k: v for k, v in found.items() if not k.endswith("geneids")}))
    return found


def check_index_log(text, stats):
    """The tool's own counts of clipped tails and replaced letters against the predicted ones."""
    if f"k-mer length: {K}" not in text:
        raise RuntimeError("the index log has another form than expected")
    clipped = re.search(r"from (\d+) target sequences", text)
    replaced = re.search(r"replaced (\d+) non-ACGUT", text)
    seen = {"clipped_poly_a": int(clipped[1]) if clipped else 0, "non_acgt_letters": int(replaced[1]) if replaced else 0}
    if any(seen[k] != stats[k] for k in seen):
        raise RuntimeError(f"clipping or letter replacement differs from the prediction: {seen}")
    return seen


def edge_cases():
    """Small set at the limits of the clipping, length and N rules, with the number of 31-letter windows that the index must
    return, written by hand: they are the first ones of each sequence, and every later window must not be returned."""
    rng = random.Random(0)

    def text(n):
        return "".join(rng.choice("ACGT") for _ in range(n - 1)) + "C"

    return [(text(200), 170), (text(30), 0), (text(31), 1), (text(32), 2), (text(31) + "A" * 9, 10), (text(31) + "A" * 10, 1),
            (text(30) + "A" * 10, 0), (text(30) + "A" * 9, 9), (text(25) + "A" * 40, 0), (text(30) + "N" + text(30), 0),
            (text(31) + "N" + text(20), 1), (text(300) + "A" * 25, 270), (text(152), 122)]


def edge_probes(position, sequence):
    """Every raw window without an N; a sequence under 31 letters is sent with one more letter. Independent of usable_part."""
    good = edge_cases()[position][1]
    padded = sequence + "G" * (K - len(sequence))
    for i in range(len(padded) - K + 1):
        if "N" not in padded[i:i + K]:
            yield padded[i:i + K], i < good


def test_edges(tools, folder, log):
    folder.mkdir()
    cases = edge_cases()
    fasta, table, index = folder / "edge.fa", folder / "edge.tsv", folder / "edge.idx"
    fasta.write_text("".join(f">T{i:07d}\n{s}\n" for i, (s, _) in enumerate(cases, 1)), newline="\n")
    table.write_text("".join(f"T{i:07d}\t{i}\n" for i in range(1, len(cases) + 1)), newline="\n")
    run = run_tool([tools / "kallisto", "index", "-k", str(K), "-t", "1", "-T", folder / "kt", "-i", index, fasta], folder, log)
    check_index_log(run.stderr, {"clipped_poly_a": 4, "non_acgt_letters": 2})
    found = test_index(tools, index, fasta, table, folder / "reads", log, edge_probes)
    windows = sum(n for _, n in cases)
    if found["probes_sent"] != windows or found["probes_that_return_their_transcript"] != windows:
        raise RuntimeError("a window at the limit behaves differently")
    return {"cases": len(cases), "windows_returned": windows, "pass": True}


def build(out_path):
    import resource  # Linux only

    started, result = time.time(), {"step": "LEAD-1216-M5N: transcript index", "step_stopped": True, "logs": {}}
    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            build_steps(Path(tmp), result, started)
        result["step_stopped"] = False
    except (Exception, SystemExit) as error:
        result["stop_reason"] = f"{type(error).__name__}: {error}"[:600]
    result["peak_memory_gb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2, 2)
    result["seconds"] = round(time.time() - started)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("geneids")}, indent=1))
    if result["step_stopped"]:
        raise SystemExit("step stopped")


def build_steps(tmp, result, started):
    result["downloads"] = fetch(tmp)
    result["binaries"] = extract_binaries(tmp / "kb.tar.gz", tmp)
    result["kallisto_version"] = run_tool([tmp / "kallisto", "version"], tmp, result["logs"]).stdout.strip()
    result["logs"]["edge"] = {}
    result["edge_test"] = test_edges(tmp, tmp / "edge", result["logs"]["edge"])
    check_totals(count_summary(tmp / "annotation.gtf.gz", set()))
    fasta, table, index = tmp / "transcripts.fa", tmp / "t2g.tsv", tmp / "index.idx"
    result.update(write_transcripts(tmp / "annotation.gtf.gz", tmp / "genome.fna.gz", fasta, table))
    predicted = result.pop("emitted_geneids")
    result["transcripts_sha256"], result["table_sha256"] = digest(fasta), digest(table)
    result["seconds_before_index"] = round(time.time() - started)
    clock = time.time()
    run = run_tool([tmp / "kallisto", "index", "-k", str(K), "-t", "1", "-T", tmp / "kt", "-d", tmp / "genome.fna.gz",
                    "-i", index, fasta], tmp, result["logs"])
    result["index_seconds"] = round(time.time() - clock)
    result["index_bytes"], result["index_sha256"] = index.stat().st_size, digest(index)
    result["index_log_counts"] = check_index_log(run.stderr, result)
    look = run_tool([tmp / "kallisto", "inspect", index], tmp, result["logs"])
    result["inspect"] = [s for s in (look.stdout + look.stderr).splitlines() if s.strip()][:20]
    clock = time.time()
    result.update(test_index(tmp, index, fasta, table, tmp / "reads", result["logs"]))
    result["index_test_seconds"] = round(time.time() - clock)
    result["genes_emitted"], result["genes_countable"] = len(result["emitted_geneids"]), len(result["countable_geneids"])
    result["free_disk_gb_at_end"] = round(shutil.disk_usage(tmp).free / 1024**3, 1)
    if result["emitted_geneids"] != predicted:
        raise RuntimeError("genes returned by the index differ from the predicted ones")


def compare_results(a, b, mapped):
    keys = ("downloads", "binaries", "kallisto_version", "transcripts_sha256", "table_sha256", "index_sha256",
            "emitted_geneids", "countable_geneids")
    same = {k: a.get(k) is not None and a.get(k) == b.get(k) for k in keys}
    finished = all(x.get("step_stopped") is False for x in (a, b))
    result = {"same": same, "both_builds_finished": finished, "step_stopped": not (finished and all(same.values())),
              "hashes": {k: a.get(k) for k in keys[3:6]}, "frozen_map_genes": len(mapped)}
    for name in ("emitted", "countable"):
        ids = set(map(str, a.get(name + "_geneids") or ()))
        result |= {f"genes_{name}": len(ids), f"frozen_map_genes_{name}": len(mapped & ids),
                   f"frozen_map_genes_not_{name}": len(mapped - ids)}
    if not mapped or result["frozen_map_genes_not_emitted"]:  # every gene of the frozen map must be in the finished index
        result["step_stopped"] = True
    return result


def save(path, result):
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


def count():
    if digest(GTF) != FETCH["annotation.gtf.gz"][2]:
        raise SystemExit("annotation hash differs")
    summary = count_summary(GTF, read_map(MAP))
    save(OUT_COUNT, {"step": "LEAD-1216-M5N: annotation counts", **summary})
    check_totals(summary, EXPECTED | EXPECTED_MAP)


def compare():
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (OUT_A, OUT_B))
    result = compare_results(a, b, read_map(MAP))
    save(OUT_COMPARE, {"step": "LEAD-1216-M5N: two-runner comparison", **result})
    if result["step_stopped"]:
        raise SystemExit("step stopped")


def selftest():
    def row(contig, feature, start, end, strand, gid, tid, local="x"):
        xref = f'db_xref "GeneID:{gid}"; ' if gid else ""
        attrs = f'gene_id "{local}"; transcript_id "{tid}"; {xref}gene_biotype "b"; '
        return "\t".join([contig, "s", feature, str(start), str(end), ".", strand, ".", attrs])

    c1 = "ACGTTGCAAC" * 20
    c2 = "ggattcagnc" * 5 + "A" * 12
    rows = [
        "#header",
        row("c2", "gene", 1, 62, "+", 5, ""), row("c2", "exon", 11, 62, "+", 5, "t1"),  # poly-A end, one N per 10
        row("c1", "gene", 1, 100, "+", 1, ""), row("c1", "gene", 1, 100, "-", 2, ""),
        row("c1", "gene", 120, 130, "+", 3, ""), row("c1", "gene", 150, 180, "+", 4, ""),
        row("c1", "exon", 61, 80, "+", 1, "t1"), row("c1", "exon", 1, 20, "+", 1, "t1"),  # exons out of order
        row("c1", "exon", 51, 70, "-", 2, "t2"), row("c1", "exon", 5, 24, "-", 2, "t2"),
        row("c1", "exon", 120, 130, "+", 3, "t3"),  # short; gene 4 has no exon row
        row("c2", "exon", 1, 40, "-", None, "t6", "m"), row("c2", "gene", 1, 40, "-", 6, "", "m"),
    ]

    def packed(path, text):
        with gzip.open(path, "wt", newline="") as f:
            f.write(text)
        return path

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        gtf = packed(tmp / "a.gz", "\n".join(rows) + "\n")
        genome = packed(tmp / "g.gz", f">c1 text\n{c1[:70]}\n{c1[70:]}\n>c0\nAC\n>c2\n{c2}\n")
        summary = count_summary(gtf, {"1", "3", "4"})
        assert summary["transcripts"] == 5 and summary["genes_with_transcripts"] == 5
        assert summary["genes_without_exon_rows"] == {"b": 1} and summary["frozen_map_genes_without_exon_rows"] == {"b": 1}
        assert summary["transcript_ids_on_several_contigs_or_strands"] == 1
        assert summary["transcript_ids_with_several_geneids"] == 1
        assert summary["transcripts_under_31_nt"] == 1 and summary["frozen_map_genes_with_a_transcript_of_31_nt"] == 1
        assert summary["overlapping_exons"]["transcripts"] == 0 and summary["rows"]["exon_rows_without_geneid"] == 1
        assert summary["rows"]["exon_rows_linked_by_gene_id"] == 1

        res = write_transcripts(gtf, genome, tmp / "t.fa", tmp / "t.tsv")
        lines = (tmp / "t.fa").read_text().splitlines()
        assert lines[::2] == [">T0000001", ">T0000002", ">T0000003", ">T0000004", ">T0000005"]
        assert lines[1] == c1[0:20] + c1[60:80]
        pairs = {"A": "T", "C": "G", "G": "C", "T": "A"}
        assert lines[3] == "".join(pairs[x] for x in reversed(c1[4:24] + c1[50:70]))
        assert lines[7] == "".join({**pairs, "N": "N"}[x] for x in reversed(c2[:40].upper()))
        assert lines[9] == c2[10:].upper()
        table = [x.split("\t") for x in (tmp / "t.tsv").read_text().splitlines()]
        assert table == [[f"T000000{i}", g] for i, g in enumerate("12365", 1)]
        assert res["emitted_geneids"] == [1, 2] and res["clipped_poly_a"] == 1 and res["non_acgt_letters"] == 8
        assert res["transcripts_under_31_nt_after_clipping"] == 1
        first = digest(tmp / "t.fa")
        shuffled = packed(tmp / "b.gz", "\n".join(rows[:1] + rows[:0:-1]) + "\n")
        write_transcripts(shuffled, genome, tmp / "t.fa", tmp / "t.tsv")
        assert digest(tmp / "t.fa") == first

        def stops(extra, genome_path=genome):
            bad = packed(tmp / "bad.gz", "\n".join([*rows, extra]) + "\n")
            try:
                write_transcripts(bad, genome_path, tmp / "u.fa", tmp / "u.tsv")
            except SystemExit:
                return True
            return False

        assert stops(row("c1", "exon", 15, 30, "+", 1, "t1"))  # overlap
        assert stops(row("c1", "exon", 190, 201, "+", 9, "t9"))  # outside the contig
        assert stops(row("c9", "exon", 1, 5, "+", 9, "t9"))  # contig missing
        assert stops(row("c1", "exon", 160, 170, "+", None, "t4"))  # gene_id shared by several GeneIDs
        assert stops(row("c1", "exon", 160, 170, "+", 4, ""))  # no transcript_id
        assert stops(row("c1", "exon", 170, 160, "+", 4, "t4"))  # reversed
        assert not stops(row("c1", "exon", 160, 170, "+", 4, "t4"))
        twice = packed(tmp / "w.gz", f">c1\n{c1}\n>c2\n{c2}\n>c2\n{c2}\n")
        assert stops(row("c1", "exon", 160, 170, "+", 4, "t4"), twice)
        try:
            check_totals(summary)
            raise AssertionError("wrong totals accepted")
        except SystemExit as error:
            assert "transcripts" in str(error)

        # pieces: every 31-letter word without an N is inside one, none is shorter than 31
        for position, (text, good) in enumerate(edge_cases()):
            got = list(pieces(usable_part(text)))
            words = {text[i:i + K] for i in range(len(usable_part(text)) - K + 1)}
            words = {w for w in words if "N" not in w}
            assert {x[i:i + K] for x in got for i in range(len(x) - K + 1)} == words and len(words) == good
            assert all(K <= len(x) <= PIECE for x in got)
            sent = list(edge_probes(position, text))
            assert {x for x, ok in sent if ok} == words and not words & {x for x, ok in sent if not ok}
            clipped = len(usable_part(text)) < len(text)
            assert [ok for _, ok in probes(0, text)] == [True] * len(got) + [False] * clipped
        assert sum(len(usable_part(x)) < len(x) for x, _ in edge_cases()) == 4
        assert list(probes(0, "A" * 40 + "C" + "A" * 31)) == [("A" * 40 + "C", True)]  # the raw end is also inside
        (tmp / "e.fa").write_text(">T1\n" + "ACGTC" * 30 + "\n>T2\nACGT\n>T3\n" + "GATTC" * 10 + "A" * 12 + "\n")
        assert write_probes(tmp / "e.fa", tmp / "1.fq", tmp / "2.fq", probes) == {0: 2, 4: 1, 5: 1}
        reads = (tmp / "1.fq").read_text().splitlines()[1::4]
        assert [x[:16] for x in reads] == ["A" * 16, "A" * 16, "A" * 14 + "CA", "A" * 14 + "CC"]
        assert {len(x) for x in reads} == {28}

    names = [["T1", "10"], ["T2", "20"], ["T3", "30"]]
    first, third, tail = "A" * 16, "A" * 14 + "CA", "A" * 14 + "CC"
    classes, sent = ["0\t0", "1\t1", "7\t0,2"], Counter({0: 3, 4: 1, 5: 1})
    got = read_probes([f"{first}\tAC\t0\t2", f"{first}\tAC\t7\t1", f"{third}\tAC\t7\t1", f"{tail}\tAC\t1\t1"],
                      classes, names, sent)
    assert got["probes_that_return_their_transcript"] == got["probes_sent"] == 4
    assert got["emitted_geneids"] == [10, 30] and got["countable_geneids"] == [10]
    assert got["transcripts_expected_but_not_found"] == got["clipped_transcripts_returned_by_their_raw_end"] == 0
    got = read_probes([f"{third}\tAC\t0\t1", f"{tail}\tAC\t7\t1"], classes, names, sent)
    assert got["transcripts_expected_but_not_found"] == 2 and got["clipped_transcripts_returned_by_their_raw_end"] == 1
    for lines, table in (([f"{'A' * 15}C\tAC\t0\t1"], classes), ([f"{third}\tAC\t0\t2"], classes),
                         ([f"{third}\tAC\t9\t1"], classes), ([f"{third}\tAC\t0\t0"], classes),
                         ([f"{third}\tAC\t0\t1"], ["0\t0,3"]), ([f"{third}\tAC\t0\t1"], ["0\t-1"])):
        try:
            read_probes(lines, table, names, sent)
        except RuntimeError:
            continue
        raise AssertionError("impossible read table accepted")
    log = "[build] k-mer length: 31\n"
    log += "clipped off poly-A tail (longer than 10)\n        from 5 target sequences\nreplaced 7 non-ACGUT characters"
    assert check_index_log(log, {"clipped_poly_a": 5, "non_acgt_letters": 7})
    for text in ("", "[build] k-mer length: 31", log.replace("5", "6")):
        try:
            check_index_log(text, {"clipped_poly_a": 5, "non_acgt_letters": 7})
        except RuntimeError:
            continue
        raise AssertionError("wrong log accepted")

    one = {"transcripts_sha256": "a", "table_sha256": "b", "index_sha256": "c", "emitted_geneids": [1, 2],
           "countable_geneids": [1], "downloads": {"x": 1}, "binaries": {"y": 1}, "kallisto_version": "v", "step_stopped": False}
    assert not compare_results(one, dict(one), {"1"})["step_stopped"]
    got = compare_results(one, dict(one), {"1", "7"})
    assert got["step_stopped"] and got["frozen_map_genes_not_emitted"] == 1
    assert compare_results(one, dict(one), set())["step_stopped"]
    for key, other in {"index_sha256": "d", "downloads": {"x": 2}, "countable_geneids": [2], "step_stopped": True}.items():
        assert compare_results(one, {**one, key: other}, {"1"})["step_stopped"]
    assert compare_results({}, {}, {"1"})["step_stopped"]
    print("selftest PASS")


if __name__ == "__main__":
    modes = {"selftest": selftest, "count": count, "build": build, "compare": compare}
    modes[sys.argv[1]](*sys.argv[2:])

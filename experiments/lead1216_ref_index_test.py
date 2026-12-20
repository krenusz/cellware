"""LEAD-1216-M5N amendment 5: one fixed production index P, tested with synthetic reads against a second build Q.

Pre-registration: EXPERIMENT_LOG.md, LEAD-1216-M5N amendment 5. Annotation and genome only; no query read, no expression
value. No gene name is printed or written. Build steps are imported unchanged from lead1216_ref_index.py.

    uv run python -I -X utf8 experiments/lead1216_ref_index_test.py selftest
    python -I experiments/lead1216_ref_index_test.py run experiments/results_lead1216/ref_index_test_2026-12-20.json  # Actions
    uv run python -I -X utf8 experiments/lead1216_ref_index_test.py check <path of ref_index_P.idx>                   # local

`check` reads the JSON that lies beside the downloaded index and, if everything holds, writes the gene list D.
"""

import gzip
import importlib.util
import json
import random
import shutil
import sys
import tempfile
import time
from collections import Counter
from itertools import accumulate
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
BASE_SHA = "4a7c1baac1fd05e5f32fd5f746f2c81b8c9520bc9435ca144ca8ffb4356bf617"
spec = importlib.util.spec_from_file_location("lead1216_ref_index", HERE / "lead1216_ref_index.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

OUT_NAME = "ref_index_test_2026-12-20.json"
OUT_CHECK = base.RES / "ref_index_check_2026-12-20.json"
OUT_D = base.RES / "ref_genes_D_2026-12-20.txt"  # sorted numeric GeneIDs, one per line
EXCLUSIONS = base.ROOT / "data/lead1216_ref_meta/gse284197_design/exclusions_v3.tsv"
EXCLUSIONS_SHA, EXCLUDED = "5e40661f830c9d21a5648fad64cfb3505ced4fb1e0837595cd45ffb85996a83d", 46
INDEX_P = "ref_index_P.idx"
GATES = ("1_p_counted_twice_gives_identical_counts", "2_counts_agree_with_the_planted_truth",
         "3_p_and_q_assign_every_exact_read_alike")
SHARED_UMIS = {"cases": 6, "reads_sent": 12, "differing_records": 0, "differing_counts": 0}
EXAMPLES = 20  # reads that break a gate, kept in the JSON to find the cause
SEED = 0
LENGTHS = (90, 151)
WINDOWS, TAIL = 3, 1000  # exact windows per transcript, inside its last 1,000 letters
GENOMIC = 10000  # reads per length from introns, and as many from between genes
KINDS = ("exact", "junction", "sub1", "sub2", "clip", "intron", "between")
GATED = ("exact", "junction")  # reads copied without change from a transcript
LANES = 8  # made-up cells per kind and length
TWICE = 5  # every fifth read is sent twice with the same UMI


def letters(number, width):
    return "".join("ACGT"[number >> 2 * i & 3] for i in reversed(range(width)))


def value(text):
    number = 0
    for letter in text:
        number = number * 4 + "ACGT".index(letter)
    return number


def cell(number, read):
    kind, length = read[:2]
    return letters((KINDS.index(kind) * len(LENGTHS) + LENGTHS.index(length)) * LANES + number % LANES, 16)


def copies(number):
    return 2 if number % TWICE == 0 else 1


# ---------------------------------------------------------------- synthetic reads

def merge(spans):
    out = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def subtract(spans, holes):
    """Parts of the merged spans outside the merged holes (both half-open)."""
    out, first = [], 0
    for start, end in spans:
        while first < len(holes) and holes[first][1] <= start:
            first += 1
        i = first
        while i < len(holes) and holes[i][0] < end:
            if holes[i][0] > start:
                out.append((start, holes[i][0]))
            start = max(start, holes[i][1])
            i += 1
        if start < end:
            out.append((start, end))
    return out


def layout(gtf, genome):
    """Exon ends inside each transcript (file order), and the intron and between-gene segments (contig, start, end, strand)."""
    groups, _, _ = base.read_transcripts(gtf)
    ends, introns, between = [], [], []
    for contig, sequence in base.contigs(genome):
        members = groups.get(contig)
        if not members:
            continue
        for (_, _, strand), exons in base.ordered(members):
            lengths = [e - s + 1 for s, e in exons]
            ends.append(list(accumulate(lengths if strand == "+" else lengths[::-1])))
        exonic = merge((s - 1, e) for exons in members.values() for s, e in exons)
        spans = {x: merge((v[0][0] - 1, max(e for _, e in v)) for k, v in members.items() if k[2] == x) for x in "+-"}
        for strand, places in spans.items():
            introns += [(contig, s, e, strand) for s, e in subtract(places, exonic)]
        between += [(contig, s, e, None) for s, e in subtract([(0, len(sequence))], merge(spans["+"] + spans["-"]))]
    return ends, introns, between


def draw(segments, length, n, rng):
    """2n random places in the segments, each place equally likely."""
    usable = [x for x in segments if x[2] - x[1] >= length]
    if not usable:
        raise RuntimeError("no segment long enough")
    for contig, start, end, strand in rng.choices(usable, [e - s - length + 1 for _, s, e, _ in usable], k=2 * n):
        yield contig, start + rng.randrange(end - start - length + 1), strand or rng.choice("+-")


def genomic_reads(genome, introns, between, n, rng):
    asked = [(kind, length, *place) for kind, segments in (("intron", introns), ("between", between))
             for length in LENGTHS for place in draw(segments, length, n, rng)]
    by_contig = {}
    for i, (_, _, contig, *_) in enumerate(asked):
        by_contig.setdefault(contig, []).append(i)
    texts = {}
    for contig, sequence in base.contigs(genome):
        for i in by_contig.get(contig, ()):
            _, length, _, start, strand = asked[i]
            text = sequence[start:start + length]
            texts[i] = text if strand == "+" else reverse(text)
    kept, reads = Counter(), []
    for i, (kind, length, *_) in enumerate(asked):  # the first n places without an ambiguous letter
        if kept[kind, length] < n and not base.NON_ACGT.search(texts[i]):
            kept[kind, length] += 1
            reads.append((kind, length, -1, texts[i]))
    if any(kept[kind, length] != n for kind in ("intron", "between") for length in LENGTHS):
        raise RuntimeError("too few genomic places without an ambiguous letter")
    return reads


def reverse(text):
    return text.translate(base.COMPLEMENT)[::-1]


def substitute(text, n, rng):
    text = list(text)
    for i in rng.sample(range(len(text)), n):
        text[i] = rng.choice([x for x in "ACGT" if x != text[i]])
    return "".join(text)


def transcript_reads(fasta, ends, rng):
    """(kind, length, transcript position, text) for every transcript whose indexed part holds a read of that length."""
    reads, eligible, first = [], Counter(), 0
    inverted = 0  # unchanged reads whose reverse complement is in the same transcript too
    sequences = list(base.read_fasta(fasta))
    if [len(s) for _, s in sequences] != [x[-1] for x in ends]:
        raise RuntimeError("exon lengths and transcript file differ")
    for position, (_, raw) in enumerate(sequences):
        text = base.usable_part(raw)
        if base.NON_ACGT.search(raw):
            raise RuntimeError("transcript with an ambiguous letter")
        for length in LENGTHS:
            last = len(text) - length
            if last >= 0:
                eligible[length] += 1
                places = range(max(0, len(text) - TAIL), last + 1)
                for start in rng.sample(places, min(WINDOWS, len(places))):
                    window = text[start:start + length]
                    reads.append(("exact", length, position, window))
                    reads.append(("sub1", length, position, substitute(window, 1, rng)))
                    reads.append(("sub2", length, position, substitute(window, 2, rng)))
                joins = [x for x in ends[position][:-1] if x < len(text)]
                if joins:  # the last exon junction, in the middle of the read where the transcript allows it
                    start = max(0, min(joins[-1] - length // 2, last))
                    reads.append(("junction", length, position, text[start:start + length]))
            if len(text) < len(raw) and len(raw) >= length:  # over the clipping boundary, and the raw end
                last = len(raw) - length
                for start in sorted({max(0, min(len(text) - length // 2, last)), last}):
                    reads.append(("clip", length, position, raw[start:start + length]))
        inverted += sum(kind in GATED and reverse(window) in text for kind, _, _, window in reads[first:])
        first = len(reads)
    return reads, {str(k): v for k, v in sorted(eligible.items())}, inverted


def write_reads(reads, folder):
    with open(folder / "r1.fastq", "w", newline="\n") as r1, open(folder / "r2.fastq", "w", newline="\n") as r2:
        for number, read in enumerate(reads):
            for copy in range(copies(number)):
                name = f"@r{number}_{copy}"
                r1.write(f"{name}\n{cell(number, read)}{letters(number, 12)}\n+\n{'F' * 28}\n")
                r2.write(f"{name}\n{read[3]}\n+\n{'F' * read[1]}\n")


def containing_genes(fasta, table, texts):
    """{read text: genes with a transcript whose indexed part contains it}; a plain text search, independent of the index."""
    heads, found = {}, {t: set() for t in texts}
    for text in found:
        heads.setdefault(text[:base.K], []).append(text)
    for (_, raw), (_, gene) in zip(base.read_fasta(fasta), table, strict=True):
        sequence = base.usable_part(raw)
        for i in range(len(sequence) - base.K + 1):
            for text in heads.get(sequence[i:i + base.K], ()):
                if sequence.startswith(text, i):
                    found[text].add(gene)
    return found


# ---------------------------------------------------------------- counting

def count_with(tools, table_path, folder):
    """The counting commands; every run is a new process with a new output folder."""
    def count(index, out, log):
        out.mkdir()
        base.run_tool([tools / "kallisto", "bus", "-i", index, "-o", out, "-x", base.LAYOUT, "--fr-stranded", "-t", "1",
                       folder / "r1.fastq", folder / "r2.fastq"], folder, log)
        base.run_tool([tools / "bustools", "text", "-o", out / "bus.txt", out / "output.bus"], folder, log)
        base.run_tool([tools / "bustools", "sort", "-t", "1", "-T", out / "sort", "-o", out / "sorted.bus",
                       out / "output.bus"], folder, log)
        base.run_tool([tools / "bustools", "count", "-o", out / "counts", "-g", table_path, "-e", out / "matrix.ec",
                       "-t", out / "transcripts.txt", "--genecounts", "--umi-gene", out / "sorted.bus"], folder, log)
    return count


def class_table(out, table, used):
    """{class number: transcript positions} for the classes in use."""
    if (out / "transcripts.txt").read_text().split() != [name for name, _ in table]:
        raise RuntimeError("the index holds other transcripts than the table")
    classes, defined = {}, set()
    with open(out / "matrix.ec") as f:
        for line in f:
            ec, members = line.split()
            if int(ec) < 0 or int(ec) in defined:
                raise RuntimeError("read class with a negative number, or defined twice")
            defined.add(int(ec))
            if int(ec) in used:
                classes[int(ec)] = frozenset(map(int, members.split(",")))
                if min(classes[int(ec)]) < 0 or max(classes[int(ec)]) >= len(table):
                    raise RuntimeError("transcript position outside the table")
    if used - set(classes):
        raise RuntimeError("read class missing from the class table")
    return classes


def read_classes(out, table, reads):
    """For each read, the set of transcript positions returned (empty: not returned)."""
    ecs, returned = [-1] * len(reads), [0] * len(reads)
    with open(out / "bus.txt") as f:
        for line in f:
            barcode, umi, ec, n = line.split()[:4]
            number = value(umi)
            if (len(umi) != 12 or number >= len(reads) or barcode != cell(number, reads[number]) or int(n) < 1
                    or int(ec) < 0):
                raise RuntimeError("read record that was never sent")
            if ecs[number] not in (-1, int(ec)):
                raise RuntimeError("two copies of one read with different classes")
            ecs[number] = int(ec)
            returned[number] += int(n)
    if any(n not in (0, copies(i)) for i, n in enumerate(returned)):
        raise RuntimeError("other number of copies returned than sent")
    classes = {-1: frozenset(), **class_table(out, table, set(ecs) - {-1})}
    return [classes[ec] for ec in ecs]


def features(classes, table):
    """The gene of each read if all its transcripts belong to one gene, else None."""
    known = {}
    for members in set(classes):
        genes = {table[m][1] for m in members}
        known[members] = next(iter(genes)) if len(genes) == 1 else None
    return [known[members] for members in classes]


def read_matrix(out):
    barcodes, genes = ((out / f"counts.{x}.txt").read_text().split() for x in ("barcodes", "genes"))
    with open(out / "counts.mtx") as f:
        lines = [line.split() for line in f if not line.startswith("%")]
    if list(map(int, lines[0])) != [len(barcodes), len(genes), len(lines) - 1]:
        raise RuntimeError("count matrix with another size than its header")
    if len(set(barcodes)) != len(barcodes) or len(set(genes)) != len(genes):
        raise RuntimeError("cell or gene twice in the count matrix")
    matrix = {}
    for row, column, n in lines[1:]:
        if not (1 <= int(row) <= len(barcodes) and 1 <= int(column) <= len(genes)):
            raise RuntimeError("count outside the matrix")
        key = barcodes[int(row) - 1], genes[int(column) - 1]
        if key in matrix or float(n) != int(float(n)) or float(n) < 1:
            raise RuntimeError("count that is not a whole number, or given twice")
        matrix[key] = int(float(n))
    return matrix


def tally(reads, found):
    """Molecules per cell and gene that the read assignments imply; both copies of a read are one molecule."""
    return Counter((cell(i, read), gene) for i, (read, gene) in enumerate(zip(reads, found, strict=True)) if gene)


def differing(a, b):
    return sum(a.get(k, 0) != b.get(k, 0) for k in a.keys() | b.keys())


def run_test(count, index_p, index_q, files, folder, n_genomic, result):
    """Amendment 5: makes the reads, counts them with P, P again and Q, fills the result and returns the gates."""
    gtf, genome, fasta, table_path = files
    table = [line.split() for line in Path(table_path).read_text(encoding="utf-8").splitlines()]
    clock, rng = time.time(), random.Random(SEED)
    ends, introns, between = layout(gtf, genome)
    reads, eligible, inverted = transcript_reads(fasta, ends, rng)
    reads += genomic_reads(genome, introns, between, n_genomic, rng)
    if len(reads) > 4**12:
        raise RuntimeError("more reads than UMIs")
    write_reads(reads, folder)
    result["transcripts"], result["transcripts_holding_a_read_of_length"] = len(table), eligible
    result["exact_reads_with_their_reverse_in_the_same_transcript"] = inverted
    result["reads_sha256"] = [base.digest(folder / f"r{i}.fastq") for i in (1, 2)]
    result["logs"] = {}
    outs = {name: folder / name for name in ("p", "p_again", "q")}
    for name, out in outs.items():
        count(index_q if name == "q" else index_p, out, result["logs"].setdefault(name, {}))
    truth = containing_genes(fasta, table, {text for kind, _, _, text in reads if kind in GATED})
    classes = {name: read_classes(outs[name], table, reads) for name in ("p", "q")}
    found = {name: features(classes[name], table) for name in classes}
    matrix = {name: read_matrix(out) for name, out in outs.items()}

    wrong, report, examples = Counter(), {}, []
    for i, (kind, length, source, text) in enumerate(reads):
        p, q = classes["p"][i], classes["q"][i]
        gene_p, gene_q = found["p"][i], found["q"][i]
        seen = report.setdefault(f"{kind}_{length}", Counter())
        seen.update(sent=1, returned=bool(p), assigned=gene_p is not None, other_transcript_set_in_q=p != q,
                    returned_by_one_build_only=bool(p) != bool(q), other_feature_in_q=gene_p != gene_q)
        if source >= 0:
            seen.update(returned_with_its_transcript=source in p,
                        assigned_to_another_gene=gene_p not in (None, table[source][1]))
        if kind in GATED:
            holders = truth[text]
            if table[source][1] not in holders:
                raise RuntimeError("read not found in its own transcript")
            seen.update(contained_by_one_gene=len(holders) == 1,
                        contained_by_one_gene_but_not_assigned=len(holders) == 1 and gene_p is None)
            before = sum(wrong.values())
            wrong["exact_reads_with_another_feature_in_q"] += gene_p != gene_q
            for name in classes:
                gene = found[name][i]
                wrong[f"{name}_exact_reads_returned_without_their_transcript"] += source not in classes[name][i]
                wrong[f"{name}_exact_reads_assigned_but_not_to_the_only_gene_that_contains_them"] += (
                    gene is not None and holders != {gene})
            if sum(wrong.values()) > before and len(examples) < EXAMPLES:
                examples.append({"kind": kind, "length": length, "read": text, "transcript": source, "genes": sorted(holders),
                                 "transcripts_p": sorted(p)[:10], "transcripts_q": sorted(q)[:10]})
    wrong["p_counted_twice_differing_counts"] = differing(matrix["p"], matrix["p_again"])
    for name in classes:
        wrong[f"{name}_counts_differing_from_the_read_assignments"] = differing(matrix[name], tally(reads, found[name]))
    result["reads"] = {k: dict(v) for k, v in report.items()}
    result["counts_differing_between_p_and_q"] = differing(matrix["p"], matrix["q"])  # descriptive, all kinds
    result["molecules_counted_with_p"] = sum(matrix["p"].values())
    tested = {table[r[2]][1] for r in reads if r[0] in GATED}
    counted = {g for r, g in zip(reads, found["p"], strict=True) if r[0] in GATED and g}
    result["genes_with_an_exact_read"], result["genes_with_an_assigned_exact_read"] = len(tested), len(counted)
    result["violations"], result["violation_examples"] = dict(wrong), examples
    result["gates"] = dict(zip(GATES, (
        wrong["p_counted_twice_differing_counts"] == 0,
        not any(v for k, v in wrong.items() if k.startswith(("p_exact", "q_exact")) or k.endswith("read_assignments")),
        wrong["exact_reads_with_another_feature_in_q"] == 0), strict=True))
    result["test_seconds"] = round(time.time() - clock)
    return all(result["gates"].values())


# ---------------------------------------------------------------- small case, real run, local check

def small_case(folder):
    """Made-up contigs: two isoforms, minus strand, antisense overlap, copied exon, poly-A end, inverted repeat."""
    rng = random.Random(1)
    c1, c2 = ("".join(rng.choice("ACGT") for _ in range(n)) for n in (6000, 4000))
    c2 = c2[:500] + c1[1200:1500] + c2[800:2239] + "C" + "A" * 60 + "G" + c2[2301:]
    ends, arm, loop = ("".join(rng.choice("ACGT") for _ in range(n)) for n in (300, 300, 100))
    c3 = ends[:100] + arm + loop + reverse(arm) + ends[100:]
    genes = {1: ("c1", "+", [[(101, 300), (601, 800), (1201, 1500)], [(101, 300), (1201, 1500)]]),
             2: ("c1", "-", [[(2001, 2300), (2701, 2900)]]), 3: ("c2", "+", [[(401, 1000)]]),
             4: ("c1", "-", [[(1301, 1600)]]), 5: ("c2", "+", [[(2001, 2300)]]),
             6: ("c3", "+", [[(101, 800)]])}
    rows = []
    for gene, (contig, strand, forms) in genes.items():
        def row(feature, start, end, name, at=(contig, strand, gene)):
            return (f'{at[0]}\ts\t{feature}\t{start}\t{end}\t.\t{at[1]}\t.\tgene_id "g{at[2]}"; transcript_id "{name}"; '
                    f'db_xref "GeneID:{at[2]}"; gene_biotype "b"; ')
        rows.append(row("gene", forms[0][0][0], forms[0][-1][1], ""))
        rows += [row("exon", s, e, f"t{gene}.{i}") for i, exons in enumerate(forms) for s, e in exons]
    paths = folder / "a.gtf.gz", folder / "g.fna.gz", folder / "t.fa", folder / "t2g.tsv"
    for path, text in zip(paths, ("\n".join(rows) + "\n", f">c1\n{c1}\n>c2\n{c2}\n>c3\n{c3}\n"), strict=False):
        with gzip.open(path, "wt", newline="") as f:
            f.write(text)
    base.write_transcripts(*paths)
    return paths


def check_small(passed, small):
    """The small case must pass and must hold every situation that the gates are about."""
    reads = small["reads"]
    shared = sum(reads[f"exact_{n}"]["sent"] - reads[f"exact_{n}"]["contained_by_one_gene"] for n in LENGTHS)
    kinds = {f"{kind}_{n}" for kind in KINDS for n in LENGTHS}
    inverted = small["exact_reads_with_their_reverse_in_the_same_transcript"]
    if not passed or not shared or not inverted or set(reads) != kinds or small["genes_with_an_assigned_exact_read"] != 6:
        raise RuntimeError("the small case fails: " + json.dumps(small["violations"]))


def check_shared_umis(count, index, files, folder, result):
    """Reads of one cell with one UMI (small case): one molecule if one gene explains them all, else one per distinct gene."""
    table = [line.split() for line in files[3].read_text(encoding="utf-8").splitlines()]
    longest = {}
    for (_, gene), (_, text) in zip(table, base.read_fasta(files[2]), strict=True):
        longest[gene] = max(longest.get(gene, ""), text, key=len)
    one, two = longest["1"], longest["2"]
    texts = {"a": one[:90], "a, one isoform": one[250:340], "a or c": one[450:540], "b": two[:90]}
    if list(containing_genes(files[2], table, texts.values()).values()) != [{"1"}, {"1"}, {"1", "3"}, {"2"}]:
        raise RuntimeError("shared-UMI reads are not what they should be")
    cases = ((("a", "b"), "12"), (("a", "a, one isoform"), "1"), (("a or c", "a"), "1"), (("a or c",), ""),
             (("a, one isoform", "b", "a"), "12"), (("a or c", "b"), "2"))
    with open(folder / "r1.fastq", "w", newline="\n") as r1, open(folder / "r2.fastq", "w", newline="\n") as r2:
        for number, (names, _) in enumerate(cases):
            for name in names:
                r1.write(f"@r\n{letters(number, 16)}{letters(0, 12)}\n+\n{'F' * 28}\n")
                r2.write(f"@r\n{texts[name]}\n+\n{'F' * 90}\n")
    out = folder / "out"
    count(index, out, result.setdefault("logs", {}))
    # every read must come back with exactly the transcripts that hold it; the counts alone cannot show a lost shared read
    parts = [base.usable_part(raw) for _, raw in base.read_fasta(files[2])]
    sent = Counter((letters(number, 16), letters(0, 12), frozenset(i for i, part in enumerate(parts) if texts[name] in part))
                   for number, (names, _) in enumerate(cases) for name in names)
    records = [line.split()[:4] for line in (out / "bus.txt").read_text().splitlines()]
    classes, returned = class_table(out, table, {int(ec) for _, _, ec, _ in records}), Counter()
    for barcode, umi, ec, n in records:
        returned[barcode, umi, classes[int(ec)]] += int(n)
    result["reads_sent"], result["differing_records"] = sent.total(), differing(returned, sent)
    expected = {(letters(number, 16), gene): 1 for number, (_, genes) in enumerate(cases) for gene in genes}
    result["cases"], result["differing_counts"] = len(cases), differing(read_matrix(out), expected)
    if result["differing_records"] or result["differing_counts"]:
        raise RuntimeError("reads with a shared UMI are returned or counted otherwise than registered")


def run_small(tmp, result):
    """Same commands on the small case before P exists, so that a wrong command cannot waste the production build."""
    tmp.mkdir()
    with mock.patch.object(base, "FETCH", {"kb.tar.gz": base.FETCH["kb.tar.gz"]}):
        base.fetch(tmp)
    base.extract_binaries(tmp / "kb.tar.gz", tmp)
    files = small_case(tmp)
    log = result["index_logs"] = {}
    for name in "pq":
        base.run_tool([tmp / "kallisto", "index", "-k", str(base.K), "-t", "1", "-T", tmp / f"kt_{name}", "-d", files[1],
                       "-i", tmp / f"{name}.idx", files[2]], tmp, log.setdefault(name, {}))
    folder, shared = tmp / "reads", tmp / "shared_umis"
    folder.mkdir()
    shared.mkdir()
    check_shared_umis(count_with(tmp, files[3], shared), tmp / "p.idx", files, shared, result.setdefault("shared_umis", {}))
    check_small(run_test(count_with(tmp, files[3], folder), tmp / "p.idx", tmp / "q.idx", files, folder, 100, result), result)


def same_builds(p, q):
    """Every comparison gate of M5N except byte identity of the index; the frozen map is compared in the local check."""
    got = base.compare_results(p, {**q, "index_sha256": p.get("index_sha256")}, set(map(str, p["emitted_geneids"])))
    got["same"]["index_sha256"] = p["index_sha256"] == q["index_sha256"]  # descriptive
    return {k: got[k] for k in ("same", "both_builds_finished", "step_stopped")}


def steps(tmp, result, folder_out, save):
    """`save` writes the JSON; it is called when a stage starts, and at once when P is verified."""
    def stage(name):
        result["stage"] = name
        save()

    stage("small case")
    run_small(tmp / "small", result["small_case"])
    for name in "pq":  # P first; it is the production index whatever Q gives
        stage(f"build {name}")
        (tmp / name).mkdir()
        base.build_steps(tmp / name, result[name], time.time())
        result[name]["step_stopped"] = False
        shutil.rmtree(tmp / name / "reads")  # probes of the finished build, to free the disk
        if name == "p":
            shutil.copyfile(tmp / "p/index.idx", folder_out / INDEX_P)
            if base.digest(folder_out / INDEX_P) != result["p"]["index_sha256"]:
                raise RuntimeError("saved copy of P differs")
            result["p_saved"] = True
            save()
    stage("comparison of the builds")
    result["builds"] = same_builds(result["p"], result["q"])
    if result["builds"]["step_stopped"]:
        raise RuntimeError("the two builds differ in more than the index file")
    stage("test")
    files = [tmp / "p" / x for x in ("annotation.gtf.gz", "genome.fna.gz", "transcripts.fa", "t2g.tsv")]
    folder = tmp / "reads"
    folder.mkdir()
    count = count_with(tmp / "p", files[3], folder)
    passed = run_test(count, tmp / "p/index.idx", tmp / "q/index.idx", files, folder, GENOMIC, result["test"])
    save()
    if base.digest(tmp / "p/index.idx") != result["p"]["index_sha256"]:
        raise RuntimeError("P changed during the test")
    if not passed:
        raise RuntimeError("gate failed: " + ", ".join(k for k, ok in result["test"]["gates"].items() if not ok))
    result["stage"] = "finished"


def run(out_path):
    import resource  # Linux only

    out_path, started = Path(out_path), time.time()
    index = out_path.parent / INDEX_P
    if index.exists() or out_path.exists():
        raise SystemExit("an index P or a result exists already; it is kept and nothing is built")
    result = {"step": "LEAD-1216-M5N amendment 5: production index and synthetic reads", "step_stopped": True,
              "stop_reason": "not finished", "stage": "start", "p_saved": False, "small_case": {},
              "p": {"step_stopped": True, "logs": {}}, "q": {"step_stopped": True, "logs": {}}, "test": {}}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        result["seconds"] = round(time.time() - started)
        part = out_path.with_suffix(".part")
        part.write_text(json.dumps(result) + "\n", encoding="utf-8", newline="\n")
        part.replace(out_path)  # never half a file

    try:
        if base.digest(HERE / "lead1216_ref_index.py") != BASE_SHA:
            raise RuntimeError("build script differs from the registered one")
        with tempfile.TemporaryDirectory(dir=base.ROOT) as tmp:
            steps(Path(tmp), result, out_path.parent, save)
        result["step_stopped"], result["stop_reason"] = False, None
    except (Exception, SystemExit) as error:
        result["stop_reason"] = f"{type(error).__name__}: {error}"[:600]
    result["peak_memory_gb"] = {"programs": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2, 2),
                                "script": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)}
    save()
    print(json.dumps({k: v for k, v in result.items() if k not in ("p", "q", "small_case")}, indent=1))
    if result["step_stopped"]:
        raise SystemExit("step stopped")


def read_exclusions(path=EXCLUSIONS, sha=EXCLUSIONS_SHA, n=EXCLUDED):
    if base.digest(path) != sha:
        raise SystemExit("exclusion list differs from the frozen one")
    head, *rows = (line.split("\t") for line in path.read_text(encoding="utf-8").splitlines())
    ids = {row[head.index("gene_id")] for row in rows}
    if len(rows) != n or len(ids) != n or not all(x.isdigit() for x in ids):
        raise SystemExit("exclusion list with another content than expected")
    return ids


def check_files(result, index_path, mapped, excluded):
    """Local: the downloaded P is the tested file, every gate holds, P holds every gene of the frozen map. Also gives D."""
    emitted = set(map(str, result["p"].get("emitted_geneids") or ()))
    tests, umis = (result["test"], result["small_case"]), result["small_case"].get("shared_umis", {})
    genes = sorted(map(int, emitted - excluded))
    out = {"run_passed": result["step_stopped"] is False and result["stage"] == "finished" and result["p_saved"] is True,
           "gates_passed": all(set(t.get("gates") or ()) == set(GATES) and all(v is True for v in t["gates"].values())
                               for t in tests),
           "shared_umis_passed": {k: umis.get(k) for k in SHARED_UMIS} == SHARED_UMIS,
           "builds_equal": bool(emitted) and not same_builds(result["p"], result["q"])["step_stopped"],
           "index_bytes": Path(index_path).stat().st_size, "index_sha256": base.digest(index_path),
           "genes_emitted": len(emitted), "frozen_map_genes": len(mapped), "frozen_map_genes_not_emitted": len(mapped - emitted),
           "excluded_genes": len(excluded), "excluded_genes_not_emitted": len(excluded - emitted), "genes_in_d": len(genes)}
    out["same_file"] = out["index_sha256"] == result["p"].get("index_sha256")
    out["step_stopped"] = not (all(out[k] for k in ("run_passed", "gates_passed", "shared_umis_passed", "builds_equal",
                                                    "same_file")) and mapped and excluded and not (mapped | excluded) - emitted)
    return out, genes


def check(index_path):
    source = Path(index_path).parent / OUT_NAME  # the JSON that came with this index
    result, genes = check_files(json.loads(source.read_text(encoding="utf-8")), index_path, base.read_map(base.MAP),
                                read_exclusions())
    result |= {"run_json_sha256": base.digest(source), "exclusions_sha256": EXCLUSIONS_SHA}
    if not result["step_stopped"]:
        text = "".join(f"{x}\n" for x in genes)
        if OUT_D.exists() and OUT_D.read_text(encoding="utf-8") != text:
            raise SystemExit("another gene list D exists already; it is kept")
        OUT_D.write_text(text, encoding="utf-8", newline="\n")
        result["d_sha256"] = base.digest(OUT_D)
    base.save(OUT_CHECK, {"step": "LEAD-1216-M5N amendment 5: check of the local copy of P", **result})
    if result["step_stopped"]:
        raise SystemExit("step stopped")


def stand_in(files, folder, reads_seen, fault=None):
    """Plain Python counter for the selftest: the transcripts that hold every indexed 31-letter word of the read."""
    table = [line.split() for line in files[3].read_text().splitlines()]
    words = {}
    for position, (_, raw) in enumerate(base.read_fasta(files[2])):
        text = base.usable_part(raw)
        for i in range(len(text) - base.K + 1):
            words.setdefault(text[i:i + base.K], set()).add(position)

    def count(index, out, log):
        out.mkdir()
        log["index"] = index
        ecs, rows, molecules = {}, [], {}
        r1, r2 = ((folder / f"r{i}.fastq").read_text().splitlines()[1::4] for i in (1, 2))
        reads_seen.append(len(r1))
        for tag, text in zip(r1, r2, strict=True):
            hits = [words[w] for i in range(len(text) - base.K + 1) if (w := text[i:i + base.K]) in words]
            found = frozenset(set.intersection(*hits)) if hits else frozenset()
            exact_lane = tag[:16] == letters(1, 16)  # one made-up cell of exact reads
            if exact_lane and (fault == "lost" or fault == "lost in q" and index == "q"):
                found = frozenset()
            if exact_lane and fault == "wrong gene":
                found = frozenset([next(i for i, (_, g) in enumerate(table) if g not in {table[m][1] for m in found})])
            if fault == "shared reads lost" and len({table[m][1] for m in found}) > 1:
                continue
            if found:
                rows.append(f"{tag[:16]}\t{tag[16:]}\t{ecs.setdefault(found, len(ecs))}\t1\n")
                molecules.setdefault(tag, []).append({table[m][1] for m in found})
        counts = Counter()
        for tag, left in molecules.items():  # one molecule if one gene explains all its reads, else one per group of reads
            if fault == "shared UMI dropped" and not set.intersection(*left):
                continue
            while left:
                genes, rest = left[0], []
                for other in left[1:]:
                    if genes & other:
                        genes = genes & other
                    else:
                        rest.append(other)
                left = rest
                if len(genes) == 1:
                    counts[tag[:16], *genes] += 1
        if fault == "count" or fault == "second count" and out.name == "p_again":
            counts[next(iter(counts))] += 1
        barcodes, genes = sorted({b for b, _ in counts}), sorted({g for _, g in table})
        (out / "bus.txt").write_text("".join(rows))
        (out / "matrix.ec").write_text("".join(f"{i}\t{','.join(map(str, sorted(m)))}\n" for m, i in ecs.items()))
        (out / "transcripts.txt").write_text("".join(f"{name}\n" for name, _ in table))
        (out / "counts.barcodes.txt").write_text("\n".join(barcodes))
        (out / "counts.genes.txt").write_text("\n".join(genes))
        (out / "counts.mtx").write_text(
            f"%%MatrixMarket matrix coordinate real general\n%\n{len(barcodes)} {len(genes)} {len(counts)}\n"
            + "".join(f"{barcodes.index(b) + 1} {genes.index(g) + 1} {n}\n" for (b, g), n in counts.items()))
    return count


def selftest():
    assert base.digest(HERE / "lead1216_ref_index.py") == BASE_SHA
    assert merge([(5, 9), (1, 3), (3, 4), (8, 12)]) == [[1, 4], [5, 12]]
    assert subtract([[0, 10], [20, 30]], [[2, 4], [8, 22], [29, 40]]) == [(0, 2), (4, 8), (22, 29)]
    assert subtract([[0, 5]], []) == [(0, 5)] and subtract([[2, 5]], [[0, 9]]) == []
    assert value(letters(123456, 12)) == 123456 and len(letters(0, 16)) == 16
    changed = substitute("ACGT" * 30, 2, random.Random(0))
    assert sum(a != b for a, b in zip(changed, "ACGT" * 30, strict=True)) == 2

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = small_case(tmp)
        ends, introns, between = layout(files[0], files[1])
        assert sorted(ends) == sorted([[200, 400, 700], [200, 500], [200, 500], [600], [300], [300], [700]])
        assert introns == [("c1", 300, 600, "+"), ("c1", 800, 1200, "+"), ("c1", 2300, 2700, "-")]
        assert between == [("c1", 0, 100, None), ("c1", 1600, 2000, None), ("c1", 2900, 6000, None),
                           ("c2", 0, 400, None), ("c2", 1000, 2000, None), ("c2", 2300, 4000, None),
                           ("c3", 0, 100, None), ("c3", 800, 1000, None)]
        reads, eligible, inverted = transcript_reads(files[2], ends, random.Random(0))
        assert eligible == {"90": 7, "151": 7} and reverse("AACG") == "CGTT"
        assert Counter(k for k, *_ in reads) == {"exact": 42, "sub1": 42, "sub2": 42, "junction": 6, "clip": 3}
        assert 2 <= inverted <= 6  # only the gene with the inverted repeat can give them
        raw = [s for _, s in base.read_fasta(files[2])]
        for kind, length, source, text in reads:
            assert len(text) == length and (text in raw[source]) == (not kind.startswith("sub"))
            if kind == "junction":
                assert any(raw[source].find(text) < x < raw[source].find(text) + length for x in ends[source][:-1])
            if kind == "clip":
                assert text not in base.usable_part(raw[source])

        def outcome(name, fault=None):
            folder, result, seen = tmp / name, {}, []
            folder.mkdir()
            passed = run_test(stand_in(files, folder, seen, fault), "p", "q", files, folder, 100, result)
            assert len(set(seen)) == 1 and len(seen) == 3
            return passed, result

        passed, good = outcome("good")
        check_small(passed, good)
        assert good["logs"]["p_again"]["index"] == "p" and good["logs"]["q"]["index"] == "q"
        assert good["reads"]["intron_90"]["sent"] == good["reads"]["between_151"]["sent"] == 100
        assert not any(good["violations"].values()) and good["counts_differing_between_p_and_q"] == 0
        _, again = outcome("again")
        assert again["reads_sha256"] == good["reads_sha256"] and again["reads"] == good["reads"]
        for fault, failed in {"lost": "2", "lost in q": "23", "wrong gene": "2", "count": "2", "second count": "1"}.items():
            passed, bad = outcome(fault.replace(" ", "_"), fault)
            assert not passed and {k[0] for k, ok in bad["gates"].items() if not ok} == set(failed), (fault, bad["gates"])
            try:
                check_small(passed, bad)
            except RuntimeError:
                continue
            raise AssertionError("failed small case accepted")

        for fault, wrong in ((None, (0, 0)), ("shared UMI dropped", (0, 5)), ("shared reads lost", (3, 0)), ("lost", (2, 1))):
            folder, result = tmp / f"umis {fault}", {}
            folder.mkdir()
            try:
                check_shared_umis(stand_in(files, folder, [], fault), "p", files, folder, result)
                assert fault is None
            except RuntimeError:
                assert fault
            assert (result["cases"], result["reads_sent"]) == (6, 12), result
            assert (result["differing_records"], result["differing_counts"]) == wrong, (fault, result)

        # output files that cannot be right
        table, out = [line.split() for line in files[3].read_text().splitlines()], tmp / "good/p"
        reads = [("exact", 90, 0, "A" * 90)] * 2
        tag = cell(1, reads[1])
        bus = out / "bus.txt"
        bus.write_text(f"{tag}\t{letters(1, 12)}\t0\t1\n")
        first, second = read_classes(out, table, reads)
        assert first == frozenset() and second
        for text in (f"{tag}\t{letters(2, 12)}\t0\t1\n", f"{tag}\t{letters(0, 12)}\t0\t2\n", f"{tag}\t{letters(1, 12)}\t0\t2\n",
                     f"{tag}\t{letters(1, 12)}\t9999\t1\n", f"{tag}\t{letters(1, 12)}\t-1\t1\n",
                     f"{cell(0, reads[0])}\t{letters(0, 12)}\t0\t1\n"):
            bus.write_text(text)
            try:
                read_classes(out, table, reads)
            except RuntimeError:
                continue
            raise AssertionError("impossible read table accepted")
        bus.write_text(f"{tag}\t{letters(1, 12)}\t0\t1\n")
        good_classes = (out / "matrix.ec").read_text()
        for line in ("0\t1\n", "-1\t1\n"):
            (out / "matrix.ec").write_text(good_classes + line)
            try:
                read_classes(out, table, reads)
            except RuntimeError:
                continue
            raise AssertionError("impossible class table accepted")
        head = "%%MatrixMarket\n%\n"
        (out / "counts.barcodes.txt").write_text("AC\nAG\n")
        (out / "counts.genes.txt").write_text("7\n8\n")
        for text, ok in (("2 2 1\n2 1 3\n", True), ("2 2 2\n2 1 3\n", False), ("2 2 1\n2 1 0.5\n", False),
                         ("2 2 2\n2 1 3\n2 1 3\n", False), ("3 2 1\n2 1 3\n", False), ("2 2 1\n0 1 3\n", False),
                         ("2 2 1\n2 3 3\n", False), ("2 2 1\n-1 1 3\n", False)):
            (out / "counts.mtx").write_text(head + text)
            try:
                assert read_matrix(out) == {("AG", "7"): 3} and ok
            except RuntimeError:
                assert not ok
        (out / "counts.mtx").write_text(head + "2 2 1\n2 1 3\n")
        (out / "counts.barcodes.txt").write_text("AG\nAG\n")
        try:
            read_matrix(out)
        except RuntimeError:
            pass
        else:
            raise AssertionError("cell named twice accepted")

        # comparison of the builds, and the local check
        one = {"transcripts_sha256": "a", "table_sha256": "b", "index_sha256": "c", "emitted_geneids": [1, 2],
               "countable_geneids": [1], "downloads": {"x": 1}, "binaries": {"y": 1}, "kallisto_version": "v",
               "step_stopped": False}
        got = same_builds(one, {**one, "index_sha256": "d"})
        assert not got["step_stopped"] and got["same"]["index_sha256"] is False
        for key, other in {"table_sha256": "d", "countable_geneids": [2], "emitted_geneids": [1], "step_stopped": True}.items():
            assert same_builds(one, {**one, key: other})["step_stopped"], key
        (tmp / "x.idx").write_bytes(b"x")
        gates = {"gates": dict.fromkeys(GATES, True)}
        done = {"step_stopped": False, "stage": "finished", "p_saved": True, "test": gates,
                "small_case": {**gates, "shared_umis": SHARED_UMIS},
                "p": {**one, "index_sha256": base.digest(tmp / "x.idx")}, "q": one}
        got, genes = check_files(done, tmp / "x.idx", {"1"}, {"2"})
        assert not got["step_stopped"] and genes == [1] and got["genes_in_d"] == 1
        for change, mapped in (({}, {"1", "7"}), ({}, set()), ({"step_stopped": True}, {"1"}), ({"stage": "test"}, {"1"}),
                               ({"p": one}, {"1"}), ({"q": {**one, "table_sha256": "z"}}, {"1"}), ({"p_saved": False}, {"1"}),
                               ({"test": {"gates": {GATES[0]: True}}}, {"1"}), ({"test": {}}, {"1"}),
                               ({"small_case": gates}, {"1"}),
                               ({"small_case": {**gates, "shared_umis": {**SHARED_UMIS, "cases": 5}}}, {"1"}),
                               ({"test": {"gates": {**gates["gates"], GATES[2]: False}}}, {"1"})):
            assert check_files({**done, **change}, tmp / "x.idx", mapped, {"2"})[0]["step_stopped"], change
        (tmp / "e.tsv").write_text("target_name\tgene_id\nx\t2\n")
        assert read_exclusions(tmp / "e.tsv", base.digest(tmp / "e.tsv"), 1) == {"2"}
        for sha, n in (("0", 1), (base.digest(tmp / "e.tsv"), 2)):
            try:
                read_exclusions(tmp / "e.tsv", sha, n)
            except SystemExit:
                continue
            raise AssertionError("wrong exclusion list accepted")

        # order of a run, with made-up builds: P and its JSON are saved before Q starts
        def build(folder, result, _):
            (folder / "reads").mkdir()
            (folder / "index.idx").write_bytes(b"x")
            if folder.name == "q":
                assert states[-1]["stage"] == "build q" and any(s["stage"] == "build p" and s["p_saved"] for s in states)
                assert not (folder.parent / "p/reads").exists() and (tmp / "out" / INDEX_P).read_bytes() == b"x"
                raise RuntimeError("lost")
            result |= {**one, "index_sha256": base.digest(folder / "index.idx")}

        states, state = [], {"p_saved": False, "small_case": {}, "p": {}, "q": {}, "test": {}}
        (tmp / "out").mkdir()
        (tmp / "work").mkdir()
        with mock.patch.object(base, "build_steps", build), mock.patch.dict(globals(), run_small=lambda *_: None):
            try:
                steps(tmp / "work", state, tmp / "out", lambda: states.append(json.loads(json.dumps(state))))
            except RuntimeError as error:
                assert str(error) == "lost"
        assert state["p_saved"] and (tmp / "out" / INDEX_P).exists()
    print("selftest PASS")


if __name__ == "__main__":
    modes = {"selftest": selftest, "run": run, "check": check}
    modes[sys.argv[1]](*sys.argv[2:])

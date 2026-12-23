"""Deterministic search for a macaque developing-cortex reference (LEAD-1216 Amendment 4, M5).

Two separated stages:
  fetch     network -> raw response cache + manifest (URL, SHA256). A cached URL is not refetched.
  classify  cache only, no network -> results JSON. Same cache + code = byte-identical output.

Metadata only: catalogue records and file listings. No count matrix or cell table is ever requested.

    python experiments/macref_search.py fetch --asof 2026-12-19
    python experiments/macref_search.py classify --asof 2026-12-19
    python experiments/macref_search.py verify --asof 2026-12-19   # cache hashes + double classify

Gates return PASS, FAIL or UNRESOLVED. FAIL needs positive evidence against the criterion; a missing
field or an unknown label is UNRESOLVED, never PASS and never FAIL.
The donor gate passes only on an explicitly named animal field with real, consistent values (the
approved donor rule): replicate numbers, titles and count matches do not pass. A PASS here is a
shortlist entry, not a qualification: labels, raw counts and provenance still need M5.
Titles and file names stay in the gitignored cache folder; the saved results hold accessions,
counts, field names and gate values only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data" / "lead1216_macref_search"
OUT = HERE / "results_lead1216"
UA = "cellware-struct/1.0"
VERSION = 4
QUERY_DAYS = (60, 80)  # query clones are at E60, E75 and E80

SEQ_TYPES = ("Expression profiling by high throughput sequencing", "Other")
OTHER_TYPE_RE = re.compile(  # named series types that cannot hold single-cell RNA counts
    r"array|methylation|genome binding|genome variation|non-coding rna|rt-pcr|sage|protein", re.I
)
QUERY_SERIES = "GSE284197"
MUST_FIND = ("GSE226451", "GSE284197")  # recall check: the known candidate and the query series

TISSUE_Q = "(cortex OR cortical OR neocortex OR telencephalon OR forebrain OR brain)"
CELL_Q = (
    '("single cell" OR "single-cell" OR "single nucleus" OR "single-nucleus"'
    " OR scRNA-seq OR snRNA-seq)"
)
DEV_Q = (
    "(fetal OR foetal OR prenatal OR embryonic OR embryo OR developing OR development OR gestation"
    " OR corticogenesis OR neurogenesis)"
)
GEO_QUERIES = (
    f'"Macaca"[ORGN] AND "gse"[ETYP] AND {TISSUE_Q} AND {CELL_Q}',
    f'"Macaca"[ORGN] AND "gse"[ETYP] AND {TISSUE_Q} AND {DEV_Q}',
)
AE_QUERY = f'"Macaca" AND {CELL_Q} AND {TISSUE_Q}'
ZENODO_QUERY = f"(macaque OR rhesus OR macaca) AND {CELL_Q} AND {TISSUE_Q} AND {DEV_Q}"
EPMC_QUERY = (
    "(TITLE_ABS:macaque OR TITLE_ABS:rhesus OR TITLE_ABS:macaca)"
    ' AND (TITLE_ABS:"single-cell" OR TITLE_ABS:"single cell" OR TITLE_ABS:"single-nucleus"'
    ' OR TITLE_ABS:"single nucleus" OR TITLE_ABS:"scRNA-seq" OR TITLE_ABS:"snRNA-seq")'
    " AND (TITLE_ABS:cortex OR TITLE_ABS:cortical OR TITLE_ABS:neocortex OR TITLE_ABS:telencephalon"
    " OR TITLE_ABS:forebrain OR TITLE_ABS:brain)"
    " AND (TITLE_ABS:fetal OR TITLE_ABS:prenatal OR TITLE_ABS:embryonic OR TITLE_ABS:developing"
    " OR TITLE_ABS:corticogenesis OR TITLE_ABS:neurogenesis)"
)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
GEO_ACC = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
CXG = "https://api.cellxgene.cziscience.com/curation/v1/datasets?visibility=PUBLIC"
AE = "https://www.ebi.ac.uk/biostudies/api/v1/arrayexpress/search"
ZENODO = "https://zenodo.org/api/records"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

TISSUE_RE = re.compile(r"cortex|cortical|neocort|telenceph|forebrain|\bbrain\b", re.I)
CELL_RE = re.compile(
    r"single[- _]?(cell|nucle(us|i|ar))|\bsc-?rna|\bsn-?rna|10x|chromium|drop-?seq", re.I
)
PRENATAL_RE = re.compile(
    r"\b(fetal|foetal|fetus|foetus|prenatal|embryo(nic)?|gestation(al)?|post-?conception(al)?)\b"
    r"|embryonic_day|(?<![A-Za-z0-9])(E|GD|PCD|GW|PCW)[ _-]?\d{2,3}(?![0-9])",
    re.I,
)
POSTNATAL_RE = re.compile(
    r"\b(adult|juvenile|infant|neonat\w*|postnatal|aged|years?|yrs?)\b|\by\.?o\b|\bP\d{1,3}\b", re.I
)
AGE_RE = re.compile(
    r"(?<![A-Za-z0-9])(E|GD|PCD|GW|PCW|embryonic_day:)[ _-]?(\d{2,3})(?![0-9])", re.I
)
CULTURE_RE = re.compile(
    r"organoid|\bi?PSCs?\b|\bESCs?\b|pluripotent|cell line|in vitro|cultured?\b|spheroid|xenograft",
    re.I,
)
DONOR_KEY_RE = re.compile(
    r"^(donor|animal|individual|subject|monkey|macaque|fetus|specimen donor)"
    r"([ _.-]*(id|ident\w*|no|number|name|code))?$",
    re.I,
)
REPLICATE_RE = re.compile(r"replicate|\bbio[ _-]?rep\b|\brep[ _-]?\d", re.I)
PLACEHOLDER_RE = re.compile(
    r"(unknown|pool(ed)?|mix(ed)?|multiple|various|na|none|null|missing|not(available|applicable|"
    r"provided|collected|reported|specified|recorded)|unspecified|unidentified|tbd|xx*)?",
    re.I,
)
OTHER_TISSUE_RE = re.compile(  # named tissue that is not cortex
    r"cerebell|hippocamp|thalam|amygdal|striat|caudate|putamen|pallid|accumbens|claustrum|nigra"
    r"|midbrain|\bpons\b|medulla|spinal|brain ?stem|retina|blood|pbmc|liver|lung|heart|kidney"
    r"|spleen|muscle|skin|fibroblast|aorta|arter(y|ial)|\bvein|placenta|intestin|colon|pancrea|testis"
    r"|ovary|thymus|lymph|marrow|adipose|adrenal|uter(us|ine)",
    re.I,
)
OTHER_ASSAYS = {
    "ATAC-seq", "Bisulfite-Seq", "ChIP-Seq", "DNase-Hypersensitivity", "Hi-C", "MeDIP-Seq",
    "MNase-Seq", "WGS", "WXS", "Amplicon", "CUT&Tag", "CUT&Run",
}  # fmt: skip
LINEAGE_RE = re.compile(r"lineage[- ]tracing|clonal|\bclones?\b|lineage barcod", re.I)
COUNT_FILE_RE = re.compile(
    r"\.mtx|matrix|counts?\b|_counts|\bumi|\.h5ad|\.h5\b|\.loom|\.rds|\.rda|\.dge|raw\.tar", re.I
)
LABEL_FILE_RE = re.compile(
    r"meta|annot|cell[_-]?type|cluster|coldata|identit|label|\.h5ad|\.rds", re.I
)


# ---------- cache ----------
class Cache:
    """URL-keyed raw responses. Offline mode refuses the network, so classify cannot drift."""

    def __init__(self, root, offline):
        self.raw = Path(root) / "raw"
        self.path = Path(root) / "manifest.json"
        self.offline = offline
        self.man = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}

    def get(self, url, missing_ok=False):
        if url in self.man:
            rec = self.man[url]
            if rec["status"] != 200:
                return None
            data = (self.raw / rec["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != rec["sha256"]:
                raise RuntimeError(f"cache hash mismatch: {url}")
            return data.decode("utf-8", "replace")
        if self.offline:
            raise RuntimeError(f"not in cache (offline): {url}")
        status, data = _http(url, missing_ok)
        rec = {"status": status}
        if status == 200:
            name = hashlib.sha256(url.encode()).hexdigest()[:24]
            self.raw.mkdir(parents=True, exist_ok=True)
            (self.raw / name).write_bytes(data)
            rec |= {"file": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        self.man[url] = rec
        self.save()
        return data.decode("utf-8", "replace") if status == 200 else None

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.man, indent=1, sort_keys=True), "utf-8", newline="\n")


def _http(url, missing_ok, tries=5):
    err = None
    for i in range(tries):
        time.sleep(0.4)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return 200, r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 and missing_ok:
                return 404, b""
            if e.code in (401, 402, 403):  # a refusal is final: never worked around
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(4 * (i + 1))
    raise RuntimeError(f"{url}: {err}")


def url_of(base, **params):
    return base + "?" + urllib.parse.urlencode(sorted(params.items()))


# ---------- catalogue queries ----------
def geo_series(cache, asof):
    """Union of the frozen GEO queries up to asof, as sorted GSE accessions."""
    acc = set()
    for q in GEO_QUERIES:
        term = f'{q} AND ("1900/01/01"[PDAT] : "{asof.replace("-", "/")}"[PDAT])'
        res = json.loads(
            cache.get(
                url_of(f"{EUTILS}/esearch.fcgi", db="gds", term=term, retmode="json", retmax=5000)
            )
        )["esearchresult"]
        if int(res["count"]) != len(res["idlist"]):
            raise RuntimeError("GEO result list is incomplete")
        acc |= {"GSE" + str(int(u[1:])) for u in res["idlist"] if u.startswith("2")}
    return sorted(acc, key=lambda a: int(a[3:]))


def geo_text(cache, acc, targ):
    text = cache.get(url_of(GEO_ACC, acc=acc, targ=targ, form="text", view="brief"))
    if not text.lstrip().startswith("^"):
        raise RuntimeError(f"{acc} {targ}: not a SOFT record")
    return text.replace("\r", "")


def ae_hits(cache, asof):
    hits, page = [], 1
    while True:
        r = json.loads(cache.get(url_of(AE, query=AE_QUERY, page=page, pageSize=100)))
        hits += r["hits"]
        if not r["hits"] or len(hits) >= r["totalHits"]:
            break
        page += 1
    return sorted({h["accession"] for h in hits if h.get("release_date", "") <= asof})


def zenodo_hits(cache, asof):
    hits, page = [], 1
    while True:
        r = json.loads(cache.get(url_of(ZENODO, q=ZENODO_QUERY, page=page, size=25, sort="oldest")))
        hits += r["hits"]["hits"]
        if not r["hits"]["hits"] or len(hits) >= r["hits"]["total"]:
            break
        page += 1
    return sorted({int(h["id"]) for h in hits if h["created"][:10] <= asof})


def epmc_hits(cache, asof):
    q = f"{EPMC_QUERY} AND (FIRST_PDATE:[1900-01-01 TO {asof}])"
    r = json.loads(cache.get(url_of(EPMC, query=q, format="json", pageSize=1000)))
    rows = r["resultList"]["result"]
    if r["hitCount"] != len(rows):
        raise RuntimeError("Europe PMC result list is incomplete")
    return sorted({x.get("doi") or f"{x['source']}:{x['id']}" for x in rows})


# ---------- parsing ----------
def parse_soft(text):
    """SOFT text -> list of {field: [values]} blocks, with the accession under 'acc'."""
    blocks = []
    for line in text.split("\n"):
        if line.startswith("^"):
            blocks.append({"acc": [line.split("=", 1)[1].strip()]})
        elif line.startswith("!") and " = " in line and blocks:
            k, v = line[1:].split(" = ", 1)
            blocks[-1].setdefault(k.split("_", 1)[1], []).append(v.strip())
    return blocks


def needs_samples(series):
    """False when the series type alone rules out RNA sequencing (arrays, methylation, binding)."""
    types = series.get("type", [])
    return not types or any(t in SEQ_TYPES or not OTHER_TYPE_RE.search(t) for t in types)


def characteristics(sample):
    out = {}
    for k in sorted(k for k in sample if k.startswith("characteristics_ch")):
        for v in sample[k]:
            if ":" in v:
                key, val = v.split(":", 1)
                out.setdefault(key.strip().lower(), val.strip())
    return out


def repeated_fields(sample):
    """Characteristic names that one sample gives with two or more different values."""
    seen = {}
    for k in sample:
        if k.startswith("characteristics_ch"):
            for v in sample[k]:
                if ":" in v:
                    key, val = v.split(":", 1)
                    seen.setdefault(key.strip().lower(), set()).add(val.strip().lower())
    return {k for k, v in seen.items() if len(v) > 1}


def sample_text(sample):
    keys = ("title", "source_name_ch1", "characteristics_ch1", "description")
    return " | ".join(v for k in keys for v in sample.get(k, []))


# ---------- gates ----------
def norm_id(v):
    return re.sub(r"[^a-z0-9]", "", v.lower())


def donor_gate(samples):
    """Explicit animal field on every sample, >= 2 distinct real values. Weaker is no pass."""
    chars = [characteristics(s) for s in samples]
    keys = sorted({k for c in chars for k in c if DONOR_KEY_RE.match(k)})
    full = [k for k in keys if all(c.get(k) for c in chars)]
    if not full:
        if keys:
            return "UNRESOLVED", None, "animal field present on some samples only"
        if any(REPLICATE_RE.search(sample_text(s)) for s in samples):
            return "UNRESOLVED", None, "replicate labels only, animal identity not stated"
        return "UNRESOLVED", None, "no animal field"
    checked = {*keys, "sex", "gender", "age"}
    if any(repeated_fields(s) & checked for s in samples):
        return "UNRESOLVED", None, "one sample gives two values for an identity field"
    for k in set(keys) - set(full):  # a partly filled field must still agree where it is filled
        for f in full:
            pairs = {(norm_id(c[f]), norm_id(c[k])) for c in chars if c.get(k)}
            if len(pairs) != len({a for a, _ in pairs}) or len(pairs) != len({b for _, b in pairs}):
                return "UNRESOLVED", None, "animal fields disagree"
    groupings = set()
    for k in full:
        vals = [c[k] for c in chars]
        ids = [norm_id(v) for v in vals]
        if any(PLACEHOLDER_RE.fullmatch(i) for i in ids):
            return "UNRESOLVED", None, f"field '{k}' holds placeholder values"
        if any(REPLICATE_RE.search(v) for v in vals):
            return "UNRESOLVED", None, f"field '{k}' holds replicate labels"
        if len(set(ids)) != len({v.lower() for v in vals}):
            return "UNRESOLVED", None, f"field '{k}' has spelling variants"
        groupings.add(tuple(ids.index(i) for i in ids))
    if len(groupings) > 1:
        return "UNRESOLVED", None, "animal fields disagree"
    for fact in ("sex", "gender", "age"):
        seen = {}
        for i, c in zip(ids, chars, strict=True):
            if c.get(fact):
                seen.setdefault(i, set()).add(c[fact].lower())
        if any(len(v) > 1 for v in seen.values()):
            return "UNRESOLVED", None, f"one animal has two values of '{fact}'"
    n = len(set(ids))
    return ("PASS" if n >= 2 else "FAIL"), n, f"field '{full[0]}' on all samples"


def window_gate(samples):
    """Day ages against the query days. PASS needs a sample inside the window; ages on both sides
    with none inside stay UNRESOLVED; FAIL only if every sample has a day age, all on one side."""
    days = [
        [int(x.group(2)) for x in AGE_RE.finditer(sample_text(s)) if "W" not in x.group(1).upper()]
        for s in samples
    ]
    flat = [d for ds in days for d in ds]
    if any(QUERY_DAYS[0] <= d <= QUERY_DAYS[1] for d in flat):
        return "PASS"
    one_side = flat and (max(flat) < QUERY_DAYS[0] or min(flat) > QUERY_DAYS[1])
    return "FAIL" if one_side and all(days) else "UNRESOLVED"


def verdict_of(g):
    vals = set(g.values())
    return "FAIL" if "FAIL" in vals else "PASS" if vals == {"PASS"} else "UNRESOLVED"


def classify_series(acc, series, samples, query_gsms, query_people):
    """Gate values for one GEO series. `samples` are all its samples, every organism, or None
    when needs_samples ruled the series out (no sample record is fetched then)."""
    if samples is None:
        return {
            "source": "GEO",
            "accession": acc,
            "verdict": "FAIL",
            "gates": {"single_cell_rna": "FAIL", "donor": "UNRESOLVED"},
            "n_animals": None,
        }
    mac = [s for s in samples if any(o.startswith("Macaca") for o in s.get("organism_ch1", []))]
    tissue = [s for s in mac if not CULTURE_RE.search(sample_text(s))]
    stext = " ".join(
        series.get("title", []) + series.get("summary", []) + series.get("overall_design", [])
    )
    files = [f.rsplit("/", 1)[-1] for f in series.get("supplementary_file", [])]
    sfiles = [
        v.rsplit("/", 1)[-1]
        for s in tissue
        for k in sorted(s)
        if k.startswith("supplementary_file")
        for v in s[k]
        if v != "NONE"
    ]
    g, note = {}, {}
    named = samples and all(s.get("organism_ch1") for s in samples)
    g["organism"] = "PASS" if mac else "FAIL" if named else "UNRESOLVED"
    g["in_vivo"] = "PASS" if tissue else "FAIL" if mac else "UNRESOLVED"

    brain = [s for s in tissue if TISSUE_RE.search(sample_text(s))]
    if brain:
        g["tissue"] = "PASS"
    elif tissue and all(OTHER_TISSUE_RE.search(sample_text(s)) for s in tissue):
        g["tissue"] = "UNRESOLVED" if TISSUE_RE.search(stext) else "FAIL"
    else:
        g["tissue"] = "UNRESOLVED"
    pool = brain or tissue

    pre = [s for s in pool if PRENATAL_RE.search(sample_text(s))]
    if pre:
        g["prenatal"] = "PASS"
    elif pool and all(POSTNATAL_RE.search(sample_text(s)) for s in pool):
        g["prenatal"] = "FAIL"
    else:
        g["prenatal"] = "UNRESOLVED"
    pool = pre or pool

    is_rna = [
        s
        for s in pool
        if any("transcriptomic" in v for v in s.get("library_source", []))
        or any(v == "RNA-Seq" for v in s.get("library_strategy", []))
    ]
    sc = [
        s
        for s in is_rna
        if any("single cell" in v for v in s.get("library_source", []))
        or CELL_RE.search(sample_text(s))
    ]
    if sc:
        g["single_cell_rna"] = "PASS"
    elif is_rna:
        bulk = all(re.search(r"\bbulk\b", sample_text(s) + " " + stext, re.I) for s in is_rna)
        g["single_cell_rna"] = "FAIL" if bulk and not CELL_RE.search(stext) else "UNRESOLVED"
    else:
        other = pool and all(
            s.get("library_strategy") and set(s["library_strategy"]) <= OTHER_ASSAYS for s in pool
        )
        g["single_cell_rna"] = "FAIL" if other else "UNRESOLVED"
    pool = sc or is_rna or pool

    if pool:
        g["donor"], n_donor, note["donor"] = donor_gate(pool)
        # A sample can leave the pool only because its record is thin, so the rest must agree.
        if g["donor"] != "UNRESOLVED" and donor_gate(tissue)[0] != g["donor"]:
            g["donor"], note["donor"] = "UNRESOLVED", note["donor"] + " kept, not on the others"
    else:
        g["donor"], n_donor, note["donor"] = "UNRESOLVED", None, "no sample left"
    g["window"] = window_gate(pool)
    g["counts_listed"] = (
        "PASS" if any(COUNT_FILE_RE.search(f) for f in files + sfiles) else "UNRESOLVED"
    )
    g["labels_listed"] = (
        "PASS" if any(LABEL_FILE_RE.search(f) for f in files + sfiles) else "UNRESOLVED"
    )
    g["no_lineage"] = "UNRESOLVED" if LINEAGE_RE.search(stext) else "PASS"

    people = {p.lower() for p in series.get("contributor", []) + series.get("contact_name", [])}
    if acc == QUERY_SERIES or {s["acc"][0] for s in samples} & query_gsms:
        g["independent"] = "FAIL"
    else:
        g["independent"] = "UNRESOLVED" if people & query_people else "PASS"

    ages = sorted(
        {
            (m.group(1).upper().replace("EMBRYONIC_DAY:", "E"), int(m.group(2)))
            for s in pool
            for m in AGE_RE.finditer(sample_text(s))
        }
    )
    return {
        "source": "GEO",
        "accession": acc,
        "verdict": verdict_of(g),
        "gates": g,
        "donor_evidence": note["donor"],
        "n_animals": n_donor,
        "n_samples": len(samples),
        "n_samples_kept": len(pool),
        "ages": [f"{a}{n}" for a, n in ages],
        "sample_fields": sorted({k for s in pool for k in characteristics(s)}),
        "pubmed": sorted(series.get("pubmed_id", [])),
        "superseries": any(r.startswith("SuperSeries of") for r in series.get("relation", [])),
    }


CXG_CORTEX_RE = re.compile(TISSUE_RE.pattern + r"|brodmann|temporal|cingulate|sulcus|gyrus", re.I)
CXG_PRENATAL_RE = re.compile(
    r"embryonic|fetal|prenatal|carnegie|gestation|organogenesis|post-fertilization", re.I
)


def classify_cxg(datasets, asof):
    rows = []
    for d in datasets:
        if not any(o["label"].startswith("Macaca") for o in d["organism"]):
            continue
        if (d.get("published_at") or "")[:10] > asof:
            continue
        stages = [s["label"] for s in d["development_stage"]]
        labels = [t["label"] for t in d["tissue"]]
        kinds = [t["tissue_type"] for t in d["tissue"]]
        animals = {norm_id(x) for x in d["donor_id"]}
        animals = {x for x in animals if not PLACEHOLDER_RE.fullmatch(x)}
        g = {
            "organism": "PASS",
            "in_vivo": "PASS"
            if "tissue" in kinds
            else "FAIL"
            if kinds and all(re.search(r"culture|organoid|cell line", k) for k in kinds)
            else "UNRESOLVED",
            "tissue": "PASS"
            if any(CXG_CORTEX_RE.search(x) for x in labels)
            else "FAIL"
            if labels and all(OTHER_TISSUE_RE.search(x) for x in labels)
            else "UNRESOLVED",
            "prenatal": "PASS"
            if any(CXG_PRENATAL_RE.search(x) for x in stages)
            else "FAIL"
            if stages and all(POSTNATAL_RE.search(x) for x in stages)
            else "UNRESOLVED",
            # The catalogue lists donor names but not which sample each belongs to.
            "donor": "UNRESOLVED",
            "window": "UNRESOLVED",
            "counts_listed": "PASS",
            "labels_listed": "PASS"
            if len(d["cell_type"]) >= 2
            else "FAIL"
            if d["cell_type"]
            else "UNRESOLVED",
        }
        rows.append(
            {
                "source": "CELLxGENE",
                "accession": d["dataset_id"],
                "verdict": verdict_of(g),
                "gates": g,
                "n_animals": len(animals),
            }
        )
    return rows


ORDER = {"PASS": 0, "UNRESOLVED": 1, "FAIL": 2}


def rank_key(r):
    """Frozen order: verdict, donor gate, number of passed gates, number of animals, accession."""
    g = r["gates"]
    return (
        ORDER[r["verdict"]],
        ORDER[g["donor"]],
        -sum(v == "PASS" for v in g.values()),
        -(r["n_animals"] or 0),
        r["source"],
        r["accession"],
    )


# ---------- run ----------
def gather(cache, asof):
    """Every request the search makes, in a fixed order. Used by both stages."""
    accs = geo_series(cache, asof)
    missing = [a for a in MUST_FIND if a not in accs]
    if missing:
        raise RuntimeError(f"recall check failed, not found by the frozen queries: {missing}")
    soft = {}
    for a in accs:
        series = parse_soft(geo_text(cache, a, "self"))[0]
        samples = parse_soft(geo_text(cache, a, "gsm")) if needs_samples(series) else None
        soft[a] = (series, samples)
    return {
        "soft": soft,
        "cxg": json.loads(cache.get(CXG)),
        "arrayexpress": ae_hits(cache, asof),
        "zenodo": zenodo_hits(cache, asof),
        "epmc": epmc_hits(cache, asof),
    }


def classify(got, asof):
    soft = got["soft"]
    qs, qsam = soft[QUERY_SERIES]
    q_gsms = {s["acc"][0] for s in qsam}
    q_people = {p.lower() for p in qs.get("contributor", []) + qs.get("contact_name", [])}
    rows = [classify_series(a, s, sam, q_gsms, q_people) for a, (s, sam) in soft.items()]
    rows += classify_cxg(got["cxg"], asof)
    rows.sort(key=rank_key)
    return {
        "script_version": VERSION,
        "asof": asof,
        "queries": {
            "geo": list(GEO_QUERIES),
            "arrayexpress": AE_QUERY,
            "zenodo": ZENODO_QUERY,
            "europepmc": EPMC_QUERY,
        },
        "n_by_verdict": {v: sum(r["verdict"] == v for r in rows) for v in ORDER},
        "n_geo": len(soft),
        "n_cellxgene_macaque": sum(r["source"] == "CELLxGENE" for r in rows),
        "shortlist": [r for r in rows if r["verdict"] != "FAIL"],
        "failed": {
            f"{r['source']}:{r['accession']}": sorted(
                k for k, v in r["gates"].items() if v == "FAIL"
            )
            for r in rows
            if r["verdict"] == "FAIL"
        },
        "read_by_hand": {k: got[k] for k in ("arrayexpress", "zenodo", "epmc")},
        "not_searched": ["NeMO", "GSA/CNGB", "Dryad", "Figshare", "lab websites"],
    }


def dump(res):
    return json.dumps(res, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fetch", "classify", "verify"))
    ap.add_argument("--asof", required=True, help="YYYY-MM-DD, upper limit on release dates")
    a = ap.parse_args()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", a.asof):
        ap.error("--asof must be YYYY-MM-DD")
    cache = Cache(CACHE / a.asof, offline=a.stage != "fetch")
    text = dump(classify(gather(cache, a.asof), a.asof))
    out = OUT / f"macref_search_{a.asof}.json"
    if a.stage == "verify":
        again = dump(classify(gather(Cache(CACHE / a.asof, offline=True), a.asof), a.asof))
        ok = text == again and out.exists() and out.read_text("utf-8") == text
        print("VERIFY", "PASS" if ok else "FAIL", hashlib.sha256(text.encode()).hexdigest())
        sys.exit(0 if ok else 1)
    if a.stage == "classify":
        out.write_text(text, "utf-8", newline="\n")
        print(out)
    res = json.loads(text)
    print(a.stage, "requests", len(cache.man), res["n_by_verdict"])
    print("sha256", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()

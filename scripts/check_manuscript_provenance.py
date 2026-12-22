"""Check that the manuscript's numbers can be defended: generated, current, traceable and consistent with the gates.

  python scripts/check_manuscript_provenance.py            # exit 0 if every check passes, 1 otherwise

Checks (standard library only, about a second):
  A. Hand-written text holds no result numbers. Every decimal literal in manuscript/src/main_template.tex and in the
     string constants of the two build scripts must be a pre-registered constant (any number in
     config/frozen_protocol.yaml) or listed with a reason in manuscript/provenance_allowlist.tsv.
  B. main.tex is current: the input fingerprint stored by the build equals the fingerprint of the files now on disk.
  C. Headline consistency: the primary gate results in gates.json (H1, HI, HF, H3) and the calibration error appear in
     main.tex, and H1 and HI appear in the abstract, so a failed gate cannot drop out of the summary.
  D. Synthetic quarantine: no macro is sourced from a synthetic software-test folder, and main.tex names none.
  E. Every macro source is a file of the package; raw public inputs are named 'CBIS-DDSM:<file>' and checked when
     CBIS_CSV_DIR is set.
"""
import ast, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manuscript"))
from fingerprint import fingerprint  # noqa: E402

DEC = re.compile(r"(?<![\w.\\])(\d+\.\d+)(?![\w.])")
DIM = re.compile(r"\d+\.\d+\s*\\?(textwidth|columnwidth|linewidth|textheight|em|ex|pt|cm|mm|in)\b")   # layout sizes, not results


def protocol_constants():
    vals = set()
    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            vals.add(round(float(o), 9))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            for m in DEC.findall(o):
                vals.add(round(float(m), 9))
    try:
        import yaml
        walk(yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml")))
    except ImportError:   # without PyYAML, take every decimal written in the file
        for m in DEC.findall((ROOT / "config" / "frozen_protocol.yaml").read_text()):
            vals.add(round(float(m), 9))
    # The secondary hypotheses' margins and targets are written in the hash-locked code (notebook 09), which is
    # part of the pre-registration: every numeric literal of a locked file counts as a protocol constant too.
    lock = json.load(open(ROOT / "config" / "confirmatory_lock.json"))
    for f in lock["files"]:
        if f.endswith(".py"):
            for n in ast.walk(ast.parse((ROOT / f).read_text())):
                if isinstance(n, ast.Constant) and isinstance(n.value, float):
                    vals.add(round(n.value, 9))
    return vals


def allowlist():
    p = ROOT / "manuscript" / "provenance_allowlist.tsv"; out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                num, _, reason = line.partition("\t")
                if not reason.strip():
                    raise SystemExit(f"provenance_allowlist.tsv: {num!r} has no reason")
                out[round(float(num), 9)] = reason.strip()
    return out


def literal_numbers():
    """(file, line, number) for decimals in the hand-written template and the builders' string constants."""
    hits = []
    tpl = ROOT / "manuscript" / "src" / "main_template.tex"
    for i, line in enumerate(tpl.read_text().splitlines(), 1):
        line = re.sub(r"(?<!\\)%.*", "", line)                          # LaTeX comments
        line = re.sub(r"\\(cite|ref|label|eqref|url|href|doi)\{[^}]*\}", "", line)
        hits += [(tpl, i, m) for m in DEC.findall(DIM.sub("", line))]
    for b in (ROOT / "manuscript" / "build_manuscript.py", ROOT / "manuscript" / "build_supplement.py"):
        tree = ast.parse(b.read_text())
        spec_ids = {id(n.format_spec) for n in ast.walk(tree) if isinstance(n, ast.FormattedValue) and n.format_spec is not None}
        spec_ids |= {id(n.body[0].value) for n in ast.walk(tree)                       # docstrings describe code, not results
                     if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body
                     and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if id(n) in spec_ids:
                continue
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                hits += [(b, n.lineno, m) for m in DEC.findall(DIM.sub("", n.value))]
    return hits


def check_literals():
    ok_vals = protocol_constants(); allow = allowlist(); out = []
    for f, line, num in literal_numbers():
        v = round(float(num), 9)
        if v not in ok_vals and v not in allow:
            out.append(f"A  {f.relative_to(ROOT)}:{line}: literal {num} is neither a protocol constant nor allow-listed. "
                       "Generate it from a result file, or add it to manuscript/provenance_allowlist.tsv with a reason.")
    return out


def check_current(prov):
    fp, n = fingerprint(ROOT)
    if prov.get("inputs_sha256") != fp:
        return [f"B  main.tex is stale: its inputs changed since the last build ({n} input files). Run python manuscript/build_manuscript.py."]
    return []


def headline_numbers(att):
    g = json.load(open(att / "gates.json")); f3 = lambda x: f"{abs(x):.3f}"
    want = {"H1 estimate": f3(g["H1"]["estimate"]["estimate"]), "H1 CI low": f3(g["H1"]["estimate"]["ci95_low"]),
            "H1 CI high": f3(g["H1"]["estimate"]["ci95_high"]), "HI estimate": f3(g["HI"]["estimate"]["estimate"]),
            "HI one-sided bound": f3(g["HI"]["estimate"]["lower_one_sided_95"]), "HF median": f3(g["HF"]["median_oof_auroc_pooled"]),
            "H3 estimate": f3(g["H3"]["estimate"]["estimate"])}
    sh = att / "secondary_holm.csv"
    if sh.exists():
        import csv
        for r in csv.DictReader(open(sh)):
            if r["hypothesis"] == "HC":
                want["HC calibration error"] = f3(float(r["estimate"]))
    return want


def check_headlines(tex, att):
    out = []; want = headline_numbers(att)
    for k, v in want.items():
        if v not in tex:
            out.append(f"C  {k} {v} (gates.json, {att.name}) does not appear in main.tex.")
    ab = re.search(r"\\abstract\{(.*?)\}\s*\n|\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    abstract = next((x for x in ab.groups() if x), "") if ab else ""
    for k in ("H1 estimate", "HI estimate"):
        if want[k] not in abstract:
            out.append(f"C  the abstract does not report the {k} ({want[k]}).")
    return out


def check_synthetic(prov, tex):
    out = [f"D  macro {name} is sourced from a synthetic software test: {m['source']}"
           for name, m in prov.get("macros", {}).items() if "smoke_test" in m["source"] or "synthetic" in m["source"].lower()]
    if re.search(r"smoke\\?_test", tex):
        out.append("D  main.tex names a synthetic software-test folder.")
    return out


def check_sources(prov):
    """Result sources must be files of the package; raw public inputs are recorded as 'CBIS-DDSM:<file name>'."""
    out = []; csv_dir = os.environ.get("CBIS_CSV_DIR")
    for name, m in prov.get("macros", {}).items():
        s = m["source"]
        if s.startswith("CBIS-DDSM:"):
            f = s.split(":", 1)[1]
            if csv_dir and f and not (Path(csv_dir) / f).exists():
                out.append(f"E  macro {name}: raw CSV {f} not found in CBIS_CSV_DIR={csv_dir}")
            continue
        if Path(s).is_absolute():
            out.append(f"E  macro {name} is sourced from outside the package: {s}")
        elif not (ROOT / s).exists():
            out.append(f"E  macro {name}: source {s} does not exist")
    return out


def main():
    sub = ROOT / "manuscript" / "submission"; tex = (sub / "main.tex").read_text(); prov = json.load(open(sub / "provenance.json"))
    fails = check_literals() + check_current(prov) + check_synthetic(prov, tex) + check_sources(prov)
    conf = ROOT / "results" / "real" / "confirmatory"
    if (conf / "UNBLINDING_RECORD.json").exists():
        fails += check_headlines(tex, sorted(conf.glob("attempt_*"), key=lambda p: int(p.name.split("_")[1]))[-1])
    if fails:
        print(f"{len(fails)} provenance problem(s):\n" + "\n".join(fails))
        return 1
    print(f"provenance ok: {len(literal_numbers())} hand-written decimals are protocol constants or allow-listed; main.tex current; "
          f"headline gates consistent; no synthetic source; every source inside the package.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

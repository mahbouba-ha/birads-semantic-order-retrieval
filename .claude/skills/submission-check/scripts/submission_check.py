"""Submission check: rebuild the manuscript and supplement from the result files, then run every check that a referee
or the journal could fail us on. Writes manuscript/submission/submission_check.md and exits 1 if anything fails.

  python .claude/skills/submission-check/scripts/submission_check.py [--no-build] [--dois]

Needs the project's Python (numpy, pandas, PyYAML, matplotlib) and pdflatex/bibtex for the build, and CBIS_CSV_DIR
pointing at the four CBIS-DDSM case-description CSVs. --dois also resolves every DOI in refs.bib through Crossref
(network) and compares the title.
"""
import argparse, json, os, re, shutil, subprocess, sys, urllib.parse, urllib.request
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SUB = ROOT / "manuscript" / "submission"
sys.path.insert(0, str(ROOT / ".claude" / "hooks"))
import defensibility_gate as gate  # noqa: E402

rows = []


def add(check, ok, detail=""):
    rows.append((check, "pass" if ok is True else ("FAIL" if ok is False else str(ok)), detail))


def sh(cmd, timeout=900):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-build", action="store_true"); ap.add_argument("--dois", action="store_true")
    a = ap.parse_args(); py = gate.python()

    msg = gate.check_lock(); add("Code lock verifies", msg is None, msg or "")
    msg = gate.check_attempts(); add("Test partition evaluated exactly once", msg is None, msg or "")

    if not a.no_build:
        if not os.environ.get("CBIS_CSV_DIR"):
            add("Raw CSV folder (CBIS_CSV_DIR) set", False, "set CBIS_CSV_DIR to the folder with the four case-description CSVs")
        rc, out = sh([py, "manuscript/build_manuscript.py"]); add("Manuscript builds", rc == 0, out[-400:] if rc else "")
        rc, out = sh([py, "manuscript/build_supplement.py"]); add("Supplement builds", rc == 0, out[-400:] if rc else "")

    rc, out = sh([py, "scripts/check_manuscript_provenance.py"]); add("Number provenance (A-E)", rc == 0, out.strip()[-1500:])
    rc, out = sh([py, "-m", "pytest", "-p", "no:cacheprovider"]); add("Fast tests", rc in (0, 5), out.strip().splitlines()[-1] if out.strip() else "")

    prov = json.load(open(SUB / "provenance.json"))
    add("No pending marks", prov.get("pending_marks", 0) == 0, f"{prov.get('pending_marks')} left (author-only items count here)")
    add("No undefined references", not prov.get("undefined_refs"), str(prov.get("undefined_refs") or ""))
    w = prov.get("abstract_words_approx", 0); add("Abstract 150-250 words (JDSA)", 150 <= w <= 250, f"about {w} words")

    for name in ("main", "supplementary"):
        log = SUB / f"{name}.log"
        if log.exists():
            n = log.read_text(errors="ignore").count("Overfull \\hbox"); add(f"{name}.pdf: no overfull lines", n == 0, f"{n} overfull")
        if shutil.which("pdfinfo") and (SUB / f"{name}.pdf").exists():
            rc, out = sh(["pdfinfo", str(SUB / f"{name}.pdf")]); m = re.search(r"Pages:\s+(\d+)", out)
            add(f"{name}.pdf pages", "info", m.group(1) if m else "?")

    synth = [p for p in (ROOT / "results").glob("smoke_test_*/**/REPORT.md") if "SYNTHETIC" not in p.read_text(errors="ignore").upper()]
    add("Every synthetic test report carries the SYNTHETIC banner", not synth, ", ".join(str(p.relative_to(ROOT)) for p in synth[:5]))

    if a.dois:
        bib = (ROOT / "manuscript" / "src" / "refs.bib").read_text()
        bad = []
        for entry in re.split(r"\n@", bib):
            d = re.search(r"doi\s*=\s*[{\"]([^}\"]+)", entry, re.I); t = re.search(r"\btitle\s*=\s*[{\"](.+?)[}\"],?\s*\n", entry, re.I | re.S)
            if not d:
                continue
            try:
                req = urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(d.group(1)), headers={"User-Agent": "submission-check"})
                cr_title = json.load(urllib.request.urlopen(req, timeout=20))["message"].get("title", [""])[0]
                if t and SequenceMatcher(None, re.sub(r"\W+", " ", t.group(1)).lower(), cr_title.lower()).ratio() < 0.6:
                    bad.append(f"{d.group(1)}: bib title differs from Crossref '{cr_title[:60]}'")
            except Exception as e:      # network refused, 404 or rate limit: report, do not guess
                bad.append(f"{d.group(1)}: not resolved ({type(e).__name__})")
        add("Every DOI resolves to the cited title (Crossref)", not bad, "; ".join(bad[:8]))

    lines = ["# Submission check", "", "| Check | Result | Detail |", "| --- | --- | --- |"]
    lines += [f"| {c} | {r} | {d.replace('|', '/').replace(chr(10), ' ')[:300]} |" for c, r, d in rows]
    (SUB / "submission_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if any(r == "FAIL" for _, r, _ in rows) else 0


if __name__ == "__main__":
    sys.exit(main())

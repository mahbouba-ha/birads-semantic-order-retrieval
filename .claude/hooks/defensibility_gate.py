#!/usr/bin/env python3
"""Stop hook: the coding assistant cannot end its turn while the work is not defensible.

Checks, in order (each one cheap; the whole gate takes a few seconds):
  1. Code lock: the hash-locked files still match config/confirmatory_lock.json.
  2. Single evaluation: the unblinding record still lists exactly EXPECTED_ATTEMPTS attempt(s).
  3. ruff (bugs only, see pyproject.toml): no syntax errors or undefined names.
  4. pytest: the fast tests pass (tests/; slow ones are skipped).
  5. Manuscript provenance: scripts/check_manuscript_provenance.py passes.
On a failure it exits 2 and the assistant gets the report on stderr and keeps working. When nothing in the project changed
since the last pass, it exits at once. If the same failure comes back on the immediate retry (something the assistant cannot
fix, such as a missing tool), it lets the turn end and shows you the report instead of looping.
Standard library only; the project's Python (CBIS_PYTHON, else .venv/bin/python, else python3) runs the tests.
"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2])).resolve()
STATE = ROOT / ".claude" / ".gate_state.json"
EXPECTED_ATTEMPTS = 1          # the confirmatory evaluation runs once; change only by the investigator's decision
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "shards", "cache", "node_modules"}
BIG = ROOT / "results" / "real_idc" / "bank"


def python():
    for c in (os.environ.get("CBIS_PYTHON"), ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe"):
        if c and Path(c).exists():
            return str(c)
    return shutil.which("python3") or sys.executable


def tree_stamp():
    """Cheap fingerprint of the project: path, size and mtime of every file (the feature bank's arrays excepted)."""
    h = hashlib.sha256()
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        if Path(d) == BIG:
            files = [f for f in files if f.endswith(".json")]
        for f in sorted(files):
            p = Path(d) / f
            if p == STATE:
                continue
            st = p.stat(); h.update(f"{p.relative_to(ROOT)}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_lock():
    lock = json.load(open(ROOT / "config" / "confirmatory_lock.json"))
    fh = {f: sha256_file(ROOT / f) for f in lock["files"]}
    bad = [f for f, h in fh.items() if h != lock["files"][f]]
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(fh.items())).encode()).hexdigest()
    if bad or combined != lock["lock_sha256"]:
        return (f"Code lock broken: {bad or 'combined digest differs'}. Restore the locked files (git checkout -- <file>); "
                "never re-lock without the investigator's documented amendment.")


def check_attempts():
    rec = ROOT / "results" / "real" / "confirmatory" / "UNBLINDING_RECORD.json"
    if rec.exists():
        n = len(json.load(open(rec)).get("attempts", []))
        if n != EXPECTED_ATTEMPTS:
            return (f"The unblinding record lists {n} attempts; {EXPECTED_ATTEMPTS} expected. The test partition was evaluated "
                    "again. Report this to the user at once; do not delete or edit the record.")


def run(cmd, label, tail=2500):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    except FileNotFoundError:
        return f"{label}: {cmd[0]} not found (install it, or set CBIS_PYTHON to the project's Python)."
    except subprocess.TimeoutExpired:
        return f"{label}: timed out after 600 s."
    if r.returncode not in (0, 5):          # pytest exit 5 = no tests collected
        return f"{label} failed:\n{(r.stdout + r.stderr)[-tail:]}"


def main():
    payload = json.load(sys.stdin) if not sys.stdin.isatty() else {}
    state = json.load(open(STATE)) if STATE.exists() else {}
    stamp = tree_stamp()
    if state.get("passed_stamp") == stamp:
        return 0

    py = python(); problems = []
    for check in (check_lock, check_attempts):
        msg = check()
        if msg:
            problems.append(msg)
    ruff = shutil.which("ruff")
    rc = ["check", "--quiet", "--output-format", "concise", "."]
    problems.append(run([ruff] + rc, "ruff") if ruff else run([py, "-m", "ruff"] + rc, "ruff"))
    if (ROOT / "tests").exists():
        problems.append(run([py, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider"], "pytest"))
    if (ROOT / "manuscript" / "submission" / "main.tex").exists():
        problems.append(run([py, "scripts/check_manuscript_provenance.py"], "manuscript provenance"))
    problems = [p for p in problems if p]

    if not problems:
        json.dump({"passed_stamp": tree_stamp()}, open(STATE, "w"))
        return 0
    report = "Defensibility gate: fix these before finishing.\n\n" + "\n\n".join(problems)
    digest = hashlib.sha256(report.encode()).hexdigest()
    if payload.get("stop_hook_active") and state.get("last_failure") == digest:
        # same failure right after the assistant tried again: hand it to the person instead of looping
        print(json.dumps({"systemMessage": report[:4000]}))
        return 0
    json.dump({"last_failure": digest, "passed_stamp": state.get("passed_stamp")}, open(STATE, "w"))
    print(report, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

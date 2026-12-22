"""The manuscript check passes on the release and catches each kind of problem it is meant to catch."""
import importlib.util, json, re, shutil, sys

import pytest


@pytest.fixture()
def checker(root, monkeypatch):
    spec = importlib.util.spec_from_file_location("cmp", root / "scripts" / "check_manuscript_provenance.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_release_passes(root, checker):
    assert checker.main() == 0


def test_typed_result_number_is_caught(root, checker, tmp_path, monkeypatch):
    """A result typed into the template ('about 0.52') is flagged; a protocol threshold (0.55) is not."""
    for rel in ["config", "manuscript/src", "manuscript/build_manuscript.py", "manuscript/build_supplement.py",
                "manuscript/provenance_allowlist.tsv", "src", "notebooks_src", "scripts/run_confirmatory.py"]:
        src, dst = root / rel, tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy(src, dst)
    tpl = tmp_path / "manuscript" / "src" / "main_template.tex"
    tpl.write_text(tpl.read_text() + "\nFine-linear-branching reached only about 0.517, below the 0.55 target.\n")
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    fails = checker.check_literals()
    assert any("0.517" in f for f in fails), fails
    assert not any("literal 0.55 " in f for f in fails)


def test_missing_gate_in_abstract_is_caught(root, checker, attempt):
    tex = (root / "manuscript" / "submission" / "main.tex").read_text()
    h1 = checker.headline_numbers(attempt)["H1 estimate"]
    ab = re.search(r"\\abstract\{.*?\}\s*\n", tex, re.S)
    doctored = tex.replace(ab.group(0), ab.group(0).replace(h1, "X.XXX"))
    assert any("abstract does not report the H1" in f for f in checker.check_headlines(doctored, attempt))


def test_synthetic_source_is_caught(checker):
    prov = {"macros": {"H1": {"value": "0.66", "source": "results/smoke_test_confirm_v132/confirmatory/attempt_0/gates.json"}}}
    assert checker.check_synthetic(prov, "")


def test_outside_source_is_caught(checker):
    assert checker.check_sources({"macros": {"X": {"value": "1", "source": "/home/someone/results/T1.csv"}}})


def test_stale_manuscript_is_caught(root, checker):
    prov = json.load(open(root / "manuscript" / "submission" / "provenance.json"))
    assert checker.check_current(prov) == []
    assert checker.check_current({**prov, "inputs_sha256": "0" * 64})

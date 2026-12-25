"""The method-example figure (scripts/24) must reproduce every stored development within-tie AUC before drawing."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("CBIS_CSV_DIR"), reason="needs the case-description CSVs (CBIS_CSV_DIR)")
def test_method_example_reproduces_development_auc():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "24_figure_method_example.py")], capture_output=True, text=True,
                       env={**os.environ, "MPLBACKEND": "Agg"})
    assert r.returncode == 0, r.stderr[-2000:]   # the script asserts the 1e-12 match before anything is drawn
    assert '"within_tie_auc"' in r.stdout

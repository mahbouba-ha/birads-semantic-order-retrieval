"""Retrieval example with real CBIS-DDSM images: the query chosen by scripts/24 and the first lesions of its descriptor
tie block, in the arbitrary fixed order (descriptors only) and in the soft-concept order. Development data only.

  python scripts/25_figure_retrieval_images.py          (after scripts/24_figure_method_example.py)

Inputs: results/real/post_hoc/figure_method_example/example.json and ranking.csv (written by scripts/24) and the
feature bank's views.parquet (IDC object keys and MD5s). Each crop is streamed from IDC's public bucket into memory
(no DICOM file is written), its MD5 is checked against the bank, and it is shown as cbisret.preprocess_crop prepares it
at 224 x 224 pixels. One view per lesion by a fixed rule: CC if present, else MLO. Pathology is shown as the
evaluation label only; it is not an input to J or S.

Post hoc, computed after unblinding; illustrative; development data; no test data; no gate.
Output: results/real/post_hoc/figure_method_example/fig_retrieval_images.pdf/.png
"""
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr  # noqa: E402

OUT = ROOT / "results" / "real" / "post_hoc" / "figure_method_example"
BUCKET = "https://storage.googleapis.com/idc-open-data/"
FINAL_W = 160 / 25.4
K = 7                     # lesions shown per row
SAME, OTHER = "#0072B2", "#E69F00"


def crop(view):
    import pydicom
    data = urllib.request.urlopen(BUCKET + view.crop_key, timeout=120).read()
    assert hashlib.md5(data).hexdigest() == view.crop_md5, f"MD5 mismatch for {view.view_id}"
    ds = pydicom.dcmread(io.BytesIO(data)); arr = ds.pixel_array
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = arr.max() - arr
    return cr.preprocess_crop(arr, 224)


def main():
    ex = json.loads((OUT / "example.json").read_text()); R = pd.read_csv(OUT / "ranking.csv")
    V = pd.read_parquet(ROOT / "results" / "real_idc" / "bank" / "views.parquet")
    V = V[(V.status == "ok") & (V.partition == "train")]
    def view_of(lid):
        v = V[V.lesion_id == lid].sort_values("view")          # "CC" sorts before "MLO"
        return v.iloc[0]
    rows = [("Descriptors only (arbitrary fixed order inside the tie)", R.sort_values("rank_arbitrary").head(K)),
            ("Descriptors + soft concepts (S order inside the tie)", R.sort_values("rank_S").head(K))]

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(FINAL_W, 2.75))
    gs = fig.add_gridspec(2, K + 1, width_ratios=[1.25] + [1] * K, left=0.01, right=0.99, top=0.9, bottom=0.14, wspace=0.08, hspace=0.42)
    qa = fig.add_subplot(gs[:, 0]); qv = view_of(ex["query"])
    qa.imshow(crop(qv), cmap="gray", vmin=0, vmax=1); qa.set_xticks([]); qa.set_yticks([])
    qa.set_title("(a) Query", loc="left")
    qa.set_xlabel(f"{ex['descriptors']['shape']} /\n{ex['descriptors']['margins']}\n{ex['query_pathology']}, {qv.view}")
    shown = []
    for r, (title, T) in enumerate(rows):
        for k, t in enumerate(T.itertuples()):
            ax = fig.add_subplot(gs[r, k + 1]); v = view_of(t.lesion_id)
            ax.imshow(crop(v), cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
            same = bool(t.same_pathology); col = SAME if same else OTHER
            for s in ax.spines.values():
                s.set_edgecolor(col); s.set_linewidth(2.2 if same else 1.2); s.set_linestyle("-" if same else (0, (2, 1.2)))
            ax.set_xlabel(f"{k + 1}: S {t.S:.2f}", labelpad=1.5)
            if k == 0:
                ttl = ax.set_title(("(b) " if r == 0 else "(c) ") + title, loc="left", x=0.0, ha="left"); ttl.set_in_layout(False)
            shown.append({"row": r, "rank": k + 1, "lesion_id": t.lesion_id, "view_id": v.view_id, "same_pathology": same, "S": float(t.S)})
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=SAME, lw=2.2), Line2D([], [], color=OTHER, lw=1.2, ls=(0, (2, 1.2)))],
               [f"same pathology as the query ({ex['query_pathology']})", "other pathology"],
               loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    fig.savefig(OUT / "fig_retrieval_images.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_retrieval_images.png", dpi=250, bbox_inches="tight")
    (OUT / "retrieval_images_shown.json").write_text(json.dumps({"note": ex["note"], "query_view": qv.view_id, "shown": shown}, indent=1))
    print(OUT / "fig_retrieval_images.pdf")


if __name__ == "__main__":
    main()

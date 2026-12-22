"""Manuscript figure: real CBIS-DDSM training crops as the encoder sees them at 224 and 448 pixels.

  python scripts/15_figure_examples.py --bank results/real_idc/bank --out manuscript/figures/real_examples_224_448.pdf

Views are chosen by a fixed, label-free rule from the training partition of the bank: the calcification views whose
224-pixel downscale factor is nearest the 50th and the 90th percentile of calcification training views, and the mass
view nearest the mass median. Each panel shows the central half of the model input (both sizes cropped to the same
field of view), so detail can be compared at equal display size. Pathology is not shown and was not used.
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def pick(V, task, q):
    T = V[(V.task == task) & (V.partition == "train")].dropna(subset=["audit_downscale_factor"])
    target = np.percentile(T.audit_downscale_factor, q)
    return T.iloc[(T.audit_downscale_factor - target).abs().argsort().iloc[0]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bank", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); bank = Path(a.bank)
    V = pd.read_parquet(bank / "views.parquet"); V = V[V.status == "ok"]
    vids = list(np.load(bank / "view_ids.npy")); C224 = np.load(bank / "crops224_f16.npy", mmap_mode="r"); C448 = np.load(bank / "crops448_f16.npy", mmap_mode="r")
    rows = [("calcification, median crop size", pick(V, "calc", 50)), ("calcification, large crop (90th pct.)", pick(V, "calc", 90)),
            ("mass, median crop size", pick(V, "mass", 50))]
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "savefig.dpi": 400, "pdf.fonttype": 42})
    fig, ax = plt.subplots(len(rows), 2, figsize=(3.5, 1.75 * len(rows) + 0.2))
    meta = []
    for i, (label, r) in enumerate(rows):
        k = vids.index(r.view_id)
        for j, (img, s) in enumerate(((np.asarray(C224[k], np.float32), 224), (np.asarray(C448[k], np.float32), 448))):
            q = s // 4; ax[i, j].imshow(img[q:s - q, q:s - q], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(f"{s} px input")
        ax[i, 0].set_ylabel(f"{label}\ncrop {int(r.crop_rows)} x {int(r.crop_cols)} px", fontsize=7)
        meta.append({"row": label, "view_id": r.view_id, "crop": [int(r.crop_rows), int(r.crop_cols)],
                     "retention_224": r.get("audit_bright_spot_retention"), "retention_448": r.get("audit448_bright_spot_retention")})
    fig.tight_layout(pad=0.3)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, bbox_inches="tight")
    import os
    scratch = Path(os.environ.get("CS_WORKDIR", "/tmp")) / ".cache"; scratch.mkdir(parents=True, exist_ok=True)
    fig.savefig(scratch / "real_examples_check.png", bbox_inches="tight", dpi=200)   # for checking by eye only
    plt.close(fig)
    json.dump(meta, open(str(a.out).replace(".pdf", ".json"), "w"), indent=1, default=str)
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()

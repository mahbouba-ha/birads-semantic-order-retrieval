"""Method overview drawn with real data: the rule-chosen development query of scripts/24 and the lesion that the
soft-concept key ranks first inside its descriptor tie. Same content as the former TikZ overview (Fig. 1): two keys, the
masked training targets (dashed) and the lexicographic order; every value shown is read from stored files.

  python scripts/26_figure_pipeline_real.py            (after scripts/24 and scripts/25)

Inputs: results/real/post_hoc/figure_method_example/{example.json, ranking.csv}; the training case-description rows
(descriptors, via cbisret); results/real/development/dev_arrays_mass.npz (stored out-of-fold calibrated concept
probabilities Q); the feature bank's views.parquet; crops streamed from IDC with MD5 checks (scripts/25).
Checks before drawing: S recomputed from Q with cbisret.sim_fuzzy_minmax equals ranking.csv to 1e-12, and J = 1.

Post hoc, computed after unblinding; illustrative; development data; no test data; no gate. Pathology is not shown.
Output: results/real/post_hoc/figure_method_example/fig_pipeline_real.pdf/.png
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr  # noqa: E402

OUT = ROOT / "results" / "real" / "post_hoc" / "figure_method_example"
CSV_DIR = os.environ.get("CBIS_CSV_DIR", str(ROOT / "data"))
FINAL_W = 160 / 25.4
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#4D4D4D"
_spec = importlib.util.spec_from_file_location("s25", ROOT / "scripts" / "25_figure_retrieval_images.py")
s25 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s25)


def short(term):
    f, v = term.split("=", 1)
    return v.replace("_", " ").lower()


def main():
    ex = json.loads((OUT / "example.json").read_text()); R = pd.read_csv(OUT / "ranking.csv")
    qid = ex["query"]; gid = R.sort_values("rank_S").lesion_id.iloc[0]; s_csv = float(R.set_index("lesion_id").S[gid])
    A = np.load(ROOT / "results" / "real" / "development" / "dev_arrays_mass.npz", allow_pickle=True)
    lid = list(A["lesion_id"]); voc = [str(v) for v in A["vocab"]]; Q = A["Q__resnet18"]
    qq, qg = Q[lid.index(qid)], Q[lid.index(gid)]
    S = float(cr.sim_fuzzy_minmax(np.vstack([qq, qg]))[0, 1]); assert abs(S - s_csv) < 1e-12, (S, s_csv)
    L = cr.lesion_table(cr.load_rows(CSV_DIR, "mass", "train"), "mass").set_index("lesion_id")
    J = cr.primary_key(L.loc[[qid, gid]].reset_index(), "mass")[0, 1]; assert abs(J - 1.0) < 1e-12
    desc = {k: {f: ", ".join(L.loc[k, f + "_items"]).replace("_", " ").lower() or "not recorded" for f in cr.FIELDS["mass"]} for k in (qid, gid)}
    V = pd.read_parquet(ROOT / "results" / "real_idc" / "bank" / "views.parquet"); V = V[(V.status == "ok") & (V.partition == "train")]
    qviews = V[V.lesion_id == qid].sort_values("view"); gview = V[V.lesion_id == gid].sort_values("view").iloc[0]

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(FINAL_W, 4.2))
    def box(x, y, w, h, text, col, lw=1.0, fc="white", va="center"):
        fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01", transform=fig.transFigure,
                                          fc=fc, ec=col, lw=lw))
        if text:
            fig.text(x + w / 2, y + h / 2 if va == "center" else y + h - 0.02, text, ha="center", va=va if va == "center" else "top")
    def arrow(p0, p1, col=GREY, ls="-", text=None, toff=(0, 0)):
        fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8, color=col, lw=1.0, linestyle=ls))
        if text:
            fig.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text, ha="left", va="center", color=col)

    fig.text(0.01, 0.985, "Image path (secondary key S)", color=BLUE, fontweight="bold", va="top")
    fig.text(0.01, 0.265, "Descriptor path (primary key J)", color=ORANGE, fontweight="bold", va="top")
    # query crops (every recorded view), encoder, concept heads
    n = len(qviews); w = 0.072; hh = w * FINAL_W / 4.2
    tiles = [(f"q, {v.view}", v) for v in qviews.itertuples()] + [(f"g, {gview.view}", gview)]
    for i, (lab, v) in enumerate(tiles):
        ax = fig.add_axes([0.01 + i * (w + 0.008), 0.79, w, hh]); ax.imshow(s25.crop(v), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(lab, labelpad=1, fontsize=7)
        if lab.startswith("g"):
            for sp in ax.spines.values():
                sp.set_linestyle((0, (2, 1.2)))
    xe = 0.01 + len(tiles) * (w + 0.008) + 0.02
    box(xe, 0.78, 0.10, 0.15, "frozen\nResNet-18\n(224 px)", BLUE)
    box(xe + 0.13, 0.78, 0.16, 0.15, "masked concept\nheads; view fusion;\nPlatt calibration", BLUE)
    arrow((xe - 0.02, 0.855), (xe, 0.855), BLUE); arrow((xe + 0.10, 0.855), (xe + 0.13, 0.855), BLUE)
    # calibrated concept probabilities (real values) of q and of g
    ax = fig.add_axes([0.625, 0.33, 0.185, 0.385])
    y = np.arange(len(voc)); ax.barh(y - 0.2, qq, height=0.38, color=BLUE, label="query q")
    ax.barh(y + 0.2, qg, height=0.38, color="white", edgecolor=GREY, hatch="////", lw=0.6, label="gallery lesion g")
    ax.set_yticks(y); ax.set_yticklabels([short(v) for v in voc], fontsize=7); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1]); ax.tick_params(labelsize=7)
    ax.set_xlabel("soft concepts: calibrated probability", labelpad=1, fontsize=7); ax.spines[["top", "right"]].set_visible(False)
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper right", bbox_to_anchor=(0.99, 0.95), ncol=1, frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.0)
    arrow((xe + 0.25, 0.78), (xe + 0.25, 0.73), BLUE)
    # S
    box(0.85, 0.47, 0.13, 0.16, f"fuzzy Jaccard\nS(q, g) = {S:.2f}", BLUE)
    arrow((0.815, 0.55), (0.85, 0.55), BLUE)
    # descriptor lane
    dq, dg = desc[qid], desc[gid]
    box(0.01, 0.03, 0.38, 0.19, None, ORANGE)
    fig.text(0.02, 0.205, "BI-RADS descriptors (shape / margin)", va="top", color=ORANGE)
    fig.text(0.02, 0.145, f"query q:     {dq['mass_shape']} / {dq['mass_margins']}", va="top")
    fig.text(0.02, 0.09, f"gallery g:   {dg['mass_shape']} / {dg['mass_margins']}", va="top")
    box(0.45, 0.05, 0.16, 0.15, f"observed-field\nJaccard J(q, g) = {J:g}", ORANGE)
    arrow((0.39, 0.125), (0.45, 0.125), ORANGE)
    arrow((0.33, 0.22), (xe + 0.17, 0.78), GREY, ls="--")
    fig.text(0.355, 0.50, "training targets;\nmasked if\nnot recorded", ha="right", va="center", color=GREY, fontsize=7)
    # lexicographic order
    box(0.85, 0.03, 0.13, 0.36, None, GREY, lw=1.8, fc="#F2F2F2")
    fig.text(0.915, 0.37, "order by\n(J, S, hash);\nJ never\nreversed", ha="center", va="top", fontsize=7.5)
    fig.text(0.915, 0.17, f"J = 1: tie of {ex['top_block_size']},\nordered by S;\ng ranks first", ha="center", va="top", fontsize=7.5)
    arrow((0.915, 0.47), (0.915, 0.39), BLUE); arrow((0.61, 0.125), (0.85, 0.125), ORANGE)
    fig.savefig(OUT / "fig_pipeline_real.pdf"); fig.savefig(OUT / "fig_pipeline_real.png", dpi=250)
    (OUT / "pipeline_real_values.json").write_text(json.dumps({"note": ex["note"], "query": qid, "gallery_lesion": gid,
        "gallery_view": gview.view_id, "J": J, "S": S, "query_concepts": dict(zip(voc, map(float, qq))),
        "gallery_concepts": dict(zip(voc, map(float, qg)))}, indent=1))
    print(OUT / "fig_pipeline_real.pdf")


if __name__ == "__main__":
    main()

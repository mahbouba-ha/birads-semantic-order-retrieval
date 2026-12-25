"""Method figure with real data: one development (training-partition) query, its descriptor tie block, and how the
soft-concept key orders that block. No test-partition data are used and nothing is ranked again on the test set.

  CBIS_CSV_DIR=<folder with the four case-description CSVs> python scripts/24_figure_method_example.py

Inputs (stored before unblinding): the training case-description CSVs and the feature bank (lesion tables, exactly as
in notebook 08), results/real/development/dev_arrays_mass.npz (out-of-fold calibrated ResNet-18 concept probabilities
Q) and results/real/development/dev_within_tie_per_query.csv.

Wiring check: J (observed-field Jaccard) and S (fuzzy min/max Jaccard on Q) are rebuilt with the locked functions of
src/cbisret.py and src/confirm.py, and every eligible mass query's within-tie AUC must equal the stored development value
to 1e-12 before anything is drawn.

Selection rule: among eligible mass development queries whose top tie
block holds 10 to 30 gallery lesions (small enough for this script's chart to draw every lesion of the block, large
enough for a non-trivial tie), the query whose soft-concept within-tie AUC is
closest to the median AUC of all eligible mass development queries; ties broken by lesion id. The example is therefore
typical in within-tie AUC; it is not chosen for how its images look.

Output (only under results/real/post_hoc/figure_method_example/): fig_method_example.pdf/.png and example.json.
Post hoc: written after unblinding, although it reads development data only; the rule was set while writing this
script, when the development AUCs were already published, so it is stated rather than pre-registered.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cbisret as cr, confirm as cf  # noqa: E402

FINAL_W = 160 / 25.4
CSV_DIR = os.environ.get("CBIS_CSV_DIR", str(ROOT / "data"))
BANK = ROOT / "results" / "real_idc" / "bank"
DEV = ROOT / "results" / "real" / "development"
OUT = ROOT / "results" / "real" / "post_hoc" / "figure_method_example"
NOTE = ("post hoc, computed after unblinding; illustrative, from development (training partition, out-of-fold) data stored "
        "before unblinding; no test data; no gate")
SAME, OTHER = "#0072B2", "#E69F00"
WINDOW = (10, 30)   # tie-block sizes eligible for the illustration (selection rule above)


def main():
    task = "mass"
    A = np.load(DEV / f"dev_arrays_{task}.npz", allow_pickle=True)
    D, voc, _ = cf.assemble(CSV_DIR, BANK, task, [cf.PRIMARY], parts=("train",))
    L = D["train"]["L"]
    assert list(L.lesion_id) == list(A["lesion_id"]), "lesion order differs from the stored development arrays"
    assert list(voc) == list(A["vocab"])
    y = L.y.values.astype(int); g = L.patient_id.values
    J = cr.primary_key(L, task, "observed_fields"); Q = A[f"Q__{cf.PRIMARY}"]; S = cr.sim_fuzzy_minmax(Q)
    blocks = cf.tie_blocks(J, g, g, y, y); auc = cf.within_tie(blocks, S)

    stored = pd.read_csv(DEV / "dev_within_tie_per_query.csv")
    stored = stored[(stored.task == task) & (stored.key == f"soft concepts | {cf.PRIMARY}")].set_index("query").auc
    mine = pd.Series(auc, index=L.lesion_id.values).dropna()
    assert set(mine.index) == set(stored.index) and np.allclose(mine[stored.index].values, stored.values, atol=1e-12, rtol=0), \
        "within-tie AUC does not reproduce the stored development values"

    med = float(np.median(mine.values))
    size = np.array([len(b["blk"]) for b in blocks])
    cand = [q for q in range(len(L)) if blocks[q]["eligible"] and WINDOW[0] <= size[q] <= WINDOW[1]]
    q = min(cand, key=lambda i: (abs(auc[i] - med), L.lesion_id.iloc[i]))
    b = blocks[q]; blk = b["blk"]; gal = b["gal"]
    h = cr.tie_hash(L.lesion_id.values)
    by_hash = blk[np.argsort(h[blk])]                       # descriptor-only order inside the tie (arbitrary, fixed)
    by_S = blk[np.lexsort((h[blk], -S[q, blk]))]
    from sklearn.metrics import roc_auc_score
    auc_hash = float(roc_auc_score(b["rel"], -h[blk]))     # the fixed hash order scored like a key: AUC 0.5 in expectation, not per query            # semantic-order-preserving order inside the tie
    order = cf.ranked(J[q, gal], S[q, gal], h[gal]); assert set(gal[order[:len(blk)]]) == set(blk)   # J never reversed

    desc = {f.replace("mass_", ""): ", ".join(L[f + "_items"].iloc[q]).lower().replace("_", " ") or "not recorded" for f in cr.FIELDS[task]}
    levels, counts = np.unique(np.round(J[q, gal], 6), return_counts=True)
    ex = {"note": NOTE, "selection_rule": __doc__.split("Selection rule: ")[1].split("\n\n")[0].replace("\n", " "),
          "query": L.lesion_id.iloc[q], "descriptors": desc, "query_pathology": "malignant" if y[q] else "benign",
          "gallery_size": int(len(gal)), "J_levels": {f"{lv:g}": int(c) for lv, c in zip(levels, counts)},
          "top_block_size": int(len(blk)), "arbitrary_order_auc": auc_hash, "top_block_same_pathology": int(b["rel"].sum()), "gallery_excludes": "the query patient's own lesions", "within_tie_auc": float(auc[q]),
          "median_eligible_auc": med, "eligible_queries": int(len(mine)), "block_size_window": list(WINDOW), "candidates_10_30": int(len(cand))}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "example.json").write_text(json.dumps(ex, indent=1))
    pd.DataFrame({"lesion_id": L.lesion_id.values[blk], "same_pathology": (y[blk] == y[q]).astype(int), "S": S[q, blk],
                  "rank_arbitrary": pd.Series(np.argsort(np.argsort(h[blk])) + 1).values,
                  "rank_S": pd.Series(np.argsort(np.lexsort((h[blk], -S[q, blk]))) + 1).values, "note": NOTE}).to_csv(OUT / "ranking.csv", index=False)
    print(json.dumps(ex, indent=1))

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(FINAL_W, 3.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.2], height_ratios=[0.42, 1])
    a = fig.add_subplot(gs[:, 0]); b1 = fig.add_subplot(gs[0, 1]); b2 = fig.add_subplot(gs[1, 1], sharex=b1)

    # (a) the query's gallery by descriptor similarity J: the top level is one large tie
    x = np.arange(len(levels))
    a.barh(x, counts, color=["#4D4D4D" if lv == levels.max() else "#BDBDBD" for lv in levels], height=0.7)
    a.set_yticks(x); a.set_yticklabels([f"{lv:.2f}" for lv in levels]); a.set_ylabel("Descriptor similarity J to the query")
    a.set_xlabel("Training lesions (gallery)")
    a.set_title(f"(a) Query: shape {desc['shape']},\nmargin {desc['margins']}", loc="left")
    a.annotate(f"top tie block: {len(blk)} lesions", (counts[-1], x[-1]), xytext=(6, 0), textcoords="offset points", ha="left", va="center")

    # (b) the same tie block, ordered by the fixed hash (descriptors only) and by S (soft concepts)
    def row(ax, idx, title, show_s):
        rel = (y[idx] == y[q])
        pos = np.arange(1, len(idx) + 1)
        if show_s:
            ax.bar(pos, S[q, idx], color="#D9D9D9", width=0.8, zorder=1)
            ax.set_ylabel("S(q, g)"); ax.set_ylim(0, 1)
        else:
            ax.set_ylim(0, 1); ax.set_yticks([])
        yy = np.full(len(idx), 0.5 if not show_s else 0.08)
        ax.scatter(pos[rel], yy[rel], marker="o", s=30, color=SAME, zorder=3, label=f"same pathology as the query ({ex['query_pathology']})")
        ax.scatter(pos[~rel], yy[~rel], marker="^", s=30, facecolor="white", edgecolor=OTHER, lw=1.2, zorder=3, label="other pathology")
        ax.set_title(title, loc="left")
    row(b1, by_hash, f"(b) Descriptors only: {len(blk)} lesions tied at J = {levels.max():g}, arbitrary fixed order (AUC {auc_hash:.2f})", False)
    row(b2, by_S, f"(c) Soft concepts reorder the block (within-tie AUC of this query {auc[q]:.2f})", True)
    b2.set_xlabel("Rank inside the top tie block"); b2.set_xticks(np.arange(1, len(blk) + 1, 2))
    h_, l_ = b1.get_legend_handles_labels(); fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    p = OUT / "fig_method_example.pdf"; fig.savefig(p, bbox_inches="tight")
    fig.savefig(OUT / "fig_method_example.png", dpi=200, bbox_inches="tight"); print(p)


if __name__ == "__main__":
    main()

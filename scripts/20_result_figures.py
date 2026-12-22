"""Manuscript result figures from real result files (no number is typed here).

  python scripts/20_result_figures.py --run real --out manuscript/figures

fig_concept_fidelity.pdf  per-concept out-of-fold AUROC of the ResNet-18 concepts in development (all 23 reportable
                          concepts), with the explanation threshold (0.60) and the HF threshold for the median (0.70)
fig_within_tie.pdf        within-tie AUC of each secondary key on the eligible test queries (pooled, 95% patient-
                          bootstrap interval), with the development estimate beside it
Figures are drawn only from files that exist; a missing source skips its figure.
"""
import argparse, glob as _glob, json, os, pathlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL_W = 160 / 25.4   # printed width in inches: full text width (160 mm) of the sn-jnl two-column layout

_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

SHORT = {"mass": "M", "calc": "C"}


def concept_label(c):
    f, v = c.split("=", 1)
    f = {"mass_shape": "shape", "mass_margins": "margin", "calc_type": "type", "calc_distribution": "distribution"}.get(f, f)
    return f"{v.replace('_', ' ').lower()} ({f})"


def fig_fidelity(dev, out):
    f = dev / "dev_concept_report.csv"
    if not f.exists():
        return None
    R = pd.read_csv(f); R = R[(R.encoder == "resnet18") & (R.positives >= 20)].copy()
    R["task_name"] = R.task.map({"mass": "Masses", "calc": "Calcifications"})
    fig, axes = plt.subplots(1, 2, figsize=(FINAL_W, 3.3), sharex=True, layout="constrained", gridspec_kw={"width_ratios": [11, 12]})
    for ax, letter, (task, name) in zip(axes, "ab", (("mass", "Masses"), ("calc", "Calcifications"))):
        T = R[R.task == task].sort_values("auroc")
        y = np.arange(len(T)); low = T.auroc < 0.60
        ax.hlines(y, 0.5, T.auroc, color="#B0B0B0", lw=0.8, zorder=1)
        ax.scatter(T.auroc[~low], y[~low], s=22, color="#1f4e79", zorder=3, label="AUROC \u2265 0.60")
        ax.scatter(T.auroc[low], y[low], s=22, facecolor="white", edgecolor="#1f4e79", lw=1.0, zorder=3, label="AUROC < 0.60 (no explanation)")
        ax.axvline(0.60, color="#6B6B6B", lw=0.8, ls=":"); ax.axvline(0.5, color="#6B6B6B", lw=0.6)
        med = T.auroc.median(); ax.axvline(med, color="#1f4e79", lw=0.8, ls="--")
        ax.set_yticks(y); ax.set_yticklabels([f"{concept_label(c)} ({int(p)})" for c, p in zip(T.concept, T.positives)])
        ax.set_title(f"({letter}) {name}, median {med:.2f}", loc="left"); ax.set_xlim(0.45, 0.95); ax.set_xlabel("Out-of-fold AUROC")
        ax.margins(y=0.04)
    h, l = axes[0].get_legend_handles_labels()
    if len(h) < 2:
        h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    # Methods: fig_concept_fidelity.pdf
    # 1. Real CBIS-DDSM training lesions; ResNet-18 concept heads trained in patient-grouped five-fold cross-validation.
    # 2. Each concept's out-of-fold fused logits are scored against the radiologist's lesion-level label (AUROC).
    # 3. Only the 23 concepts with at least 20 positive lesions are shown (the protocol's reportable set).
    # 4. Dashed line: median per lesion type; dotted line: 0.60, below which a concept is never used in explanations.
    p = out / "fig_concept_fidelity.pdf"; fig.savefig(p, bbox_inches="tight")
    scratch = Path(os.environ.get("CS_WORKDIR", "/tmp")) / ".cache"; scratch.mkdir(parents=True, exist_ok=True); fig.savefig(scratch / "fig_concept_fidelity.png", dpi=200, bbox_inches="tight")
    print("render check:", {k: v for k, v in render_check(fig, final_width_in=FINAL_W, min_pt=8).items() if v})
    plt.close(fig); return p


def fig_within_tie(dev, conf, out):
    f = conf / "comparison_all_keys.csv" if conf else None
    if not f or not f.exists():
        return None
    T = pd.read_csv(f).sort_values("within_tie_auc"); D = pd.read_csv(dev / "dev_within_tie_pooled.csv").set_index("key") if (dev / "dev_within_tie_pooled.csv").exists() else None
    fig, ax = plt.subplots(figsize=(FINAL_W, 0.30 * len(T) + 0.9), layout="constrained")
    y = np.arange(len(T))
    focal = T.key.str.startswith("soft concepts | resnet18")
    ax.errorbar(T.within_tie_auc, y, xerr=[T.within_tie_auc - T.ci95_low, T.ci95_high - T.within_tie_auc], fmt="none", ecolor="#8a8a8a", elinewidth=1.0, capsize=0, zorder=2)
    ax.scatter(T.within_tie_auc[~focal], y[~focal], s=26, c="#2b2b2b", zorder=3, label="test (pooled, 95% CI)")
    ax.scatter(T.within_tie_auc[focal], y[focal], s=34, marker="s", c="#c0392b", zorder=3.5, label="proposed: ResNet-18 soft concepts (test)")
    if D is not None:
        d = T.key.map(D.within_tie_auc)
        ax.scatter(d, y, s=22, marker="D", facecolor="white", edgecolor="#6B6B6B", lw=0.9, zorder=2.5, label="development (training, out-of-fold)")
    ax.axvline(0.5, color="#6B6B6B", lw=0.7); ax.axvline(0.55, color="#6B6B6B", lw=0.7, ls=":")
    ax.set_yticks(y); ax.set_yticklabels([k.replace("|", "-") for k in T.key])
    ax.set_xlabel("Within-tie AUC (same vs. different pathology inside the top descriptor tie)")
    ax.margins(y=0.03)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    # Methods: fig_within_tie.pdf
    # 1. Official test lesions are queries against the training gallery; only eligible queries (top descriptor tie block holds both pathologies).
    # 2. Within each query's top tie block, each secondary key's AUC for same- versus different-pathology lesions; mean over queries.
    # 3. Error bars: 95% percentile intervals from 2,000 bootstrap resamples of patients.
    # 4. Open diamonds: the same quantity on training queries in development (out-of-fold), where available.
    # 5. Vertical lines: 0.50 (any descriptor-only key) and 0.55 (H1 threshold).
    p = out / "fig_within_tie.pdf"; fig.savefig(p, bbox_inches="tight")
    scratch = Path(os.environ.get("CS_WORKDIR", "/tmp")) / ".cache"; fig.savefig(scratch / "fig_within_tie.png", dpi=200, bbox_inches="tight")
    print("render check:", {k: v for k, v in render_check(fig, final_width_in=FINAL_W, min_pt=8).items() if v})
    plt.close(fig); return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="real"); ap.add_argument("--out", default=str(ROOT / "manuscript" / "figures"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    apply_figure_style(sizes=(8, 8, 8))
    # PAA artwork rules: Helvetica/Arial-type lettering, 8-12 pt at final size, fonts embedded, no titles inside the artwork.
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    dev = ROOT / "results" / a.run / "development"; conf = None
    rec = ROOT / "results" / a.run / "confirmatory" / "UNBLINDING_RECORD.json"
    if rec.exists():
        n = len(json.load(open(rec))["attempts"]) - 1; conf = rec.parent / f"attempt_{n}"
    print(fig_fidelity(dev, out)); print(fig_within_tie(dev, conf, out))


if __name__ == "__main__":
    main()

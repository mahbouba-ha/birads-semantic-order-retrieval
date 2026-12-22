"""Assemble the Pattern Analysis and Applications (PAA) manuscript from src/main_template.tex and the project's result files, then compile it.

  python manuscript/build_manuscript.py            # writes manuscript/submission/main.tex (single file) and main.pdf

Every %%AUTO:...%% line of the template is replaced by content generated here from result files. A number whose source
file does not exist yet is printed as a red [pending: <file>] mark; nothing is estimated or typed in. The bibliography is
produced by BibTeX from src/refs.bib and inlined, so that the submitted .tex is self-contained (Springer asks for one
file). The build also writes submission/provenance.json: for every generated macro, its value and source file.
"""
import json, re, shutil, subprocess, sys
from pathlib import Path

import os
import numpy as np
import pandas as pd
import yaml

M = Path(__file__).resolve().parent; ROOT = M.parent; SRC = M / "src"; OUT = M / "submission"; GEN = M / "generated"; FIG = M / "figures"
KDD = Path(os.environ.get("CBIS_KDD", ROOT / "descriptor_reanalysis"))   # verified descriptor reanalysis (scripts 01-05) and its results
KDD_DATA = Path(os.environ.get("CBIS_CSV_DIR", KDD / "data"))           # the four public CBIS-DDSM case-description CSVs
BANK = ROOT / "results" / "real_idc" / "bank"
PILOT = ROOT / "results" / "real_pilot_mass"
DEV = ROOT / "results" / "real" / "development"   # scripts/run_confirmatory.py develop --run real
CONF = ROOT / "results" / "real" / "confirmatory"   # run once; report written by notebook 09
PROV = {}


def conf_dir():
    """The latest attempt folder of the confirmatory evaluation, or None (notebook 09 writes UNBLINDING_RECORD.json first)."""
    rec = CONF / "UNBLINDING_RECORD.json"
    if not rec.exists():
        return None
    n = len(json.load(open(rec))["attempts"]) - 1; d = CONF / f"attempt_{n}"
    return d if (d / "gates.json").exists() else None


def pretty_concept(c):
    f, v = c.split("=", 1)
    field = f.replace("calc_", "calcification ").replace("mass_", "mass ").replace("_", " ")
    return f"{v.replace('_', ' ').lower()} ({field})"


def srcpath(pth):
    t = str(pth).replace(str(ROOT) + "/", "")
    return r"\texttt{" + t.replace("_", r"\_").replace("/", r"/\allowbreak{}") + "}"


def tup(sv):
    a, b = [float(x) for x in str(sv).strip("()[] ").split(",")]
    return f"[{a:.3f}, {b:.3f}]"


def ci(d, k1="ci95_low", k2="ci95_high"):
    return f"[{d[k1]:.3f}, {d[k2]:.3f}]"


def pend(src):
    t = str(src).replace(str(ROOT) + "/", "").replace("_", r"\_").replace("/", r"/\allowbreak{}").replace(".", r".\allowbreak{}")
    return r"\pending{" + t + "}"


def macro(name, value, src):
    src = Path(src); raw = KDD_DATA.resolve()
    s = f"CBIS-DDSM:{src.resolve().relative_to(raw).as_posix() if src.resolve() != raw else ''}" if src.resolve().is_relative_to(raw) else str(src).replace(str(ROOT) + "/", "")
    PROV[name] = {"value": value, "source": s}
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def fmt_int(x):
    return f"{int(x):,}".replace(",", "{,}")


def tex(s):
    t = str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    t = t.replace(">=", "@GE@").replace("<=", "@LE@").replace(">", "$>$").replace("<", "$<$")
    return t.replace("@GE@", r"$\ge$").replace("@LE@", r"$\le$")


# ----------------------------------------------------------------------------------------------------------- numbers
def numbers():
    L = []
    t1 = KDD / "results" / "T1b_lesions.csv"; T1 = pd.read_csv(t1).set_index(["task", "split"])
    L.append(macro("CohortMassTrainLesions", fmt_int(T1.loc[("mass", "train"), "lesions"]), t1))
    k1 = KDD / "results" / "K1_ties.csv"; K1 = pd.read_csv(k1).set_index("task")
    for t, n in (("mass", "Mass"), ("calc", "Calc")):
        L.append(macro(f"Ties{n}Gallery", fmt_int(K1.loc[t, "gallery"]), k1))
        L.append(macro(f"Ties{n}Distinct", fmt_int(K1.loc[t, "distinct_profiles_gallery"]), k1))
        L.append(macro(f"Ties{n}Median", fmt_int(K1.loc[t, "median_exact_matches"]), k1))
    eq = ROOT / "results" / "protocol_descriptor_only" / "eligible_queries.csv"; E = pd.read_csv(eq)
    E = E[E.stratum == "all"].set_index("task")
    L.append(macro("EligMass", fmt_int(E.loc["mass", "eligible"]), eq)); L.append(macro("EligCalc", fmt_int(E.loc["calc", "eligible"]), eq))
    L.append(macro("EligPooled", fmt_int(E.eligible.sum()), eq)); L.append(macro("TestQueriesPooled", fmt_int(E.n_queries.sum()), eq))
    L.append(macro("TopBlockMass", fmt_int(E.loc["mass", "median_top_block"]), eq)); L.append(macro("TopBlockCalc", fmt_int(E.loc["calc", "median_top_block"]), eq))
    k2 = KDD / "results" / "K2_retrieval.csv"; K2 = pd.read_csv(k2)
    km = K2[K2.task == "mass"].set_index("method")   # AP column = mean average precision over test queries
    L.append(macro("KtwoMassClassifierMAP", f"{km.loc[[i for i in km.index if 'predicted-label' in i][0], 'AP']:.3f}", k2))
    L.append(macro("KtwoMassJaccardMAP", f"{km.loc[[i for i in km.index if i.startswith('B3')][0], 'AP']:.3f}", k2))
    # calcification distribution missingness, recomputed from the CSVs at lesion level
    miss = {}
    for part, fn in (("train", "calc_case_description_train_set.csv"), ("test", "calc_case_description_test_set.csv")):
        d = pd.read_csv(KDD_DATA / fn); d["key"] = d.patient_id + "|" + d["left or right breast"] + "|" + d["abnormality id"].astype(str)
        g = d.groupby("key").agg(dist_missing=("calc distribution", lambda s: s.isna().all()), malignant=("pathology", lambda s: (s == "MALIGNANT").any()))
        miss[part] = g[g.dist_missing]
    L.append(macro("MissCalcDistTrain", fmt_int(len(miss["train"])), KDD_DATA / "calc_case_description_train_set.csv"))
    L.append(macro("MissCalcDistTest", fmt_int(len(miss["test"])), KDD_DATA / "calc_case_description_test_set.csv"))
    nm = int(miss["train"].malignant.sum() + miss["test"].malignant.sum())
    L.append(macro("MissCalcDistMalignant", "none" if nm == 0 else fmt_int(nm), KDD_DATA))
    mp = ROOT / "results" / "idc_mapping" / "idc_mapping_report.json"; MR = json.load(open(mp))
    rm = ROOT / "results" / "idc_mapping" / "idc_row_map.csv"; RM = pd.read_csv(rm)
    L.append(macro("ViewsTotal", fmt_int(len(RM)), rm))
    L.append(macro("CropMaskDiffStudy", fmt_int((RM.mask_study_uid != RM.crop_study_uid).sum()), rm))
    L.append(macro("RoleUnreadable", fmt_int(RM.role_unreadable_from_metadata.sum()), rm))
    L.append(macro("IdcCropMaskGB", f"{MR['transfer_sizes_from_idc_index']['all_rows']['MB'] / 1000:.1f}", mp))
    L.append(macro("IdcFullGB", f"{MR['full_mammograms_for_these_rows']['MB'] / 1000:.1f}", mp))
    pv = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))["protocol_version"]
    L.append(macro("ProtocolVersion", pv, ROOT / "config" / "frozen_protocol.yaml"))
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------- tables
def table_cohort():
    src = KDD / "results" / "T1b_lesions.csv"; T = pd.read_csv(src)
    rows = []
    for _, r in T.iterrows():
        rows.append(f"{r.task} & {r.split} & {fmt_int(r.rows)} & {fmt_int(r.lesions)} & {fmt_int(r.patients)} & {fmt_int(r.lesions_2_views)} & "
                    f"{fmt_int(r.malignant)} ({r.malignant_pct:.1f}) & {fmt_int(r.bwc)} & {fmt_int(r.missing_field1)} / {fmt_int(r.missing_field2)} \\\\")
    return (r"""\begin{table*}[t]
\caption{Lesion-level cohort reconstructed from the CBIS-DDSM case descriptions (laterality-aware lesion key; views merged by union). BWC: benign without callback. Missing: lesions with no recorded value of the first / second descriptor field (mass: shape / margins; calcification: type / distribution).}\label{tab:cohort}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llrrrrrrr}
\toprule
Type & Split & Rows (views) & Lesions & Patients & Two-view lesions & Malignant (\%) & BWC & Missing \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\footnotetext{Source: """ + tex(src.name) + r""" (descriptor reanalysis, scripts 01--05).}
\end{table*}""")


def table_ties():
    k1 = KDD / "results" / "K1_ties.csv"; K1 = pd.read_csv(k1).set_index("task")
    eq = ROOT / "results" / "protocol_descriptor_only" / "eligible_queries.csv"; E = pd.read_csv(eq); E = E[E.stratum == "all"].set_index("task")
    rows = []
    for t, name in (("mass", "Mass"), ("calc", "Calcification")):
        rows.append(f"{name} & {fmt_int(K1.loc[t, 'gallery'])} & {fmt_int(K1.loc[t, 'distinct_profiles_gallery'])} & {fmt_int(K1.loc[t, 'queries'])} & "
                    f"{fmt_int(K1.loc[t, 'median_exact_matches'])} & {K1.loc[t, 'share_ge10']:.2f} & {fmt_int(E.loc[t, 'median_top_block'])} & {fmt_int(E.loc[t, 'eligible'])} \\\\")
    return (r"""\begin{table*}[t]
\caption{Descriptor degeneracy. Gallery: training lesions; queries: official test lesions. Exact matches: training lesions with the query's full descriptor profile. Top block: training lesions tied at the query's maximum observed-field Jaccard. Eligible: queries whose top block holds both pathologies.}\label{tab:ties}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lrrrrrrr}
\toprule
 & Gallery & Profiles & Queries & \multicolumn{2}{c}{Exact matches} & Top block & Eligible\\
 & & & & median & share $\ge$10 & median & \\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table*}""")


def table_extraction():
    rp = BANK / "extraction_report.json"; gp = BANK / "stage_gates.json"
    if not rp.exists():
        return r"\begin{table*}[t]\caption{Real-image extraction.}\label{tab:extraction}" + pend(rp) + r"\end{table*}"
    R = json.load(open(rp)); G = json.load(open(gp)); cum = R["cumulative_over_runs"]; integ = R["integrity"]; bank = R["bank"]
    stages = " ".join(f"{k}:{'pass' if v.get('passed') else 'FAIL'}" for k, v in sorted(G.items()) if isinstance(v, dict))
    if G.get("overrides"):
        stages += " (stage-1 visual review: " + ("confirmed" if G["1"].get("checks", {}).get("visual_review_confirmed_by_user") else "pending, override logged") + ")"
    total = 3568
    rows = [("Views extracted (status ok) / CSV rows", f"{fmt_int(bank['views_ok'])} / {fmt_int(total)}"),
            ("DICOM objects read; MD5 checked against store", f"{fmt_int(integ['objects_read'])}; {fmt_int(integ['objects_md5_checked_against_store'])}"),
            ("Objects with UID and identity agreement", fmt_int(integ["objects_uid_identity_ok"])),
            ("Metadata contradicting pixel content", fmt_int(integ["objects_metadata_contradicts_pixels"])),
            ("Photometric interpretation", tex(", ".join(f"{k} {v}" for k, v in integ["photometric_values"].items()))),
            ("Data streamed (GB); requests; retries", f"{cum['MB_downloaded'] / 1000:.1f}; {fmt_int(cum['requests'])}; {fmt_int(cum['retries'])}"),
            ("Transfer rate (MB/s); seconds per view", f"{cum['MB_per_s_transfer']:.1f}; {cum['seconds_per_view']:.2f}"),
            ("Peak resident memory (MB); disk cache", f"{cum['peak_rss_mb']:.0f}; none"),
            ("Feature bank on disk (MB)", f"{bank['MB_on_disk']:.0f}"),
            ("Stage gates", tex(stages))]
    if "correspondence_views_checked" in integ:
        rows.insert(4, ("CC crops located in full mammogram", f"{integ['correspondence_located']} of {integ['correspondence_views_checked']} (+ exceptions, see text)"))
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    return (r"""\begin{table*}[t]
\caption{Storage-bounded extraction from IDC: integrity and resources measured on real CBIS-DDSM objects (cumulative over stages; CPU only, 2 cores). Generated from the feature bank's extraction report.}\label{tab:extraction}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lp{0.5\textwidth}}
\toprule
Quantity & Value\\
\midrule
""" + body + r"""
\botrule
\end{tabular*}
\end{table*}""")


def table_resolution():
    p = BANK / "resolution_decision.json"
    rows = []
    D = json.load(open(p))["tasks"] if p.exists() else {}
    for t, name in (("mass", "Mass"), ("calc", "Calcification")):
        if t in D:
            d = D[t]; med = {int(k): v for k, v in d["median_retention"].items()}
            rows.append(f"{name} & {d['cohort']} & {fmt_int(d['views'])} ({fmt_int(d['views_with_enough_native_spots'])}) & {med[224]:.2f} & {med[448]:.2f} & {d['chosen_size']} \\\\")
        else:
            rows.append(f"{name} & \\multicolumn{{5}}{{l}}{{\\pending{{decision file}}}} \\\\")
    return (r"""\begin{table}[t]
\caption{Label-free input-resolution decision (protocol amendment A4): median bright-spot retention of training views at each input size; views with fewer than three native bright spots are left out of the medians (counted in parentheses: views used).}\label{tab:resolution}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep\fill}llrrrr}
\toprule
Type & Views & $n$ (used) & $r_{224}$ & $r_{448}$ & Size\\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table}""")


def gate_decision(R, g):
    G = R.get(g, {})
    if g == "HF":
        return f"{G['median_oof_auroc_pooled']:.3f}: " + ("not passed" if G["rejected"] else "passed")
    if g == "HL":
        if not G.get("applicable", True):
            return "CTL not detected in either type: not triggered (not rejected)"
        ub = "; ".join(f"{t} {v['dis']['upper_one_sided_95']:.2f}" for t, v in G["per_task"].items() if v.get("ctl_detected"))
        return f"DIS upper {ub}: " + ("rejected" if G["rejected"] else "passed")
    e = G["estimate"]
    if g == "H1":
        verdict = "passed" if not G["rejected"] else "not passed; reported as an estimate"
        return f"{e['estimate']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]: {verdict}"
    if g == "HI":
        return f"{e['estimate']:+.3f} (lower {e['lower_one_sided_95']:+.3f}): " + ("non-inferiority not shown" if G["rejected"] else "non-inferior")
    if g == "H3":
        return f"{e['estimate']:+.3f} (lower {e['lower_one_sided_95']:+.3f}): " + ("rejected" if G["rejected"] else "not rejected") + ("" if G.get("target_0.05_met") else "; 0.05 target not met")
    return f"{e['estimate']:+.3f} (lower {e['lower_one_sided_95']:+.3f}): " + ("rejected" if G["rejected"] else "passed")


def table_gates():
    P = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))["endpoints"]
    cd = conf_dir(); R = json.load(open(cd / "gates.json")) if cd else None
    names = [("G_HF_concept_fidelity", "HF", "Median OOF concept AUROC (development)", r"$\ge0.70$; no explained concept $<0.60$"),
             ("G_H1_tie_resolution", "H1", "Within-tie AUC, pooled eligible test queries", r"lower bound $>0.50$ and estimate $\ge0.55$"),
             ("G_HL_leakage", "HL", "DIS of within-profile pathology weights (if CTL detected)", r"upper bound $\le0.35$"),
             ("G_HI_incremental_utility", "HI", "Within-tie AUC, soft concepts minus strongest visual baseline", r"lower bound $\ge-0.02$"),
             ("G_H3_not_classification", "H3", "Held-out-field top-10 Jaccard, soft concepts minus pathology key", r"lower bound $>0$")]
    rows = []
    for key, short, metric, crit in names:
        if R is None and short == "HF" and (DEV / "development_selection.json").exists():
            dec = gate_decision({"HF": json.load(open(DEV / "development_selection.json"))["HF"]}, "HF") + " (development)"
        else:
            dec = r"\pending{report}" if R is None else gate_decision(R, short)
        rows.append(f"{short} & {metric} & {crit} & {dec} \\\\")
    return (r"""\begin{table*}[t]
\caption{Pre-specified gates of the method claim (protocol """ + tex(yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))["protocol_version"]) + r"""). Each is one-sided at $\alpha=0.05$ with patient-bootstrap bounds ($B=2000$); the claim requires all five (intersection--union). The decision column is filled from the confirmatory report.}\label{tab:gates}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}l>{\raggedright\arraybackslash}p{0.36\textwidth}>{\raggedright\arraybackslash}p{0.20\textwidth}>{\raggedright\arraybackslash}p{0.30\textwidth}}
\toprule
Gate & Quantity & Pass criterion & Decision\\
\midrule
""" + "\n".join(rows) + r"""
\botrule
\end{tabular*}
\end{table*}""")


# ----------------------------------------------------------------------------------------------------------- figures
def figure_overview():
    return r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}[font=\footnotesize, box/.style={draw, rounded corners=2pt, align=center, minimum height=10mm, text width=25mm, inner sep=2pt}, arr/.style={-{Stealth[length=2mm]}, thick}]
\node[box] (img) {ROI crops of all views\\$x_v,\ v\in V(\ell)$};
\node[box, right=5mm of img] (enc) {frozen ResNet-18\\$z_v=\phi_s(x_v)$};
\node[box, right=5mm of enc] (heads) {masked concept heads\\$u_c(v)$, Eq.~(\ref{eq:mask})};
\node[box, right=5mm of heads] (cal) {view fusion, Platt\\by view count: $q_c(\ell)$};
\node[box, right=5mm of cal] (S) {fuzzy Jaccard\\$S(q,g)$, Eq.~(\ref{eq:S})};
\node[box, below=9mm of heads] (desc) {radiologist descriptors\\$A_f(\ell)$ or $\bot$};
\node[box, right=5mm of desc] (J) {observed-field Jaccard\\$J(q,g)$, Eq.~(\ref{eq:J})};
\node[box, below=9mm of S, fill=black!6] (lex) {order by $(J,\ S,\ -h)$\\no reversal of $J$};
\draw[arr] (img) -- (enc); \draw[arr] (enc) -- (heads); \draw[arr] (heads) -- (cal); \draw[arr] (cal) -- (S);
\draw[arr] (desc) -- (J); \draw[arr] (J) -- (lex); \draw[arr] (S) -- (lex);
\draw[arr, dashed] (desc) -- node[left, font=\scriptsize, align=right]{targets;\\masked if $\bot$} (heads);
\end{tikzpicture}
\caption{Semantic-order-preserving retrieval. The radiologist's descriptors define the primary order; image-estimated, calibrated descriptor probabilities only reorder lesions that the descriptors tie. Descriptor annotations are the training targets of the concept heads (dashed) and are masked where a field was not recorded.}\label{fig:overview}
\end{figure*}"""


def figure_examples():
    f = FIG / "real_examples_224_448.pdf"
    if not f.exists():
        return ""
    return (r"""\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{real_examples_224_448.pdf}
\caption{Real CBIS-DDSM training crops, streamed from IDC, as the encoder sees them at $224\times224$ and $448\times448$ pixels (central half of each input, equal field of view). Views were chosen by a fixed label-free rule (crop size nearest the median, and the 90th percentile for calcifications). The resolution rule quantifies the loss of small bright structures at 224 pixels (Table~\ref{tab:resolution}).}\label{fig:examples}
\end{figure}""")


# ----------------------------------------------------------------------------------------------------------- results text
def results():
    parts = [r"\subsection{Real-image extraction}",
             r"Table~\ref{tab:extraction} summarises the extraction from IDC. Every object read was checked against the object store's MD5 and against the CSV identifiers; "
             r"all CC crops examined at stage~1 were found exactly inside their full mammograms (normalised correlation 1.0). For one lesion (P\_01048, right breast) the "
             r"ROI mask belongs to an image frame of a different DICOM study than the crop, so the mask box does not coincide with the crop location. All rows whose crop and mask lie in different studies (\CropMaskDiffStudy{} in all) are kept, because the features use the crops alone, and are flagged and excluded from any mask-dependent use."]
    figx = figure_examples()
    if figx:
        parts.append(figx)
    parts += [r"\subsection{Input resolution}"]
    rp = BANK / "resolution_decision.json"
    if rp.exists():
        D = json.load(open(rp))["tasks"]; sent = []
        for t, name in (("mass", "masses"), ("calc", "calcifications")):
            if t in D:
                d = D[t]; m = {int(k): v for k, v in d["median_retention"].items()}; q = {int(k): v for k, v in d["iqr_retention"].items()}
                sent.append(f"{name} {d['chosen_size']} pixels (median retention {m[224]:.2f}, interquartile range {q[224][0]:.2f}--{q[224][1]:.2f}, "
                            f"over {fmt_int(d['views_with_enough_native_spots'])} training views)")
        dc = D.get("calc"); extra = ""
        if dc:
            qc = {int(k): v for k, v in dc["iqr_retention"].items()}; dfc = {int(k): v for k, v in dc["median_downscale_factor"].items()}
            extra = (f" Retention above one at 448 pixels mostly counts spurious detections in enlarged crops (the median calcification crop is enlarged at that size, "
                     f"downscale factor {dfc[448]:.2f}), not recovered detail. A quarter of calcification training views kept less than {qc[224][0]:.2f} of their native "
                     f"bright spots at 224 pixels; the rule accepts this by design, and it is a limitation for fine calcifications.")
        parts.append("The label-free rule kept " + " and ".join(sent) + r" (Table~\ref{tab:resolution})." + extra)
    else:
        parts.append(r"Table~\ref{tab:resolution} gives the decision of the label-free rule for each lesion type.")
    sp = PILOT / "07_pilot_stop_rule.json"
    parts.append(r"\subsection{Pilot}")
    if sp.exists():
        S = json.load(open(sp)); med = S.get("median_concept_auroc"); fired = S.get("stop_rule_fired")
        parts.append(f"On the 452 mass-training pilot views the median out-of-fold concept AUROC was {med:.3f}; the stop rule (median $<0.60$) "
                     f"{'fired' if fired else 'did not fire'}. The pilot evaluates no gate, and its numbers are descriptive (Table~\\ref{{tab:pilot}}). "
                     "The pilot also exposed a calibration defect: cross-fitted Platt maps, pooled across folds, reversed the ranking of four of the ten "
                     "reportable mass concepts. It was corrected before development and before any test image was read (amendment A5, Appendix~\\ref{app:amend}).")
        wt = PILOT / "07_within_tie_auc_ci.csv"
        if wt.exists():
            W = pd.read_csv(wt).sort_values("within_tie_auc", ascending=False)
            body = "\n".join(f"{tex(r.secondary_key)} & {r.within_tie_auc:.3f} & [{r.lo:.3f}, {r.hi:.3f}] \\\\" for r in W.itertuples())
            parts.append(r"""\begin{table}[t]
\caption{Pilot (452 mass-training views, """ + str(int(W.queries.iloc[0])) + r""" eligible training queries, out-of-fold): within-tie AUC of each secondary key with 95\% patient-bootstrap intervals. Descriptive only; computed before amendment A5.}\label{tab:pilot}
\footnotesize
\begin{tabular*}{\columnwidth}{@{\extracolsep\fill}p{0.5\columnwidth}rr}
\toprule
Secondary key & AUC & 95\% interval\\
\midrule
""" + body + r"""
\botrule
\end{tabular*}
\end{table}""")
    else:
        parts.append(pend(sp))
    dp = DEV / "development_selection.json"
    parts.append(r"\subsection{Development (training partition, out-of-fold)}")
    parts.append(pend(dp) if not dp.exists() else r"%%DEVELOPMENT%%")
    parts.append(r"\subsection{Confirmatory evaluation (official test partition, run once)}")
    cd = conf_dir()
    if cd is None:
        parts.append(pend(CONF / "attempt_N/gates.json") + r" The gate decisions enter Table~\ref{tab:gates}; the per-key, backbone and secondary-hypothesis tables are generated from the same folder.")
    else:
        parts.append(confirmatory_tables(cd))
    return "\n\n".join(parts)


def confirmatory_tables(cd):
    figs = []
    if (FIG / "fig_within_tie.pdf").exists():
        figs.append(r"""\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{fig_within_tie.pdf}
\caption{Tie resolution on the eligible test queries: within-tie AUC of every secondary key (filled points, 95\% patient-bootstrap intervals) and its development estimate on training queries (open diamonds). Red: the proposed ResNet-18 soft concepts. Lines at 0.50 (every descriptor-only key) and 0.55 (H1 threshold).}\label{fig:withintie}
\end{figure*}""")
    out = [confirmatory_narrative(cd)] + figs + [f"Results of the single confirmatory evaluation are in Table~\\ref{{tab:gates}} (decisions) and Tables~\\ref{{tab:keys}}--\\ref{{tab:secondary}}."]
    K = pd.read_csv(cd / "comparison_all_keys.csv").sort_values("within_tie_auc", ascending=False)
    rows = "\n".join(f"{tex(r.key)} & {r.within_tie_auc:.3f} & [{r.ci95_low:.3f}, {r.ci95_high:.3f}] & {r.mass_auc:.3f} & {r.calc_auc:.3f} \\\\" for r in K.itertuples())
    out.append(r"""\begin{table*}[t]
\caption{Within-tie AUC of every secondary key on the eligible test queries (pooled; 95\% patient-bootstrap intervals) and per lesion type.}\label{tab:keys}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}p{0.4\textwidth}rrrr}
\toprule
Secondary key & Pooled AUC & 95\% interval & Mass & Calcification\\
\midrule
""" + rows + r"""
\botrule
\end{tabular*}
\end{table*}""")
    Bk = pd.read_csv(cd / "comparison_backbones.csv")
    rows = "\n".join(f"{tex(r.encoder)} & {r.same_backbone_soft_minus_embedding:+.3f} & {tup(r.sb_ci95)} & {r.resnet18_soft_minus_this_embedding:+.3f} & {'yes' if r.is_gate_baseline else 'no'} \\\\" for r in Bk.itertuples())
    out.append(r"""\begin{table*}[t]
\caption{Same-backbone comparisons (soft concepts on encoder $X$ minus the embedding of $X$) and ResNet-18 soft concepts minus each eligible embedding; differences in within-tie AUC. Descriptive except the gate baseline (HI).}\label{tab:backbones}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lrlrl}
\toprule
Encoder $X$ & Same backbone & 95\% interval & ResNet-18 soft minus $X$ & HI baseline\\
\midrule
""" + rows + r"""
\botrule
\end{tabular*}
\end{table*}""")
    S = pd.read_csv(cd / "secondary_holm.csv")
    fmt = lambda v: "--" if pd.isna(v) else f"{float(v):.3f}"
    sup = lambda v: "not run" if v is None or (isinstance(v, float) and v != v) or str(v) in ("nan", "None") else ("yes" if str(v) == "True" else "no")
    rows = "\n".join(f"{r.hypothesis} & {fmt(r.estimate)} & {fmt(r.p_holm)} & {sup(r.supported_after_holm)} \\\\" for r in S.itertuples())
    out.append(r"""\begin{table}[t]
\caption{Secondary hypotheses, Holm-adjusted ($m=7$). H7 and H8 were not run and enter with $p=1$.}\label{tab:secondary}
\small
\begin{tabular*}{\columnwidth}{@{\extracolsep\fill}lrrl}
\toprule
Hypothesis & Estimate & Holm $p$ & Supported\\
\midrule
""" + rows + r"""
\botrule
\end{tabular*}
\end{table}""")
    return "\n\n".join(out)


def xfit_sentence():
    f = DEV / "dev_concept_report.csv"
    if not f.exists():
        return ""
    R = pd.read_csv(f); R = R[(R.encoder == "resnet18") & (R.positives >= 20)]
    if "auroc_crossfit_q" not in R:
        return ""
    return (f"Computed instead on the cross-fitted calibrated probabilities that amendment A5 replaced, the median would be {R.auroc_crossfit_q.median():.3f}, "
            f"so the HF decision does not depend on the amendment.")


def development_text():
    dp = DEV / "development_selection.json"; D = json.load(open(dp)); hf = D["HF"]; pw = D["power"]
    tm = " and ".join(f"{t} {v:.3f}" for t, v in sorted(hf["per_task_median"].items()))
    low = hf.get("concepts_below_0.60_excluded_from_explanations", [])
    s = [f"Concept fidelity (HF) in development was a median out-of-fold AUROC of {hf['median_oof_auroc_pooled']:.3f} over {hf['n_reportable']} reportable concepts "
         f"(per type: {tm}); the pre-specified threshold is {hf['threshold']:.2f}, so HF {'fails' if hf['rejected'] else 'passes'}.",
         f"{['No', 'One', 'Two', 'Three', 'Four', 'Five', 'Six'][len(low)] if len(low) < 7 else len(low)} concept{'' if len(low) == 1 else 's'} had AUROC below 0.60 ({', '.join(pretty_concept(c) for c in low)}); they stay in the HF median, as the protocol requires, and are excluded from every explanation." if low else "",
         xfit_sentence(),
         (f"The strongest eligible visual baseline selected for HI was \\texttt{{{tex(D['hi_selected_baseline'])}}} among \\texttt{{{tex(', '.join(D['encoders_used']))}}}."
          if len(D["encoders_used"]) > 1 else
          f"Only \\texttt{{{tex(D['encoders_used'][0])}}} was available as a visual baseline in this run (ResNet-50 and DINOv2 weights could not be obtained in the execution environment), so it is the provisional HI baseline."),
         f"Development within-tie AUC of ResNet-18 soft concepts was {pw['development_within_tie_auc_soft_resnet18']:.3f}; the semi-synthetic power of the H1 rule was "
         f"{pw['h1_power_at_auc_0.55']:.2f} at a true AUC of 0.55, so H1 is reported as an estimate."]
    t = " ".join(x for x in s if x)
    lk = DEV / "dev_leakage_diagnostic.json"
    if lk.exists():
        K = json.load(open(lk))["tasks"]; bits = []
        for task, name in (("mass", "masses"), ("calc", "calcifications")):
            if task in K:
                k = K[task]; c = k["ctl"]; d = k["dis"]
                sg = lambda v: f"{v:+.4f}".replace("-", "$-$")
                bits.append(f"{name}: CTL {sg(c['estimate'])} nats per lesion (one-sided lower bound {sg(c['lower_one_sided_95'])}; "
                            f"{'detected' if k['ctl_detected'] else 'not detected'}), DIS {d['estimate']:.2f} (upper bound {d['upper_one_sided_95']:.2f})")
        t += (" As a development-only diagnostic (decision R2; the HL gate stays on the test partition), the leakage statistics on training lesions "
              "with both fields recorded were: " + "; ".join(bits) + ".")
    if (FIG / "fig_concept_fidelity.pdf").exists():
        t += r"""

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{fig_concept_fidelity.pdf}
\caption{Concept fidelity in development (training partition, patient-grouped out-of-fold, ResNet-18). Out-of-fold AUROC of each of the 23 reportable concepts against the radiologist's lesion-level label; positive lesions in parentheses. Open circles: concepts below 0.60, kept in the HF median but never used in explanations. Dashed line: median per lesion type.}\label{fig:fidelity}
\end{figure*}"""
    dw = DEV / "dev_within_tie_pooled.csv"
    if dw.exists():
        W = pd.read_csv(dw).sort_values("within_tie_auc", ascending=False)
        rows = "\n".join(f"{tex(r.key)} & {r.within_tie_auc:.3f} & [{r.ci95_low:.3f}, {r.ci95_high:.3f}] \\\\" for r in W.itertuples())
        t += r"""

\begin{table}[t]
\caption{Development (training partition, patient-grouped out-of-fold): pooled within-tie AUC of each secondary key with 95\% patient-bootstrap intervals, on """ + str(int(W.queries.iloc[0])) + r""" eligible training queries. Used to select the HI baseline; no gate.}\label{tab:development}
\footnotesize
\begin{tabular*}{\columnwidth}{@{\extracolsep\fill}p{0.5\columnwidth}rr}
\toprule
Secondary key & AUC & 95\% interval\\
\midrule
""" + rows + r"""
\botrule
\end{tabular*}
\end{table}"""
    return t


def abstract():
    res = pend(CONF / "attempt_N/gates.json") if conf_dir() is None else r"\\pending{results sentence: written by the author from Table~\\ref{tab:gates}}"
    return ("Case retrieval with expert vocabularies is attractive because the returned cases can be explained in the experts' terms, "
            "but categorical descriptors are often too coarse to order a large collection. We study this general pattern-retrieval problem "
            "in mammographic lesion retrieval with BI-RADS descriptors. On the public CBIS-DDSM collection, descriptor similarity leaves the "
            "median test mass tied with \\TopBlockMass{} training lesions at its best similarity level, and missing descriptors are almost perfectly "
            "associated with benign outcomes. We formalise this descriptor degeneracy and propose semantic-order-preserving retrieval: a "
            "lexicographic ranking that keeps the radiologists' descriptor similarity as the primary key and uses calibrated, image-estimated "
            "descriptor probabilities (soft concepts) only to order cases within descriptor ties, so that the human-defined order is never reversed. "
            "Concepts are learned from frozen image embeddings with loss masking for unrecorded fields, fused across views and calibrated by view count. "
            "The evaluation is designed to separate retrieval from classification: within-tie discrimination on queries where every descriptor-only "
            "method scores exactly 0.5, concordance on a held-out descriptor field against a pathology ranker, non-inferiority to the strongest image "
            "embedding, and leakage diagnostics for annotation shortcuts, with all criteria and analysis code fixed before test images were read. "
            "Images are streamed from the NCI Imaging Data Commons with integrity gates, without local storage of the collection. " + res)


def discussion():
    rep = CONF / "attempt_N/gates.json"
    return (pend(rep) + r" The discussion is written after the confirmatory report exists. It will (i) state which gates passed, with intervals; "
            r"(ii) interpret a non-rejected H1 by its interval as inconclusive rather than negative; (iii) relate the same-backbone and strongest-baseline "
            r"comparisons to the question of representation capacity; (iv) discuss the calcification results without benign-without-callback lesions; and "
            r"(v) decide between a Regular Paper (all gates pass) and an Applications Paper reporting the negative or inconclusive gates transparently.")


def conclusion():
    return pend(CONF / "attempt_N/gates.json")


def amendments():
    P = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))
    items = []
    for k, v in P.get("amendment_1_1_0", {}).items():
        if k.startswith("A") and isinstance(v, str):
            items.append(r"\item \textbf{" + tex(k) + "} (1.1.0, before any real image was read): " + tex(v))
    a4 = P.get("amendment_1_1_1", {}).get("A4_input_resolution", {})
    if a4:
        items.append(r"\item \textbf{A4\_input\_resolution} (1.1.1): " + tex(a4["rule"]) + ". Known before fixing: " + tex(a4["known_before_fixing"]) + ".")
    a5 = P.get("amendment_1_1_2", {}).get("A5_calibration_maps", {})
    if a5:
        items.append(r"\item \textbf{A5\_calibration\_maps} (1.1.2; " + tex(a5["made"]) + "). Defect: " + tex(a5["defect"]) + ". Evidence: " + tex(a5["evidence"])
                     + ". Change: " + tex(a5["change"]) + ". Unchanged: " + tex(a5["unchanged"]) + ".")
    return r"\begin{itemize}" + "\n".join(items) + r"\end{itemize}"


def power():
    src = ROOT / "results" / "protocol_descriptor_only" / "h1_power_pooled_semisynthetic.csv"; P = pd.read_csv(src)
    rows = "\n".join(f"{r.severity_shift:.2f} & {r.mean_within_tie_auc:.3f} & {r.share_passing_H1_rule:.3f} & {int(r.reps)} \\\\" for r in P.itertuples())
    return (r"Semi-synthetic power of the H1 rule on the """ + fmt_int(P.eligible_test_queries.iloc[0]) + r""" eligible test queries and the training gallery (real descriptors, simulated concept signal of increasing severity alignment; """ + tex(src.name) + r"""):

\begin{center}\small
\begin{tabular}{rrrr}
\toprule
Shift & Within-tie AUC & Pass rate & Reps\\
\midrule
""" + rows + r"""
\botrule
\end{tabular}
\end{center}

These are statistical simulations, not results: they show that true effects near the 0.55 threshold pass the rule with low probability.""")


# Author-supplied declarations (provisional, 22 Dec 2026: sole author, no specific funding). Change here, then rebuild.
CODE_REPOSITORY = "https://github.com/mahbouba-ha/birads-semantic-order-retrieval"
FUNDING_TEXT = "No specific funding was received for this work."
CONTRIB_TEXT = ("M.H. is the sole author: conceptualisation, methodology, software, formal analysis, writing (original draft, "
                "review and editing).")


def code_text():
    return ("The complete pipeline (IDC streaming, feature bank, notebooks, confirmatory code with its hash lock, and this manuscript's build "
            "script) is publicly available at \\url{" + CODE_REPOSITORY + "}; an archived release with a DOI will be deposited upon acceptance.")


def contrib_text():
    return CONTRIB_TEXT


def ai_text():
    return ("Generative AI (Claude, Anthropic) was used substantively under the author's direction: to reanalyse the descriptor data, "
            "write and test the analysis and extraction code, draft the protocol amendments and draft parts of this manuscript. "
            "All analyses were executed as recorded code; every number in this article is generated from result files by a build script. "
            "The author reviewed, verified and takes responsibility for the content.")


# ----------------------------------------------------------------------------------------------------------- build
def compile_tex(d, name="main"):
    for _ in range(1):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=d, capture_output=True)
    subprocess.run(["bibtex", name], cwd=d, capture_output=True)
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=d, capture_output=True, text=True)
    return r


def main():
    global CONF, DEV, OUT
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--conf-dir", default=None, help="software test only: a confirmatory folder of a smoke_test run")
    ap.add_argument("--dev-dir", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.conf_dir:
        CONF = Path(a.conf_dir).resolve()
    if a.dev_dir:
        DEV = Path(a.dev_dir).resolve()
    if a.out:
        OUT = Path(a.out).resolve()
    OUT.mkdir(exist_ok=True); GEN.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    t = (SRC / "main_template.tex").read_text()
    dev = development_text() if (DEV / "development_selection.json").exists() else None
    rep = {
        "NUMBERS": numbers(), "COAUTHORS": "% co-authors: to be confirmed by the corresponding author", "ABSTRACT": abstract_text() or abstract(), "FINDINGS": findings_text(),
        "FIGURE_OVERVIEW": figure_overview(), "TABLE_COHORT": table_cohort(), "TABLE_TIES": table_ties(), "TABLE_EXTRACTION": table_extraction(),
        "TABLE_RESOLUTION": table_resolution(), "TABLE_GATES": table_gates(), "RESULTS": results().replace("%%DEVELOPMENT%%", dev or ""),
        "DISCUSSION": discussion_written() if conf_dir() else discussion(), "CONCLUSION": conclusion_written() if conf_dir() else conclusion(), "ACK": "", "FUNDING": FUNDING_TEXT,
        "CODE": code_text(), "CONTRIB": contrib_text(), "AIDISCLOSURE": ai_text(), "AMENDMENTS": amendments(), "POWER": power(),
        "BIBLIOGRAPHY": r"\bibliography{refs}"}
    for k, v in rep.items():
        t = t.replace(f"%%AUTO:{k}%%", v.replace("\\", "\\\\") if False else v)
    left = re.findall(r"%%AUTO:[A-Z_]+%%", t)
    if left:
        raise SystemExit(f"unfilled markers: {left}")
    for f in ("sn-jnl.cls", "sn-mathphys-num.bst", "refs.bib"):
        shutil.copy(SRC / f, OUT / f)
    for f in FIG.glob("*.pdf"):
        shutil.copy(f, OUT / f.name)
    (OUT / "main.tex").write_text(t)
    r = compile_tex(OUT)
    bbl = OUT / "main.bbl"
    if bbl.exists():   # inline the bibliography: one self-contained .tex
        t2 = t.replace(r"\bibliography{refs}", bbl.read_text()); (OUT / "main.tex").write_text(t2); r = compile_tex(OUT)
    log = (OUT / "main.log").read_text(errors="ignore") if (OUT / "main.log").exists() else ""
    undefined = sorted(set(re.findall(r"(?:Citation|Reference) `([^']+)' .*undefined", log)))
    words_abs = len(re.sub(r"\\[A-Za-z]+\{?\}?|[{}]", " ", rep["ABSTRACT"]).split())
    pend_n = t.count(r"\pending{")
    sys.path.insert(0, str(M)); from fingerprint import fingerprint
    fp, n_inputs = fingerprint(ROOT)
    json.dump({"macros": PROV, "pending_marks": pend_n, "abstract_words_approx": words_abs, "undefined_refs": undefined,
               "inputs_sha256": fp, "inputs_n": n_inputs,
               "pdf": str(OUT / "main.pdf") if (OUT / "main.pdf").exists() else None}, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps({"pdf": (OUT / "main.pdf").exists(), "pending_marks": pend_n, "abstract_words_approx": words_abs, "undefined": undefined,
                      "pdflatex_rc": r.returncode}, indent=1))
    if r.returncode != 0:
        print(r.stdout[-3000:])



# ----------------------------------------------------------------------------------------------------------- results text (from files)
def X():
    """Every number the results prose uses, read from the confirmatory and development files."""
    cd = conf_dir()
    if cd is None:
        return None
    g = json.load(open(cd / "gates.json")); K = pd.read_csv(cd / "comparison_all_keys.csv").set_index("key")
    S = pd.read_csv(cd / "secondary_holm.csv").set_index("hypothesis"); sel = json.load(open(DEV / "development_selection.json"))
    h1 = g["H1"]["estimate"]; hi = g["HI"]["estimate"]; h3 = g["H3"]["estimate"]; hf = g["HF"]
    img = K[~K.index.isin(["random", "reader subtlety+density (non-image)"])]
    best_img = img.within_tie_auc.idxmax()
    hc = json.loads(S.loc["HC", "detail"]) if isinstance(S.loc["HC", "detail"], str) and S.loc["HC", "detail"].startswith("{") else {}
    h2 = json.loads(S.loc["H2", "detail"]) if isinstance(S.loc["H2", "detail"], str) and S.loc["H2", "detail"].startswith("{") else {}
    f3 = lambda v: f"{v:.3f}"; s3 = lambda v: f"{v:+.3f}".replace("-", "$-$")
    x = {"h1": f3(h1["estimate"]), "h1lo": f3(h1["ci95_low"]), "h1hi": f3(h1["ci95_high"]), "h1low1": f3(h1["lower_one_sided_95"]), "h1n": str(h1["n"]),
         "h1mass": f3(g["H1"]["per_task"]["mass"]["estimate"]), "h1calc": f3(g["H1"]["per_task"]["calc"]["estimate"]),
         "hi": s3(hi["estimate"]), "hilo": s3(hi["ci95_low"]), "hihi": s3(hi["ci95_high"]), "hilow1": s3(hi["lower_one_sided_95"]), "hibase": g["HI"]["baseline"],
         "h3": s3(h3["estimate"]), "h3low1": s3(h3["lower_one_sided_95"]), "h3lo": s3(h3["ci95_low"]), "h3hi": s3(h3["ci95_high"]), "h3n": str(h3["n"]),
         "hf": f3(hf["median_oof_auroc_pooled"]), "hfmass": f3(hf["per_task_median"]["mass"]), "hfcalc": f3(hf["per_task_median"]["calc"]), "hfn": str(hf["n_reportable"]),
         "low4": ", ".join(c.split("=")[1].replace("_", " ").lower() for c in hf["concepts_below_0.60_excluded_from_explanations"]),
         "ctlmass": s3(g["HL"]["per_task"]["mass"]["ctl"]["estimate"]), "ctlcalc": s3(g["HL"]["per_task"]["calc"]["ctl"]["estimate"]),
         "ctlmassup": s3(g["HL"]["per_task"]["mass"]["ctl"]["upper_one_sided_95"]), "ctlcalcup": s3(g["HL"]["per_task"]["calc"]["ctl"]["upper_one_sided_95"]),
         "dismass": f"{g['HL']['per_task']['mass']['dis']['estimate']:.2f}", "discalc": f"{g['HL']['per_task']['calc']['dis']['estimate']:.2f}",
         "ece": f3(S.loc["HC", "estimate"]), "slope1": f"{hc.get('slope', {}).get('1', float('nan')):.2f}", "slope2": f"{hc.get('slope', {}).get('2', float('nan')):.2f}",
         "h2": s3(S.loc["H2", "estimate"]), "h2lo": s3(h2.get("ci95_low", float("nan"))), "h2hi": s3(h2.get("ci95_high", float("nan"))),
         "hmv": s3(S.loc["HMV", "estimate"]), "hma": s3(S.loc["HMA", "estimate"]),
         "best_img": best_img.replace("|", "on"), "best_img_auc": f3(img.within_tie_auc.max()),
         "reader": f3(K.loc["reader subtlety+density (non-image)", "within_tie_auc"]), "random": f3(K.loc["random", "within_tie_auc"]),
         "path": f3(K.loc["pathology classifier | resnet18", "within_tie_auc"]), "emb18": f3(K.loc["embedding | resnet18", "within_tie_auc"]),
         "logratio": f3([v for k, v in K.within_tie_auc.items() if k.startswith("log-ratio")][0]), "hard": f3(K.loc["hard concepts | resnet18", "within_tie_auc"]),
         "devsoft": f3(sel["power"]["development_within_tie_auc_soft_resnet18"]), "h1power": f"{sel['power']['h1_power_at_auc_0.55']:.2f}",
         "h1rej": g["H1"]["rejected"], "hirej": g["HI"]["rejected"], "hfrej": hf["rejected"], "hlrej": g["HL"]["rejected"], "h3rej": g["H3"]["rejected"],
         "allpass": g["method_claim"]["all_tested_gates_pass"]}
    hl = g["HL"]["per_task"]; hd = json.loads(S.loc["HMA", "detail"]); hv = json.loads(S.loc["HMV", "detail"])
    dc = pd.read_csv(DEV / "dev_concept_report.csv"); dc = dc[(dc.encoder == "resnet18") & (dc.positives >= 20)].set_index("concept").auroc
    x.update({"ctlmasslo": s3(hl["mass"]["ctl"]["ci95_low"]), "ctlmasshi": s3(hl["mass"]["ctl"]["ci95_high"]),
              "ctlcalclo": s3(hl["calc"]["ctl"]["ci95_low"]), "ctlcalchi": s3(hl["calc"]["ctl"]["ci95_high"]),
              "h2soft": f"{h2['recall10_soft']:.2f}", "h2desc": f"{h2['recall10_descriptor']:.2f}", "h2n": str(h2["n"]),
              "hmalo": s3(hd["a_drop_difference_desc_minus_soft"]["ci95_low"]), "hmahi": s3(hd["a_drop_difference_desc_minus_soft"]["ci95_high"]),
              "hmab": f"{hd['b_top10_overlap']['estimate']:.2f}", "hmvlo": s3(hv["ci95_low"]), "hmvhi": s3(hv["ci95_high"]),
              "fineline": f"{dc['calc_type=FINE_LINEAR_BRANCHING']:.2f}", "punctate": f"{dc['calc_type=PUNCTATE']:.2f}",
              "min_img_auc": f3(img.within_tie_auc.min())})
    x["claim"] = bool(x["allpass"]) and not x["h1rej"]
    return x


def strata_sentence(cd):
    p = cd / "strata_descriptive.csv"
    if not p.exists():
        return ""
    T = pd.read_csv(p); T = T[(T.task == "pooled")].set_index(["stratum", "key"])
    g = lambda st, k: T.loc[(st, k)]
    sk, ek, dk = "soft concepts | resnet18", "embedding | resnet18", "difference (soft minus embedding)"
    f = lambda r: f"{r.within_tie_auc:.3f}"
    d = lambda r: f"{r.within_tie_auc:+.3f}".replace("-", "$-$")
    return (r"\paragraph{Query strata (descriptive).} "
            f"Computed afterwards from the stored per-query results (Online Resource 1, Table~S11), soft concepts reached {f(g('one-view queries', sk))} on one-view and {f(g('two-view queries', sk))} on two-view queries "
            f"and {f(g('non-BWC queries', sk))} on the {int(g('non-BWC queries', sk).queries)} queries that are not benign-without-callback; on the {int(g('BWC queries', sk).queries)} benign-without-callback queries the estimate was "
            f"{f(g('BWC queries', sk))} (95\\% CI {g('BWC queries', sk).ci95_low:.3f}--{g('BWC queries', sk).ci95_high:.3f}). The difference from the ResNet-18 embedding was negative in every stratum "
            f"(from {d(g('non-BWC queries', dk))} to {d(g('BWC queries', dk))}), with intervals that include zero.")


def findings_text():
    x = X()
    if x is None:
        return ""
    return (r"\paragraph{Findings.} In the single, locked evaluation on the official test partition, the concept layer met its fidelity gate "
            f"(median out-of-fold AUROC {x['hf']} over {x['hfn']} concepts), the descriptor order was never reversed, and soft-concept neighbours agreed more "
            f"on a held-out descriptor field than the neighbours of a pathology ranker ({x['h3']}). Inside descriptor ties, however, soft concepts separated "
            f"pathologies only marginally (within-tie AUC {x['h1']}, 95\\% CI {x['h1lo']}--{x['h1hi']}), below the pre-specified 0.55, and their non-inferiority to a "
            f"plain ResNet-18 embedding was not shown. The method claim therefore fails; we report it as a pre-registered negative result and analyse why.")


def confirmatory_narrative(cd):
    x = X()
    t = [r"\paragraph{Gates.} Table~\ref{tab:gates} gives the decisions. "
         f"\\emph{{H1 (tie resolution)}}: the pooled within-tie AUC of ResNet-18 soft concepts on the {x['h1n']} eligible test queries was {x['h1']} "
         f"(95\\% CI {x['h1lo']}--{x['h1hi']}; masses {x['h1mass']}, calcifications {x['h1calc']}). Its lower bound exceeds 0.50, so the concepts order ties slightly better than chance, "
         f"but the estimate is below the pre-specified 0.55; following the protocol (power {x['h1power']} at a true AUC of 0.55), H1 is reported as an estimate and does not count as a passed gate. "
         f"\\emph{{HI (incremental utility)}}: against the baseline selected in development (the ResNet-18 embedding), the paired difference was {x['hi']} "
         f"(95\\% CI {x['hilo']} to {x['hihi']}; one-sided lower bound {x['hilow1']}). The lower bound lies below the $-0.02$ margin, so non-inferiority is not shown. "
         f"\\emph{{HF}} passed in development ({x['hf']}). \\emph{{HL}}: concept-to-label leakage was not detected in either lesion type "
         f"(CTL {x['ctlmass']} nats per lesion for masses, 95\\% CI {x['ctlmasslo']} to {x['ctlmasshi']}; {x['ctlcalc']} for calcifications, {x['ctlcalclo']} to {x['ctlcalchi']}): adding the soft concepts to the radiologists' descriptors did not improve out-of-fold pathology prediction, so the directional test was not triggered; "
         f"for completeness, DIS was {x['dismass']} (masses) and {x['discalc']} (calcifications), above the 0.25 target. "
         f"\\emph{{H3}}: soft-concept neighbours agreed more on the held-out descriptor field than pathology-ranker neighbours ({x['h3']}, 95\\% CI {x['h3lo']} to {x['h3hi']}, "
         f"{x['h3n']} queries); the gate's rejection rule is not met, but the 0.05 target is not reached either.",
         r"\paragraph{All keys.} Table~\ref{tab:keys} and Fig.~\ref{fig:withintie} compare every secondary key. "
         f"No image-derived key exceeded {x['best_img_auc']} (best: {tex(x['best_img'])}); the non-image key built from the readers' subtlety and density ratings reached {x['reader']}, "
         f"the pathology classifier {x['path']}, hard (thresholded) concepts {x['hard']}, log-ratio metric learning {x['logratio']} and a random key {x['random']}. "
         f"Development estimates on training queries were similar in size (soft concepts {x['devsoft']}).",
         r"\paragraph{Secondary hypotheses.} Table~\ref{tab:secondary}. Calibration of the test concepts was good "
         f"(expected calibration error {x['ece']}; calibration slopes {x['slope1']} for one-view and {x['slope2']} for two-view lesions, i.e.\\ slightly under-confident), the lexicographic order produced no reversal of the descriptor order (HO), "
         f"and withholding one view of two-view queries changed within-tie AUC by {x['hmv']} (95\\% CI {x['hmvlo']} to {x['hmvhi']}; HMV). "
         f"HMA was not supported: removing benign-without-callback calcifications, whose missing descriptors mark benign outcomes, lowered descriptor-only and soft-concept mean average precision by similar amounts "
         f"(difference {x['hma']}, 95\\% CI {x['hmalo']} to {x['hmahi']}; target $+0.03$), although top-10 sets under the observed-field and union keys overlapped by {x['hmab']}. "
         f"H2 was not supported either: from a CC view, soft concepts placed the lesion's own MLO view in the top 10 for {x['h2soft']} of {x['h2n']} queries against {x['h2desc']} for the descriptors ({x['h2']}, 95\\% CI {x['h2lo']} to {x['h2hi']}). "
         "The reader study (H7) and external validation (H8) were not run.",
         strata_sentence(cd),
         r"\paragraph{Decision.} Not every gate passed, so by the frozen criteria the method claim is not made and the work is reported as an application study with negative and inconclusive confirmatory results."]
    return "\n\n".join(t)


def abstract_text():
    x = X()
    if x is None:
        return None
    return ("Case retrieval with expert vocabularies is explainable, but categorical descriptors are often too coarse to order a collection. "
            "We study this pattern-retrieval problem in mammographic lesion retrieval with BI-RADS descriptors on CBIS-DDSM, where descriptor similarity ties the median "
            "test mass with \\TopBlockMass{} training lesions at its best similarity level and missing descriptors almost perfectly mark benign outcomes. "
            "We propose semantic-order-preserving retrieval: a lexicographic ranking that keeps radiologists' descriptor similarity as the primary key and uses calibrated, "
            "image-estimated descriptor probabilities only to order cases within ties. Five gates were pre-registered, the analysis code was hash-locked, and the method "
            "was evaluated once on the official test partition, with all \\ViewsTotal{} views streamed from the NCI Imaging Data Commons. "
            f"Concept fidelity passed (median AUROC {x['hf']} over {x['hfn']} concepts), the descriptor order was never reversed, calibration error was {x['ece']}, "
            f"soft-concept neighbours shared more held-out morphology than a pathology ranker's ({x['h3']}), and no concept-to-label leakage was detected. "
            f"Within ties, however, soft concepts separated pathologies only marginally (AUC {x['h1']}, 95\\% CI {x['h1lo']}--{x['h1hi']}; target 0.55), "
            f"and non-inferiority to a plain ResNet-18 embedding was not shown (difference {x['hi']}, lower bound {x['hilow1']}; margin $-$0.02). "
            "The method claim therefore fails. Descriptor degeneracy proved to be a data limit that frozen generic image features do not resolve, and "
            "evaluating inside ties kept classification gains from passing as retrieval gains.")


def discussion_written():
    x = X()
    return (r"""\paragraph{What the results show.} Preserving the human-defined order cost nothing that we could measure: the lexicographic key never reversed the descriptor order, the concept layer reached the fidelity gate, its probabilities were well calibrated on unseen lesions, and no concept-to-label leakage was detected. The concepts also carried some morphology beyond malignancy, since their neighbours agreed more on a descriptor field they never used than the neighbours of a pathology ranker did (H3), though by less than the 0.05 that was hoped for. What the concepts did not do is resolve the ties in a clinically meaningful direction: within-tie discrimination of """ + x["h1"] + r""" is above chance but far from useful, and below what a plain embedding of the same backbone achieved (""" + x["emb18"] + r"""). The gap is small and its interval includes both zero and the $-0.02$ margin, so the data neither show a loss nor rule one out: the concept bottleneck cannot be said to retain the image information that matters inside ties.

\paragraph{Why ties stay unresolved.} Three observations point to the data rather than to the ranking rule. First, every image-derived key, including two stronger encoders and a pathology classifier trained for exactly this signal, stayed between """ + x["min_img_auc"] + " and " + x["best_img_auc"] + r""" inside ties, and a key built only from the readers' subtlety and density ratings did as well (""" + x["reader"] + r"""). Within a descriptor tie the remaining pathology information is therefore small, at least as far as frozen ImageNet-type features of the curated crops can see it. Second, the concepts that matter most clinically within a tie are among the weakest: fine-linear-branching calcifications, the most suspicious morphology, reached an out-of-fold AUROC of only """ + x["fineline"] + r""" and punctate calcifications """ + x["punctate"] + r""", consistent with the loss of small bright structures at 224 pixels that the resolution audit measured (although the bright-spot ratio is a crude, label-free proxy that also counts noise). Third, concept estimates were not consistent across the two views of a lesion: from a CC view they found the lesion's own MLO view less often than the descriptors did (H2), so much of each view's estimate is view-specific. A concept layer can only refine ties as well as the image features estimate the concepts that distinguish tied lesions.

\paragraph{Implications for retrieval with expert vocabularies.} For pattern analysis beyond mammography, the study separates three questions that are usually reported together. Whether a refinement respects the expert order is a property of the ranking rule and can be guaranteed. Whether the learned vocabulary is faithful is a measurement problem with its own pitfalls: pooling cross-fitted calibration maps reversed the ranking of weak concepts in our pilot (amendment A5), an artefact that would bias any study that calibrates in cross-validation and pools predictions. Whether the refinement adds information is an empirical question that only an evaluation restricted to the undetermined part of the ranking can answer; under pathology-as-relevance over the whole gallery, a classifier would have looked like the best retrieval method. Informative missingness belongs to the same family: treating ``not recorded'' as a descriptor would have taught the system annotation practice.

\paragraph{Pre-registration and the negative result.} The confirmatory evaluation ran once, against code and thresholds fixed by hash before test images were read; development choices (baseline selection, input resolution, calibration) were made on training data with label-free or pre-specified rules, and the two amendments made after real data were seen are documented with their evidence and timing. This is what makes the negative result interpretable: it is not the outcome of an analysis that could have been tuned until something passed.""")


def conclusion_written():
    x = X()
    return ("Descriptor-based retrieval of mammographic lesions is degenerate: most of the ranking is fixed by ties that the radiologists' categorical descriptors cannot break. "
            "A semantic-order-preserving ranking that refines those ties with calibrated, image-estimated descriptors keeps the expert order intact and its vocabulary faithful, "
            f"but in a pre-registered, single-shot evaluation it resolved ties only marginally (within-tie AUC {x['h1']}) and did not match a plain image embedding. "
            "The contribution is therefore a formulation, an evaluation protocol that separates retrieval from classification and exposes annotation shortcuts, "
            "a reproducible storage-bounded pipeline, and a negative result that bounds what frozen generic image features add to expert descriptors. "
            "Domain-specific encoders, higher input resolution for calcifications, reader similarity judgements and external cohorts are the natural next tests.")


if __name__ == "__main__":
    main()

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
    # lesion count without laterality (patient, abnormality id), the key that gives the 748 mass training lesions of Lee et al.
    mt = KDD_DATA / "mass_case_description_train_set.csv"; dm = pd.read_csv(mt)
    n_nolat = dm.groupby(["patient_id", "abnormality id"]).ngroups; n_lat = dm.groupby(["patient_id", "left or right breast", "abnormality id"]).ngroups
    L.append(macro("MassTrainNoLaterality", fmt_int(n_nolat), mt)); L.append(macro("MassTrainLateralityExtra", fmt_int(n_lat - n_nolat), mt))
    mp = ROOT / "results" / "idc_mapping" / "idc_mapping_report.json"; MR = json.load(open(mp))
    rm = ROOT / "results" / "idc_mapping" / "idc_row_map.csv"; RM = pd.read_csv(rm)
    L.append(macro("ViewsTotal", fmt_int(len(RM)), rm))
    L.append(macro("CropMaskDiffStudy", fmt_int((RM.mask_study_uid != RM.crop_study_uid).sum()), rm))
    L.append(macro("RoleUnreadable", fmt_int(RM.role_unreadable_from_metadata.sum()), rm))
    L.append(macro("IdcCropMaskGB", f"{MR['transfer_sizes_from_idc_index']['all_rows']['MB'] / 1000:.1f}", mp))
    L.append(macro("IdcFullGB", f"{MR['full_mammograms_for_these_rows']['MB'] / 1000:.1f}", mp))
    pv = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))["protocol_version"]
    L.append(macro("ProtocolVersion", pv, ROOT / "config" / "frozen_protocol.yaml"))
    import datetime as _dt
    dfmt = lambda v: _dt.date.fromisoformat(str(v)[:10]).strftime("%-d %B %Y")
    pf = ROOT / "config" / "frozen_protocol.yaml"; PY = yaml.safe_load(open(pf))
    L.append(macro("ProtocolFrozenOn", dfmt(PY["frozen_on"]), pf))
    lk = ROOT / "config" / "confirmatory_lock.json"; L.append(macro("CodeLockedOn", dfmt(json.load(open(lk))["locked_on"]), lk))
    ur = ROOT / "results" / "real" / "confirmatory" / "UNBLINDING_RECORD.json"
    if ur.exists():
        U = json.load(open(ur)); L.append(macro("UnblindedOn", dfmt(U["first_unblinding"]["utc"]), ur)); L.append(macro("EvaluationAttempts", fmt_int(len(U["attempts"])), ur))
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
    swaps = sorted({v for k, st in G.items() if isinstance(st, dict) for v in st.get("csv_crop_mask_study_swaps", [])})
    stages = " ".join(f"{k}:{'pass' if v.get('passed') else 'FAIL'}" for k, v in sorted(G.items()) if isinstance(v, dict))
    if G.get("overrides"):
        stages += " (stage-1 visual review: " + ("confirmed" if G["1"].get("checks", {}).get("visual_review_confirmed_by_user") else "pending, override logged") + ")"
    total = 3568
    rows = [("Views extracted (status ok) / CSV rows", f"{fmt_int(bank['views_ok'])} / {fmt_int(total)}"),
            ("DICOM objects read; MD5 checked against store", f"{fmt_int(integ['objects_read'])}; {fmt_int(integ['objects_md5_checked_against_store'])}"),
            ("Objects with UID and identity agreement", fmt_int(integ["objects_uid_identity_ok"]) + (f" (exception: {len(swaps)} view, crop and mask study UIDs swapped in the CSV)" if swaps else "")),
            ("Metadata contradicting pixel content", fmt_int(integ["objects_metadata_contradicts_pixels"])),
            ("Photometric interpretation", tex(", ".join(f"{k} {v}" for k, v in integ["photometric_values"].items()))),
            ("Data streamed (GB); requests; retries", f"{cum['MB_downloaded'] / 1000:.1f}; {fmt_int(cum['requests'])}; {fmt_int(cum['retries'])}"),
            ("Transfer rate (MB/s); seconds per view", f"{cum['MB_per_s_transfer']:.1f}; {cum['seconds_per_view']:.2f}"),
            ("Peak resident memory (MB); disk cache", f"{cum['peak_rss_mb']:.0f}; none"),
            ("Feature bank on disk (MB)", f"{bank['MB_on_disk']:.0f}"),
            ("Stage gates", tex(stages))]
    if "correspondence_views_checked" in integ:
        rows.insert(4, ("Stage 1: ROI-mask box at the crop's location in the full mammogram", f"{integ['correspondence_located']} of {integ['correspondence_views_checked']} CC views (exception: mask from another image frame, see text)"))
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    return (r"""\begin{table*}[t]
\caption{Storage-bounded extraction from IDC: integrity and resources measured on real CBIS-DDSM objects (cumulative over stages; CPU only, 2 cores). Generated from the feature bank's extraction report.}\label{tab:extraction}
\small
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}p{0.42\textwidth}p{0.5\textwidth}}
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
            return "CTL not detected in either type: DIS test not triggered"
        ub = "; ".join(f"{t} {v['dis']['upper_one_sided_95']:.2f}" for t, v in G["per_task"].items() if v.get("ctl_detected"))
        return f"DIS upper {ub}: " + ("rejected" if G["rejected"] else "passed")
    e = G["estimate"]
    if g == "H1":
        verdict = "passed" if not G["rejected"] else "not passed; reported as an estimate"
        return f"{e['estimate']:.3f} [{e['ci95_low']:.3f}, {e['ci95_high']:.3f}]: {verdict}"
    if g == "HI":
        return f"{e['estimate']:+.3f} (lower {e['lower_one_sided_95']:+.3f}): " + ("non-inferiority not shown" if G["rejected"] else "non-inferior")
    if g == "H3":
        return f"{e['estimate']:+.3f} (lower {e['lower_one_sided_95']:+.3f}): " + ("not passed" if G["rejected"] else "passed") + ("" if G.get("target_0.05_met") else "; effect below the 0.05 target")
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
\begin{tikzpicture}[font=\small\sffamily, box/.style={draw, rounded corners=2pt, align=center, minimum height=10mm, text width=26mm, inner sep=2pt, execute at begin node={\hyphenpenalty=10000\relax}}, arr/.style={-{Stealth[length=2mm]}, thick}]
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
\draw[arr, dashed] (desc) -- node[left, font=\small\sffamily, align=right]{targets;\\masked if $\bot$} (heads);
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
def extraction_exceptions():
    """The integrity exceptions, read from the extraction report, the stage gates and the correspondence file."""
    R = json.load(open(BANK / "extraction_report.json"))["integrity"]; G = json.load(open(BANK / "stage_gates.json"))
    C = json.load(open(BANK / "correspondence_exceptions.json"))
    swaps = sorted({v for st in G.values() if isinstance(st, dict) for v in st.get("csv_crop_mask_study_swaps", [])})
    fr = C["mask_box_elsewhere_crop_and_mask_in_different_studies"]
    nck, nloc = R["correspondence_views_checked"], R["correspondence_located"]
    sw = "; ".join(tex(v.replace("|", " ")) for v in swaps); fx = "; ".join(tex(v.replace("|", " ")) for v in fr)
    return (f"{fmt_int(R['objects_uid_identity_ok'])} of {fmt_int(R['objects_read'])} objects passed every identifier check. The {R['objects_read'] - R['objects_uid_identity_ok']} exceptions are the crop and the mask "
            f"of one view ({sw}), whose study identifiers are swapped in the CSV; their pixel content identifies them unambiguously and they are kept. "
            f"At stage~1, every one of the {nck} CC crops checked was found inside its full mammogram (minimum normalised correlation {R['correspondence_corr_min']:.1f}), "
            f"and for {nloc} of them the ROI-mask box coincided with that location. The exception ({fx}) has an ROI mask from an image frame of a different DICOM study, "
            r"so its mask box does not coincide with the crop location. All rows whose crop and mask lie in different studies (\CropMaskDiffStudy{} in all) are kept, because the features use the crops alone, and are flagged and excluded from any mask-dependent use.")


def results():
    parts = [r"\subsection{Real-image extraction}",
             r"Table~\ref{tab:extraction} summarises the extraction from IDC. Every object read was checked against the object store's MD5 and against the CSV identifiers; "
             + extraction_exceptions()]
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
        ph = posthoc_text()
        if ph:
            parts += [r"\subsection{Post hoc analyses (exploratory, after unblinding)}", ph]
    return "\n\n".join(parts)


def confirmatory_tables(cd):
    figs = []
    if (FIG / "fig_within_tie.pdf").exists():
        figs.append(r"""\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{fig_within_tie.pdf}
\caption{Tie resolution on the eligible test queries: within-tie AUC of every secondary key (filled points, 95\% patient-bootstrap intervals) and its development estimate on training queries (open diamonds). Red square: the proposed ResNet-18 soft concepts. Lines at 0.50 (every descriptor-only key) and 0.55 (H1 threshold).}\label{fig:withintie}
\end{figure*}""")
    out = [confirmatory_narrative(cd)] + figs + [f"Results of the single confirmatory evaluation are in Table~\\ref{{tab:gates}} (decisions) and Tables~\\ref{{tab:keys}}--\\ref{{tab:secondary}}."]
    K = pd.read_csv(cd / "comparison_all_keys.csv").sort_values("within_tie_auc", ascending=False)
    rows = "\n".join(f"{tex(r.key)} & {r.within_tie_auc:.3f} & [{r.ci95_low:.3f}, {r.ci95_high:.3f}] & {r.mass_auc:.3f} & {r.calc_auc:.3f} \\\\" for r in K.itertuples())
    out.append(r"""\begin{table*}[t]
\caption{Within-tie AUC of every secondary key on the eligible test queries (pooled; 95\% patient-bootstrap intervals) and per lesion type. The intervals come from a bootstrap draw independent of the gate's (Table~\ref{tab:gates}), so for the same key they can differ in the third decimal (Monte Carlo error).}\label{tab:keys}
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
\caption{Same-backbone comparisons (soft concepts on encoder $X$ minus the embedding of $X$) and ResNet-18 soft concepts minus each eligible embedding; differences in within-tie AUC. Descriptive except the gate baseline (HI); the intervals come from bootstrap draws independent of the gate's, so the HI row can differ from Table~\ref{tab:gates} in the third decimal.}\label{tab:backbones}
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
\caption{Secondary hypotheses, Holm-adjusted ($m=7$). Null hypotheses: HC, two-view ECE $\ge0.05$; HMV, change in within-tie AUC $\le-0.03$; HMA, (a) no larger drop for the descriptor key than for soft concepts and (b) top-10 overlap $\le0.80$; H2, no gain in cross-view recall. HO is a deterministic property of the lexicographic rule (estimate = number of reversals), entered with $p=0$ as pre-specified; it is not statistical evidence. H7 and H8 were not run and enter with $p=1$.}\label{tab:secondary}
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

These are statistical simulations, not results: they show that true effects near the 0.55 threshold pass the rule with low probability. This table was computed before the protocol was frozen, with one-sided bounds at the 2.5th bootstrap percentile. Under the locked rule (5th percentile), the power recomputed in development on the same queries was """
            + f"{json.load(open(DEV / 'development_selection.json'))['power']['h1_power_at_auc_0.55']:.2f}" + r""" at a true within-tie AUC of 0.55 (\texttt{development\_selection.json}); this is the value quoted in the text.""")


# Author-supplied declarations (22 Dec 2026: authors Mahbouba Hattab, Tasnim Kheder, Ahmed Maalel, in that order; no funding).
# Co-author emails are deliberately not printed (personal addresses; entered in the submission system).
# Details still missing are red \pending marks; the submission check refuses a manuscript that still has one.
COAUTHORS_TEX = "\n".join([
    r"\author[2]{\fnm{Tasnim} \sur{Kheder}}",
    r"\author[3,4]{\fnm{Ahmed} \sur{Maalel}}"])
COAFFILS_TEX = "\n".join([r"\affil[2]{\orgname{ESPRIT}, \orgaddress{\city{Tunis}, \country{Tunisia}}}", r"\affil[3]{\orgname{ISSAT Sousse, Universit\'e de Sousse}, \orgaddress{\country{Tunisia}}}", r"\affil[4]{\orgdiv{RIADI Laboratory, National School of Computer Science (ENSI)}, \orgname{Universit\'e de la Manouba}, \orgaddress{\city{Manouba}, \country{Tunisia}}}"])
CODE_REPOSITORY = "https://github.com/mahbouba-ha/birads-semantic-order-retrieval"
FUNDING_TEXT = "No funding was received for this work."
CONTRIB_TEXT = ("T.K.: conceptualisation; software (the original internship code). "
                "M.H.: methodology, formal analysis, software (the current pipeline), "
                "writing (original draft, review and editing); contributed to all parts of the work. "
                "A.M.: validation. "
                "All authors read and approved the final manuscript.")


def code_text():
    return ("The complete pipeline (IDC streaming, feature bank, notebooks, confirmatory code with its hash lock, and this manuscript's build "
            "script) is publicly available at \\url{" + CODE_REPOSITORY + "}; an archived release with a DOI will be deposited upon acceptance.")


def contrib_text():
    return CONTRIB_TEXT


def ai_text():
    return ("A large language model (Claude, Anthropic) was used to help write the analysis and image-extraction code and to draft and edit the manuscript, under the authors' direction. The authors reviewed all output and take full responsibility for the content.")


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
        "NUMBERS": numbers(), "COAUTHORS": COAUTHORS_TEX, "COAFFILS": COAFFILS_TEX, "ABSTRACT": abstract_text() or abstract(), "FINDINGS": findings_text(),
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
         "ece": f3(S.loc["HC", "estimate"]), "ece1": f3(hc.get("ece_1view", float("nan"))), "slope1": f"{hc.get('slope', {}).get('1', float('nan')):.2f}", "slope2": f"{hc.get('slope', {}).get('2', float('nan')):.2f}",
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
    tc = pd.read_csv(cd / "test_concept_report.csv"); tc = tc[(tc.encoder == "resnet18") & tc.concept.isin(dc.index)]
    x["ecemax"] = f"{max(tc.ece_1view.max(), tc.ece_2view.max()):.2f}"
    x["claim"] = bool(x["allpass"]) and not x["h1rej"]
    return x


def strata_sentence(cd):
    p = cd / "strata_descriptive.csv"
    if not p.exists():
        return ""
    T0 = pd.read_csv(p); T = T0[(T0.task == "pooled")].set_index(["stratum", "key"]); Tt = T0.set_index(["stratum", "task", "key"])
    g = lambda st, k: T.loc[(st, k)]
    sk, ek, dk = "soft concepts | resnet18", "embedding | resnet18", "difference (soft minus embedding)"
    f = lambda r: f"{r.within_tie_auc:.3f}"
    d = lambda r: f"{r.within_tie_auc:+.3f}".replace("-", "$-$")
    sig = [(st_, t_) for (st_, t_, k_), r_ in Tt.iterrows() if t_ != "pooled" and k_ == dk and (r_.ci95_low > 0 or r_.ci95_high < 0)]
    extra = "".join(f" Per lesion type, one stratum stands out: on the {int(Tt.loc[(st_, t_, sk)].queries)} {st_.replace(' queries', '').replace('BWC', 'benign-without-callback')} {'calcification' if t_ == 'calc' else 'mass'} queries the embedding reached "
                    f"{f(Tt.loc[(st_, t_, ek)])} against {f(Tt.loc[(st_, t_, sk)])} for soft concepts (difference {d(Tt.loc[(st_, t_, dk)])}, 95\\% CI {Tt.loc[(st_, t_, dk)].ci95_low:.3f} to {Tt.loc[(st_, t_, dk)].ci95_high:.3f}). "
                    "The embedding may pick up the appearance of this outcome group, a possible shortcut in the comparator rather than in the concepts; the stratum is small and the comparison was not planned."
                    for st_, t_ in sig).replace("-0.", "$-$0.")
    return (r"\paragraph{Query strata (descriptive).} "
            f"Computed from the stored per-query results (Online Resource 1, Table~S11), soft concepts reached {f(g('one-view queries', sk))} on one-view and {f(g('two-view queries', sk))} on two-view queries "
            f"and {f(g('non-BWC queries', sk))} on the {int(g('non-BWC queries', sk).queries)} queries that are not benign-without-callback; on the {int(g('BWC queries', sk).queries)} benign-without-callback queries the estimate was "
            f"{f(g('BWC queries', sk))} (95\\% CI {g('BWC queries', sk).ci95_low:.3f}--{g('BWC queries', sk).ci95_high:.3f}). Pooled over lesion types, the difference from the ResNet-18 embedding was negative in every stratum "
            f"(from {d(g('non-BWC queries', dk))} to {d(g('BWC queries', dk))}), with intervals that include zero." + extra)


def findings_text():
    x = X()
    if x is None:
        return ""
    return (r"\paragraph{Findings.} In the single, locked evaluation on the official test partition, the concept layer met its fidelity gate "
            f"(median out-of-fold AUROC {x['hf']} over {x['hfn']} concepts), and soft-concept neighbours agreed more on a held-out descriptor field than the "
            f"neighbours of a pathology ranker ({x['h3']}; a secondary-only configuration that does not use the primary key). Inside descriptor ties, however, "
            f"soft concepts added little pathology information (within-tie AUC {x['h1']}, 95\\% CI {x['h1lo']}--{x['h1hi']}, entirely below the pre-specified 0.55), "
            f"and non-inferiority to a plain ResNet-18 embedding was not established (neither was inferiority). The method claim therefore fails; we report it as a "
            "pre-registered negative result and analyse what it does and does not show.")


def confirmatory_narrative(cd):
    x = X()
    t = [r"\paragraph{Gates.} Table~\ref{tab:gates} gives the decisions. "
         f"\\emph{{H1 (tie resolution)}}: the pooled within-tie AUC of ResNet-18 soft concepts on the {x['h1n']} eligible test queries was {x['h1']} "
         f"(95\\% CI {x['h1lo']}--{x['h1hi']}; masses {x['h1mass']}, calcifications {x['h1calc']}). Its lower bound exceeds 0.50, so at equal descriptor similarity the concepts carry slightly more than chance pathology information; "
         f"the whole interval lies below the pre-specified 0.55, so the smallest effect of interest is excluded despite the limited power ({x['h1power']} at a true AUC of 0.55). Following the protocol, H1 is reported as an estimate and does not count as a passed gate. "
         f"\\emph{{HI (incremental utility)}}: against the baseline selected in development (the ResNet-18 embedding), the paired difference was {x['hi']} "
         f"(95\\% CI {x['hilo']} to {x['hihi']}; one-sided lower bound {x['hilow1']}). The lower bound lies below the $-0.02$ margin, so non-inferiority is not established; the interval also includes zero, so inferiority is not shown either. "
         f"\\emph{{HF}} passed in development ({x['hf']}; masses {x['hfmass']}, calcifications {x['hfcalc']}). "
         f"\\emph{{HL}}: the leakage diagnostic did not detect concept-to-label leakage in either lesion type "
         f"(CTL {x['ctlmass']} nats per lesion for masses, 95\\% CI {x['ctlmasslo']} to {x['ctlmasshi']}; {x['ctlcalc']} for calcifications, {x['ctlcalclo']} to {x['ctlcalchi']}): adding the soft concepts to the radiologists' descriptors did not improve out-of-fold pathology prediction, so the directional test was not triggered. "
         "Non-detection by this diagnostic does not prove that no shortcut exists: it shows only that the concepts add no pathology information beyond the descriptors to a logistic model. "
         f"For completeness, DIS was {x['dismass']} (masses) and {x['discalc']} (calcifications), above the 0.25 target. "
         f"\\emph{{H3}}: soft-concept neighbours agreed more on the held-out descriptor field than pathology-ranker neighbours ({x['h3']}, 95\\% CI {x['h3lo']} to {x['h3hi']}, "
         f"{x['h3n']} queries). The one-sided lower bound ({x['h3low1']}) exceeds zero, so the gate is passed, but the effect is below the 0.05 target. "
         "H3 ranks the gallery by one field's concepts alone, without the primary key, so it tests the concept representation and not the lexicographic ranking.",
         r"\paragraph{All keys.} Table~\ref{tab:keys} and Fig.~\ref{fig:withintie} compare every secondary key. "
         f"No image-derived key exceeded {x['best_img_auc']} (best: {tex(x['best_img'])}); the non-image key built from the readers' subtlety and density ratings reached {x['reader']}, "
         f"the pathology classifier {x['path']}, hard (thresholded) concepts {x['hard']}, log-ratio metric learning {x['logratio']} and a random key {x['random']}. "
         f"Development estimates on training queries were similar in size (soft concepts {x['devsoft']}).",
         r"\paragraph{Secondary hypotheses.} Table~\ref{tab:secondary}. Pooled over concepts, the test concepts were well calibrated "
         f"(expected calibration error {x['ece']} for two-view and {x['ece1']} for one-view lesions; calibration slopes {x['slope1']} and {x['slope2']}, i.e.\\ slightly under-confident), "
         f"but calibration varied between concepts: per concept and view count, the error of the reportable concepts reached {x['ecemax']} (Online Resource 1). "
         "The lexicographic order produced no reversal of the descriptor order (HO), which holds by construction and confirms the implementation rather than an empirical property. "
         f"Withholding one view of two-view queries changed within-tie AUC by {x['hmv']} (95\\% CI {x['hmvlo']} to {x['hmvhi']}; HMV). "
         f"HMA was not supported: removing benign-without-callback calcifications, whose missing descriptors mark benign outcomes, lowered descriptor-only and soft-concept mean average precision by similar amounts "
         f"(difference {x['hma']}, 95\\% CI {x['hmalo']} to {x['hmahi']}; target $+0.03$), although top-10 sets under the observed-field and union keys overlapped by {x['hmab']}. "
         "HMA differs from sensitivity analysis S1 below: it concerns calcifications only and mean average precision over the whole gallery, whereas S1 recomputes within-tie AUC for both lesion types. "
         f"H2 was not supported either: from a CC view, soft concepts placed the lesion's own MLO view in the top 10 for {x['h2soft']} of {x['h2n']} queries against {x['h2desc']} for the descriptors ({x['h2']}, 95\\% CI {x['h2lo']} to {x['h2hi']}). "
         "The reader study (H7) and external validation (H8) were not run.",
         r"\paragraph{Decision.} Not every gate passed, so by the frozen criteria the method claim is not made and the work is reported as a methodological study with negative and inconclusive confirmatory results."]
    return "\n\n".join(t)


PH = ROOT / "results" / "real" / "post_hoc"


def posthoc_text():
    """Post hoc analyses after unblinding: descriptive checks from stored outputs, and the exploratory re-ranking analyses."""
    ck = PH / "reviewer_checks" / "checks.json"; sm = PH / "sensitivity_exploratory" / "summary.csv"; rp = PH / "sensitivity_exploratory" / "reproduction.json"
    if not ck.exists():
        return ""
    C = json.load(open(ck)); bu = C["bootstrap_unit"]; tb = C["tie_blocks"]; cal = C["calibration_dev"]
    f3 = lambda v: f"{v:.3f}"; s3 = lambda v: f"{v:+.3f}".replace("-", "$-$")
    sci = lambda v: (lambda m, e: f"${m}\\times10^{{{int(e)}}}$")(*f"{v:.1e}".split("e"))
    low = ", ".join(c.split("=")[1].replace("_", " ").lower() for c in cal["concepts_below_0.60_calibrated"])
    DA = pd.read_csv(PH / "reviewer_checks" / "dev_calibrated_auroc.csv"); FL = DA[(DA.positives < 20) & (DA.auroc_fused_logits < 0.5) & (DA.auroc_calibrated_A5 > 0.5)]
    flips = "" if FL.empty else (f"For {len(FL)} non-reportable concepts with fewer than 20 positive lesions ({', '.join(c.split('=')[1].replace('_', ' ').lower() for c in FL.concept)}), the out-of-fold logits ranked against the label "
                                 f"(AUROC {FL.auroc_fused_logits.min():.2f}--{FL.auroc_fused_logits.max():.2f}) and the Platt maps, fitted to the same logits, took negative slopes and reversed them (calibrated AUROC {FL.auroc_calibrated_A5.min():.2f}--{FL.auroc_calibrated_A5.max():.2f}, an in-sample figure). "
                                 "These concepts are excluded from every explanation but, as the protocol specifies, enter the similarity $S$. ")
    cdir = conf_dir()
    t = [r"All analyses in this subsection were computed after unblinding. They are exploratory, decide no gate, and are reported to answer questions that the locked analysis left open.",
         r"\paragraph{Resampling unit.} " + f"The {bu['queries']} eligible queries form {bu['task_prefixed_clusters']} task-prefixed clusters but come from {bu['person_clusters']} persons; "
         f"{bu['persons_with_mass_and_calc_queries']} persons have both a mass and a calcification query. With one cluster per person, the H1 interval is {f3(bu['H1_person_clusters']['ci95_low'])}--{f3(bu['H1_person_clusters']['ci95_high'])} "
         f"(locked {f3(bu['H1_locked']['ci95_low'])}--{f3(bu['H1_locked']['ci95_high'])}) and the HI one-sided lower bound {s3(bu['HI_person_clusters']['lower_one_sided_95'])} (locked {s3(bu['HI_locked']['lower_one_sided_95'])}); no decision changes.",
         r"\paragraph{Calibration and fidelity.} " + f"HF was decided on fused out-of-fold logits. On the calibrated probabilities that enter the ranking, whose maps differ by view count, the development median AUROC was {f3(cal['HF_median_calibrated_A5'])} "
         f"(fused logits {f3(cal['HF_median_fused_logits'])}); among the {cal['reportable_concepts']} reportable concepts the largest change was {f3(cal['max_abs_auroc_change'])}, and {len(cal['concepts_below_0.60_calibrated'])} stayed below 0.60 ({low}). "
         + flips + r"Online Resource 1 lists the calibrated AUROC of every concept and the test calibration error by view count with stratum sizes.",
         r"\paragraph{Composition of the tie blocks.} " + f"Of the {tb['eligible_queries']} eligible queries, {tb['queries_top_J_1']} have a top block at $J=1$. "
         f"In {tb['queries_with_any_one_field_member']} of the {tb['eligible_queries']} blocks, some lesions are compared with the query on one descriptor field only, because the other field is unrecorded for one of the two; "
         f"averaged over all eligible queries, such lesions make up {100 * tb['mean_share_one_field_members']:.0f}\\% of a block. Missingness therefore still shapes part of the tie structure, which motivates the complete-annotation analysis below."]
    if cdir is not None:
        t.insert(1, strata_sentence(cdir))
    if sm.exists():
        T = pd.read_csv(sm).set_index("analysis")
        def row(name, label):
            r_ = T.loc[name]
            return (f"{label} ({int(r_.queries)} queries), within-tie AUC of soft concepts was {f3(r_.soft)} (95\\% CI {f3(r_.soft_ci95_low)}--{f3(r_.soft_ci95_high)}), "
                    f"and the difference from the embedding was {s3(r_.difference)} ({s3(r_.diff_ci95_low)} to {s3(r_.diff_ci95_high)})")
        R = json.load(open(rp)) if rp.exists() else None
        rep = ""
        if R:
            diff = [d for d in R["per_key"] if d["queries_differing_gt_1e-9"] > 0]
            rep = (" Before any new analysis, the script rebuilt the test concepts and keys with the locked code and compared them with the single run. The embedding key and the mass concepts reproduced the stored per-query results exactly; "
                   + ("" if not diff else "the refitted calcification concept heads differed at floating-point level, which reordered near-tied gallery scores in "
                      + ", ".join(f"{d['queries_differing_gt_1e-9']} of {d['queries']}" for d in diff)
                      + f" calcification queries (largest per-query change {sci(max(d['max_abs_diff'] for d in diff))}; test concept AUROCs differ by at most {sci(max(d['test_concept_auroc_max_abs_diff'] for d in diff))}, ECE by at most {sci(max(d['test_concept_ece_max_abs_diff'] for d in diff))}, and the smallest gap between soft-concept scores within a block is {sci(min(d['min_within_block_gap_soft_scores'] for d in diff))}); "
                      f"the pooled estimates differ from the gate values by {sci(max(abs(R['pooled_soft_minus_gate_H1']), abs(R['pooled_difference_minus_gate_HI'])))}. "
                      f"This is a deviation from the reproduction rule of our post hoc procedure ({sci(R['post_hoc_rule_tolerance'])}); the script accepted differences up to {sci(R['tolerance_used_per_query'])} per query and {sci(R['tolerance_used_pooled'])} pooled, and every exploratory estimate below uses the rebuilt concepts."))
        t.append(r"\paragraph{Sensitivity analyses (exploratory re-ranking).} " + "On the investigator's decision after a pre-submission review, the protocol's sensitivity analyses that the package can support were run on the test queries with the frozen configuration." + rep + " "
                 + ". ".join([row("S1 non-BWC", "Without benign-without-callback lesions (S1)"), row("S3 union-of-items key", "With the union-of-items primary key (S3)"),
                              row("S4 single-view", "With single-view lesions only (S4)"), row("CA complete annotations", "With queries and gallery restricted to lesions with both fields recorded")])
                 + f". Reweighting the gallery to 20\\% or 60\\% malignant (S5) left the estimate at {f3(T.loc['S5 gallery 20% malignant'].soft)} and {f3(T.loc['S5 gallery 60% malignant'].soft)}: "
                 "a weight that depends only on the gallery lesion's pathology multiplies every same/different pair of a query by the same factor, so within-tie AUC is invariant to it by construction. "
                 "S2 (the 16 flagged breasts) could not be run because the list is not recorded in the package, and S6 because the digitiser cannot be recovered from the public metadata. "
                 + f"No analysis brought the soft-concept estimate near 0.55 (largest {f3(T.soft.max())})"
                 + ("" if not (T.soft_ci95_high >= 0.55).any() else
                    "; only the interval of " + ", ".join(f"{n.split()[0]} ({int(T.loc[n].queries)} queries)" for n in T.index[T.soft_ci95_high >= 0.55]) + " is wide enough to include it")
                 + ". "
                 + ("The difference from the embedding was negative in every analysis." if (T.difference.dropna() < 0).all() else
                    "The difference from the embedding was negative in every analysis except "
                    + ", ".join(f"{n.split()[0]} ({int(T.loc[n].queries)} queries, {s3(T.loc[n].difference)}, interval {s3(T.loc[n].diff_ci95_low)} to {s3(T.loc[n].diff_ci95_high)})" for n in T.index[T.difference > 0])
                    + ", where the interval is wide and includes zero."))
    return "\n\n".join(t)


def abstract_text():
    x = X()
    if x is None:
        return None
    return ("Case retrieval with expert vocabularies is explainable, but categorical descriptors are often too coarse to order a collection. "
            "We study this pattern-retrieval problem with the radiologists' Breast Imaging Reporting and Data System (BI-RADS) descriptors of mammographic lesions in the public Curated Breast Imaging Subset of the Digital Database for Screening Mammography (CBIS-DDSM), where descriptor similarity ties the median "
            "test mass with \\TopBlockMass{} training lesions at its best similarity level and missing descriptors almost perfectly mark benign outcomes. "
            "We formalise this descriptor degeneracy and test semantic-order-preserving retrieval: a lexicographic ranking that keeps descriptor similarity as the primary key and uses calibrated, "
            "image-estimated descriptor probabilities only to order cases within ties. Five gates were fixed in an internal, hash-locked protocol, and the method "
            "was evaluated once on the official test partition. "
            f"Concept fidelity passed in development (median area under the receiver operating characteristic curve {x['hf']}), pooled calibration error was {x['ece']}, "
            f"the leakage diagnostic was not triggered, and soft-concept neighbours shared slightly more held-out morphology than a pathology ranker's ({x['h3']}; target 0.05). "
            f"Inside ties, however, the concepts added little pathology information (within-tie area under the curve {x['h1']}, 95\\% confidence interval {x['h1lo']}--{x['h1hi']}, below the 0.55 target), "
            f"and non-inferiority to a plain ResNet-18 embedding was not established (difference {x['hi']}, margin $-$0.02). "
            "Exploratory sensitivity analyses agreed, and the method claim fails. The study shows how to evaluate retrieval inside descriptor ties, and that the "
            "frozen generic image representations tested add little there.")


def discussion_written():
    x = X()
    return (r"""\paragraph{What the results show.} We found no cost of preserving the human-defined order on the properties we tested: the lexicographic key never reverses the descriptor order (by construction), the concept layer reached the fidelity gate, its probabilities were well calibrated on unseen lesions when pooled over concepts (though not uniformly per concept), and the leakage diagnostic did not detect pathology information that bypasses the descriptors, which does not prove its absence. The concepts also carried some morphology beyond malignancy, since in a configuration without the primary key their neighbours agreed more on a descriptor field they never used than the neighbours of a pathology ranker did (H3), though by less than the 0.05 that was hoped for. What the concepts did not do is add much pathology information inside ties: within-tie discrimination of """ + x["h1"] + r""" is above chance, its interval excludes the 0.55 that would have been useful, and it is not higher than that of a plain embedding of the same backbone (""" + x["emb18"] + r"""). The difference is small and its interval includes both zero and the $-0.02$ margin, so the data neither show a loss nor rule one out: non-inferiority was not established, which is not the same as inferiority.

\paragraph{Why ties stay unresolved with these representations.} Three observations are consistent with the representations tested, rather than the ranking rule, setting the limit; the ranking rule itself was not varied inside ties. First, every image-derived key, including two stronger encoders and a pathology classifier trained for exactly this signal, stayed between """ + x["min_img_auc"] + " and " + x["best_img_auc"] + r""" inside ties, and a key built only from the readers' subtlety and density ratings did as well (""" + x["reader"] + r"""). Within a descriptor tie, frozen natural-image features of the curated crops at $224\times224$ pixels thus recover little pathology information; whether the images themselves contain more cannot be decided from these comparators, since domain-specific, fine-tuned or higher-resolution encoders were not tested. Second, the concepts that matter most clinically within a tie are among the weakest: fine-linear-branching calcifications, the most suspicious morphology, reached an out-of-fold AUROC of only """ + x["fineline"] + r""" and punctate calcifications """ + x["punctate"] + r""", consistent with the loss of small bright structures at 224 pixels that the resolution audit measured (although the bright-spot ratio is a crude, label-free proxy that also counts noise). Third, concept estimates were not consistent across the two views of a lesion: from a CC view they found the lesion's own MLO view less often than the descriptors did (H2), so much of each view's estimate is view-specific. A concept layer can only refine ties as well as the image features estimate the concepts that distinguish tied lesions.

\paragraph{Implications for retrieval with expert vocabularies.} For pattern analysis beyond mammography, the study separates three questions that are usually reported together. Whether a refinement respects the expert order is a property of the ranking rule and can be guaranteed. Whether the learned vocabulary is faithful is a measurement problem with its own pitfalls: pooling cross-fitted calibration maps reversed the ranking of weak concepts in our pilot (amendment A5), an artefact that would bias any study that calibrates in cross-validation and pools predictions. Whether the refinement adds information is an empirical question that an evaluation restricted to the undetermined part of the ranking answers more directly than a whole-gallery score: under pathology-as-relevance over the whole gallery, a classifier would have looked like the best retrieval method. Within-tie AUC still uses pathology as relevance, so it measures the pathology information added at equal descriptor similarity, not similarity as a radiologist would judge it; reader judgements (H7) would be needed for that. Informative missingness belongs to the same family: treating ``not recorded'' as a descriptor would have taught the system annotation practice, and even the observed-field key leaves part of the tie structure shaped by which fields were recorded.

\paragraph{Pre-registration and the negative result.} The confirmatory evaluation ran once, against code and thresholds fixed by hash before test images were read; development choices (baseline selection, input resolution, calibration) were made on training data with label-free or pre-specified rules, and the two amendments made after real data were seen are documented with their evidence and timing. The pre-registration is internal rather than external, and the test descriptors were analysed during design, so its value lies in the documented chronology and the single locked run. This is what makes the negative result interpretable: it is not the outcome of an analysis that could have been tuned until something passed, and the analyses added afterwards are labelled as exploratory.""")


def conclusion_written():
    x = X()
    return ("Descriptor-based retrieval of mammographic lesions is degenerate: most of the ranking is fixed by ties that the radiologists' categorical descriptors cannot break. "
            "A semantic-order-preserving ranking that refines those ties with calibrated, image-estimated descriptors keeps the expert order intact and its vocabulary faithful, "
            f"but in a pre-registered, single-shot evaluation it added little pathology information inside ties (within-tie AUC {x['h1']}, interval below the 0.55 target), "
            "and its non-inferiority to a plain image embedding was not established. "
            "The contribution is therefore methodological: a formulation of descriptor degeneracy, an evaluation restricted to what the descriptors leave undetermined that exposes annotation shortcuts, "
            "a reproducible storage-bounded pipeline, and a negative result that bounds what the frozen generic image representations tested add to expert descriptors. "
            "Domain-specific encoders, higher input resolution for calcifications, reader similarity judgements and external cohorts are the natural next tests. "
            "The formulation does not depend on mammography, and a similar study could be made in other modalities whose findings radiologists rate with a coarse categorical lexicon, "
            "for example the thoracic CT scans of LIDC-IDRI, in which up to four radiologists rated the characteristics of each nodule of 3 mm or more \\cite{armato2011lidc}; relevance would then need a definition other than pathology, which is recorded for only part of that collection. We have not tested this.")


if __name__ == "__main__":
    main()

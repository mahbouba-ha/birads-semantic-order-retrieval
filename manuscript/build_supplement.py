"""Build the supplementary material (one PDF) from the result files; no number is typed by hand.

Reads the protocol, lock, unblinding record, pre-unblinding checks, feature-bank manifest and gates, mask-frame flags,
development outputs and the single confirmatory attempt, and writes manuscript/submission/supplementary.tex and .pdf.
Usage: python manuscript/build_supplement.py
"""
import json, re, subprocess, sys
from pathlib import Path

import pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"; BANK = RES / "real_idc" / "bank"; DEV = RES / "real" / "development"
CONFD = RES / "real" / "confirmatory"; OUT = ROOT / "manuscript" / "submission"


def tex(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), (">=", r"$\geq$"), ("<=", r"$\leq$"),
                 ("<", r"$<$"), (">", r"$>$"), ("×", r"$\times$"), ("—", "---"), ("–", "--")):
        s = s.replace(a, b)
    return s


def brk(s):
    """Allow line breaks after slashes and commas in a long path (kept outside f-strings for Python < 3.12)."""
    return s.replace("/", "/\\allowbreak{}").replace(", ", ",\\allowbreak{} ")


def f3(v, sign=False):
    if v is None or (isinstance(v, float) and v != v):
        return "--"
    s = f"{v:+.3f}" if sign else f"{v:.3f}"
    return s.replace("-", "$-$")


def ci(d):
    return f"[{f3(d['ci95_low'])}, {f3(d['ci95_high'])}]"


def pretty(c):
    f, v = c.split("=", 1)
    return v.replace("_", " ").lower(), f.replace("calc_", "calcification ").replace("mass_", "mass ").replace("_", " ")


def longtable(cols, head, rows, caption, label):
    return (f"\\begin{{longtable}}{{{cols}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{head}\\\\\n\\midrule\n\\endfirsthead\n"
            f"\\toprule\n{head}\\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n" + "\n".join(r + r"\\" for r in rows) + "\n\\end{longtable}\n")


cd = sorted(CONFD.glob("attempt_*"))[-1]
CFG = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml")); LOCK = json.load(open(ROOT / "config" / "confirmatory_lock.json"))
REC = json.load(open(CONFD / "UNBLINDING_RECORD.json")); PRE = json.load(open(RES / "real" / "pre_unblinding_checks.json"))
G = json.load(open(cd / "gates.json")); SEL = json.load(open(DEV / "development_selection.json"))
MAN = json.load(open(BANK / "manifest.json")); SG = json.load(open(BANK / "stage_gates.json"))
S = []

# --------------------------------------------------------------------------------------------- S1 evidence level, route
mc = G["method_claim"]
S.append(r"\section{Evidence level and publication route}"
         f"Banner of the confirmatory run: \\emph{{{tex(G['banner'])}}}. Gates tested: {', '.join(mc['gates_tested'])}; H1 reported as "
         f"{tex(mc['h1_reported_as'])}. All tested gates pass: \\textbf{{{'yes' if mc['all_tested_gates_pass'] else 'no'}}}; H1 rule met: "
         f"\\textbf{{{'no' if G['H1']['rejected'] else 'yes'}}}. By the frozen decision criteria (Regular Paper only if every gate passes) the work is reported "
         "as a methodological study with negative and inconclusive confirmatory results (the protocol's Application Paper route).")

# --------------------------------------------------------------------------------------------- S2 lock and unblinding
fu = REC["first_unblinding"]
rows = [f"Protocol version & {tex(LOCK['protocol_version'])} (frozen {tex(CFG['frozen_on'])}, amended {tex(CFG['amended_on'])})",
        f"Code lock (SHA-256 over the locked files) & \\texttt{{{fu['code_lock_sha256']}}}",
        f"Locked on & {tex(LOCK['locked_on'])}; files: " + ", ".join(f"\\texttt{{{brk(tex(k))}}}" for k in LOCK["files"]),
        f"Development record (SHA-256) & \\texttt{{{fu['development_selection_sha256']}}}",
        f"Feature-bank manifest (SHA-256) & \\texttt{{{fu['bank_manifest_sha256']}}}",
        f"HI baseline selected in development & {tex(fu['hi_selected_baseline'])}",
        f"H1 status fixed before unblinding & {tex(fu['h1_status'])}",
        f"First unblinding (UTC) & {tex(fu['utc'])}",
        f"Attempts on the test partition & {len(REC['attempts'])}",
        f"Python & {tex(fu['python'])}"]
S.append(r"\section{Protocol lock and unblinding record}" "The confirmatory notebook refuses to run if any locked file differs from the lock, if the development record or its arrays changed, or if the feature bank changed after development; it writes the unblinding record before reading any test embedding.\n\n"
         r"\begin{table}[h]\centering\small\caption{Lock and unblinding record (\texttt{config/confirmatory\_lock.json}, \texttt{results/real/confirmatory/UNBLINDING\_RECORD.json}).}\label{tab:s-lock}"
         r"\begin{tabularx}{\textwidth}{@{}p{0.3\textwidth}X@{}}\toprule" + "\n" + "\\\\\n".join(rows) + r"\\\bottomrule\end{tabularx}\end{table}")
pr = [f"{tex(k)} & {tex(v) if not isinstance(v, bool) else ('yes' if v else 'no')}" for k, v in PRE.items() if k not in ("lock_mismatches", "code_lock_sha256")]
S.append(longtable("@{}p{0.55\\textwidth}p{0.38\\textwidth}@{}", "Check & Value", pr,
                   r"Pre-unblinding checks (\texttt{results/real/pre\_unblinding\_checks.json}), run immediately before the single evaluation.", "tab:s-pre"))

# --------------------------------------------------------------------------------------------- S3 amendments
A = []
for k in ("amendment_1_1_0", "amendment_1_1_1", "amendment_1_1_2"):
    for name, v in CFG[k].items():
        if name == "operational_definitions":
            continue
        if isinstance(v, dict):
            body = "; ".join(f"\\emph{{{tex(kk.replace('_', ' '))}}}: {tex(vv)}" for kk, vv in v.items())
        else:
            body = tex(v)
        A.append(f"\\item \\textbf{{{tex(name.split('_')[0])}}} ({tex(' '.join(name.split('_')[1:]))}). {body}")
od = CFG["amendment_1_1_0"].get("operational_definitions", {})
D = [f"\\item \\textbf{{{tex(k.split('_')[0])}}}. {tex(v)}" for k, v in od.items()]
S.append(r"\section{Protocol amendments and operational definitions}"
         "Every amendment is quoted from \\texttt{config/frozen\\_protocol.yaml}. A1--A3 were made before any real image was read; A4 and A5 after real training images were seen and before any test-partition image was read. None changed a threshold, margin, gate or key.\n"
         r"\begin{itemize}\setlength\itemsep{2pt}" + "\n".join(A) + r"\end{itemize}"
         "\nOperational definitions fixed before unblinding:\n" r"\begin{itemize}\setlength\itemsep{2pt}" + "\n".join(D) + r"\end{itemize}")

# --------------------------------------------------------------------------------------------- S4 investigator decisions
md = (ROOT / "docs" / "investigator_decisions_2026-12-15.md").read_text()
drows = []
for line in md.splitlines():
    m = re.match(r"^\| (\d+) \| (.*) \| (.*) \|$", line)
    if m:
        txt = lambda s: tex(re.sub(r"`([^`]*)`", r"\1", s))
        drows.append(f"{m.group(1)} & {txt(m.group(2))} & {txt(m.group(3))}")
S.append(r"\section{Investigator decisions before unblinding}"
         "Recorded on 15 December 2026, after the full extraction and the development analysis and before any test embedding was read (\\texttt{docs/investigator\\_decisions\\_2026-12-15.md}).\n"
         + longtable("@{}p{0.03\\textwidth}p{0.36\\textwidth}p{0.55\\textwidth}@{}", "\\# & Decision & Implementation", drows, "Investigator decisions of 15 December 2026.", "tab:s-decisions"))

# --------------------------------------------------------------------------------------------- S5 extraction integrity
gr = [f"{k} & {tex(SG[k]['name'])} & {SG[k]['views']:,} & {SG[k]['views_ok']:,} & {SG[k].get('md5_coverage', float('nan')):.2f} & {'passed' if SG[k]['passed'] else 'failed'} & {tex(SG[k].get('utc', ''))}".replace(",", "{,}")
      for k in ("0", "1", "2", "3", "4")]
enc = MAN["added_encoders"]; ov = SG.get("overrides", [])
er = []
for name in ("resnet50", "dinov2_vits14"):
    e = enc[name]; er.append(f"{tex(name)} & {tex(e['source'])} & {e['dim']} & \\texttt{{{e['checkpoint_sha256'][:16]}\\ldots}}")
S.append(r"\section{Extraction integrity}"
         f"All {MAN['views_total']:,} CSV views were streamed from the NCI Imaging Data Commons and {MAN['status_counts'].get('ok', 0):,} have status ok. ".replace(",", "{,}")
         + (f"Logged override: stage {ov[0]['stage']} ({tex(ov[0]['utc'])}): {tex(ov[0]['reason'])} The investigator's conditional approval of the stage-1 gallery was given on 15 December 2026 and the stage-1 gate re-run with that confirmation before unblinding.\n\n" if ov else "") +
         r"\begin{table}[h]\centering\small\caption{Extraction stage gates (\texttt{results/real\_idc/bank/stage\_gates.json}); MD5 coverage is the share of objects checked against the object store.}\label{tab:s-gates}"
         r"\begin{tabular}{@{}rlrrrll@{}}\toprule Stage & Name & Views & OK & MD5 & Gate & UTC\\\midrule" + "\\\\\n".join(gr) + r"\\\bottomrule\end{tabular}\end{table}"
         + "\n"
         + r"\begin{table}[h]\centering\small\caption{Added encoders, applied to the stored $224\times224$ crops of the verified manifest (\texttt{results/real\_idc/bank/manifest.json}); every tensor loaded strictly.}\label{tab:s-enc}"
         r"\begin{tabularx}{\textwidth}{@{}lXrl@{}}\toprule Encoder & Source & Dim. & Checkpoint SHA-256\\\midrule" + "\\\\\n".join(er) + r"\\\bottomrule\end{tabularx}\end{table}")
F = pd.read_csv(RES / "real_idc" / "mask_frame_flags.csv")
cnt = F.groupby(["task", "partition"]).size()
frow = [f"{tex(r.view_id)} & {tex(r.partition)} & {'yes' if r.mismatch_confirmed_at_stage1 else 'no'}" for r in F.itertuples()]
S.append(r"\subsection*{Rows whose crop and ROI mask lie in different DICOM studies}"
         f"{len(F)} rows ({'; '.join(f'{t} {p}: {n}' for (t, p), n in cnt.items())}) are flagged in \\texttt{{results/real\\_idc/mask\\_frame\\_flags.csv}}. "
         "The image features use the crops alone; the masks entered only the stage-1 correspondence check. These rows are kept and excluded from any mask-dependent analysis unless their spatial correspondence is verified. "
         "A mismatch was confirmed by inspection at stage 1 where the last column says yes.\n"
         + longtable("@{}lll@{}", "View & Partition & Confirmed", frow, "Flagged rows (crop and ROI mask in different DICOM studies).", "tab:s-flags"))

# --------------------------------------------------------------------------------------------- S6 development concepts
dc = pd.read_csv(DEV / "dev_concept_report.csv"); dc = dc[dc.encoder == "resnet18"]
rep = dc[dc.positives >= 20].sort_values(["task", "auroc"], ascending=[False, False])
rr = []
for r in rep.itertuples():
    v, f = pretty(r.concept)
    rr.append(f"{tex(v)} & {tex(f)} & {r.positives} & {f3(r.auroc)}{'$^{*}$' if r.auroc < 0.60 else ''} & {f3(r.auroc_crossfit_q)} & {f3(r.ece_1view)} & {f3(r.ece_2view)}")
nrp = dc[dc.positives < 20].sort_values(["task", "positives"], ascending=[False, False])
S.append(r"\section{Concept fidelity in development}"
         f"ResNet-18 concept heads, patient-grouped out-of-fold on the training partition; {len(rep)} reportable concepts ($\\geq$20 positive lesions). HF median {f3(G['HF']['median_oof_auroc_pooled'])} "
         f"(masses {f3(G['HF']['per_task_median']['mass'])}, calcifications {f3(G['HF']['per_task_median']['calc'])}). Starred: AUROC below 0.60, kept in the HF median and excluded from explanations.\n"
         + longtable("@{}p{0.24\\textwidth}p{0.2\\textwidth}rrrrr@{}", "Concept & Field & Pos. & AUROC & AUROC$_{\\mathrm{cf}}$ & ECE$_1$ & ECE$_2$", rr,
                     r"Reportable concepts: out-of-fold AUROC of the fused logits (A5), AUROC$_{\mathrm{cf}}$ of the cross-fitted calibrated probabilities, and ECE of the cross-fitted probabilities for one-view (ECE$_1$) and two-view (ECE$_2$) lesions (\texttt{results/real/development/dev\_concept\_report.csv}).", "tab:s-devconcepts")
         + "Concepts with fewer than 20 positive lesions are not reportable, enter no gate and no explanation, and their AUROC is not interpreted: "
         + "; ".join(f"{tex(pretty(r.concept)[0])} ({tex(pretty(r.concept)[1])}, {r.positives})" for r in nrp.itertuples()) + ".")
K = json.load(open(DEV / "dev_leakage_diagnostic.json"))["tasks"]
lk = [f"{t} & {K[t]['ctl']['n']} & {f3(K[t]['ctl']['estimate'], True)} & {ci(K[t]['ctl'])} & {'yes' if K[t]['ctl_detected'] else 'no'} & {f3(K[t]['dis']['estimate'])} & {ci(K[t]['dis'])}" for t in ("mass", "calc") if t in K]
hl = G["HL"]["per_task"]
tl = [f"{t} & {hl[t]['ctl']['n']} & {f3(hl[t]['ctl']['estimate'], True)} & {ci(hl[t]['ctl'])} & {'yes' if hl[t]['ctl_detected'] else 'no'} & {f3(hl[t]['dis']['estimate'])} & {ci(hl[t]['dis'])}" for t in ("mass", "calc")]
S.append(r"\section{Leakage statistics}"
         "Concept-to-label leakage (CTL, nats per lesion: reduction of out-of-fold pathology log-loss when soft concepts are added to the radiologists' descriptors) and directional inconsistency (DIS). "
         "The development values (decision R2) are a diagnostic only; the HL gate was evaluated on the test partition.\n"
         r"\begin{table}[h]\centering\small\caption{CTL and DIS with 95\% patient-bootstrap intervals: development diagnostic (training, out-of-fold; \texttt{dev\_leakage\_diagnostic.json}) and test (HL; \texttt{gates.json}).}\label{tab:s-leak}"
         r"\begin{tabular}{@{}lrrlcrl@{}}\toprule Task & $n$ & CTL & 95\% CI & Detected & DIS & 95\% CI\\\midrule\multicolumn{7}{@{}l}{\emph{Development (diagnostic)}}\\" + "\\\\\n".join(lk)
         + r"\\\midrule\multicolumn{7}{@{}l}{\emph{Test partition (HL gate)}}\\" + "\\\\\n".join(tl) + r"\\\bottomrule\end{tabular}\end{table}")

# --------------------------------------------------------------------------------------------- S7 test concepts
tc = pd.read_csv(cd / "test_concept_report.csv"); tc = tc[(tc.encoder == "resnet18") & tc.concept.isin(rep.concept)]
tc = tc.set_index("concept").loc[rep.concept].reset_index()
tr = []
for r in tc.itertuples():
    v, f = pretty(r.concept); tr.append(f"{tex(v)} & {tex(f)} & {r.positives} & {f3(r.auroc)} & {f3(r.ece_1view)} & {f3(r.ece_2view)}")
S.append(r"\section{Concept heads on the test partition}"
         "Descriptive: heads refitted on all training views, applied to test lesions with the Platt maps fitted on development out-of-fold logits. No gate uses these values.\n"
         + longtable("@{}p{0.28\\textwidth}p{0.22\\textwidth}rrrr@{}", "Concept & Field & Pos. & AUROC & ECE$_1$ & ECE$_2$", tr,
                     r"Reportable concepts on the test partition (\texttt{test\_concept\_report.csv}); positives counted among test lesions. AUROCs from fewer than 20 test positives are unstable and are not interpreted.", "tab:s-testconcepts"))

# --------------------------------------------------------------------------------------------- S8 secondary hypotheses
SH = pd.read_csv(cd / "secondary_holm.csv").set_index("hypothesis")
def det(h):
    d = SH.loc[h, "detail"]
    try:
        return json.loads(d)
    except Exception:
        return d
hc, hv, ha, h2 = det("HC"), det("HMV"), det("HMA"), det("H2")
sup = lambda v: "not run" if str(v) in ("nan", "None", "") else ("yes" if str(v) == "True" else "no")
sr = [f"HC & calibration: ECE of test concept probabilities (target met if small) & {f3(SH.loc['HC', 'estimate'])}; ECE 1-view {f3(hc['ece_1view'])}; slopes {hc['slope']['1']:.2f} (1-view), {hc['slope']['2']:.2f} (2-view) & {SH.loc['HC', 'p_holm']:.3f} & {sup(SH.loc['HC', 'supported_after_holm'])}",
      f"HO & reversals of the descriptor order, all test queries & {int(SH.loc['HO', 'estimate'])} & {SH.loc['HO', 'p_holm']:.3f} & {sup(SH.loc['HO', 'supported_after_holm'])}",
      f"HMV & within-tie AUC with one view withheld minus full (margin $-$0.03) & {f3(hv['estimate'], True)} {ci(hv)}, $n={hv['n']}$ & {SH.loc['HMV', 'p_holm']:.3f} & {sup(SH.loc['HMV', 'supported_after_holm'])}",
      f"HMA & (a) drop in calcification mAP without BWC lesions, descriptor minus soft (target $+$0.03); (b) top-10 overlap, observed-field vs union key ($\\geq$0.80) & (a) {f3(ha['a_drop_difference_desc_minus_soft']['estimate'], True)} {ci(ha['a_drop_difference_desc_minus_soft'])}; (b) {f3(ha['b_top10_overlap']['estimate'])} {ci(ha['b_top10_overlap'])} & {SH.loc['HMA', 'p_holm']:.3f} & {sup(SH.loc['HMA', 'supported_after_holm'])}",
      f"H2 & cross-view Recall@10 (CC query finds own MLO view), soft minus descriptor & {f3(h2['estimate'], True)} {ci(h2)}; soft {h2['recall10_soft']:.3f}, descriptor {h2['recall10_descriptor']:.3f}, $n={h2['n']}$ & {SH.loc['H2', 'p_holm']:.3f} & {sup(SH.loc['H2', 'supported_after_holm'])}",
      f"H7 & reader agreement & not run & {SH.loc['H7', 'p_holm']:.3f} & not run",
      f"H8 & external cohort & not run & {SH.loc['H8', 'p_holm']:.3f} & not run"]
S.append(r"\section{Secondary hypotheses}"
         + longtable("@{}lp{0.33\\textwidth}p{0.36\\textwidth}rl@{}", "H & Quantity & Estimate [95\\% CI] & Holm $p$ & Supported", sr,
                     r"Secondary family, Holm-adjusted ($m=7$; \texttt{secondary\_holm.csv}). HO is a deterministic check ($p=0$ if no reversal). HMA's parts are combined by intersection--union.", "tab:s-secondary"))

# --------------------------------------------------------------------------------------------- S9 strata and sensitivity
st = pd.read_csv(cd / "strata_descriptive.csv")
srows = [f"{tex(r.stratum)} & {tex(r.task)} & {tex(r.key)} & {r.queries} & {f3(r.within_tie_auc, r.key.startswith('difference'))} & [{f3(r.ci95_low)}, {f3(r.ci95_high)}]" for r in st.itertuples()]
sens = CFG["strata"]["sensitivity"]
S.append(r"\section{Query strata and sensitivity analyses}"
         "The protocol lists query strata (benign-without-callback status, view count) and sensitivity analyses " + "; ".join(f"{k}: {tex(v)}" for k, v in sens.items()) + ". "
         "The locked confirmatory code did not implement them. Query strata are attributes of the queries, so they were computed after unblinding, descriptively, from the stored per-query within-tie AUCs of the single run "
         r"(\texttt{scripts/21\_strata\_from\_stored\_outputs.py}; the all-query mean reproduces the H1 estimate exactly). S1--S5 change the gallery or the primary key and require ranking the test queries again; they were not part of the single locked run. "
         "On 22 Dec 2026, after a pre-submission review, the investigator decided to run S1, S3, S4, S5 and a complete-annotation analysis as exploratory post hoc analyses (Section~\\ref{sec:s-posthoc}). "
         "The list of 16 flagged breasts for S2 is not materialised in the package, and digitiser strata (S6) are not recoverable from the public metadata. These are protocol deviations.\n"
         + longtable("@{}llp{0.26\\textwidth}rrl@{}", "Stratum & Task & Key & Queries & Within-tie AUC & 95\\% CI", srows,
                     r"Descriptive query strata of the single confirmatory run: ResNet-18 soft concepts, the HI baseline (ResNet-18 embedding) and their paired difference, with 95\% patient-bootstrap intervals (\texttt{strata\_descriptive.csv}). No gate.", "tab:s-strata"))

# --------------------------------------------------------------------------------------------- S10 post hoc analyses (exploratory)
PH = RES / "real" / "post_hoc"; CK = json.load(open(PH / "reviewer_checks" / "checks.json"))
SM = pd.read_csv(PH / "sensitivity_exploratory" / "summary.csv"); RP = json.load(open(PH / "sensitivity_exploratory" / "reproduction.json"))
AN = pd.read_csv(PH / "reviewer_checks" / "strata_annotation.csv"); DCA = pd.read_csv(PH / "reviewer_checks" / "dev_calibrated_auroc.csv")
TCR = pd.read_csv(cd / "test_concept_report.csv"); TCR = TCR[TCR.encoder == "resnet18"]
bu = CK["bootstrap_unit"]
def ci_(a, b, sign=False):
    return f"[{f3(a, sign)}, {f3(b, sign)}]"
srow = []
for r in SM.itertuples():
    if r.queries == 0:
        srow.append(f"{tex(r.analysis)} & -- & \\multicolumn{{3}}{{p{{0.5\\textwidth}}}}{{{tex(r.status)}}}")
    else:
        srow.append(f"{tex(r.analysis)} & {int(r.queries)} & {f3(r.soft)} {ci_(r.soft_ci95_low, r.soft_ci95_high)} & {f3(r.embedding)} & {f3(r.difference, True)} {ci_(r.diff_ci95_low, r.diff_ci95_high, True)}")
bur = [f"{k.replace('_', ' ')} & {f3(bu[k]['estimate'], k.startswith('HI'))} & {ci_(bu[k]['ci95_low'], bu[k]['ci95_high'], k.startswith('HI'))} & {f3(bu[k]['lower_one_sided_95'], k.startswith('HI'))}"
       for k in ("H1_locked", "H1_person_clusters", "HI_locked", "HI_person_clusters")]
anr = [f"{tex(r.stratum)} & {tex(r.key)} & {r.n} & {f3(r.estimate, r.key.startswith('difference'))} & {ci_(r.ci95_low, r.ci95_high, r.key.startswith('difference'))}" for r in AN.itertuples()]
dcr = [f"{tex(pretty(r.concept)[1])} & {tex(pretty(r.concept)[0])} & {r.positives} & {r.n_1view}/{r.n_2view} & {f3(r.auroc_fused_logits)} & {f3(r.auroc_calibrated_A5)}" for r in DCA.itertuples()]
tcr = [f"{tex(pretty(r.concept)[1])} & {tex(pretty(r.concept)[0])} & {r.positives} & {f3(r.auroc) if pd.notna(r.auroc) else '--'} & {f3(r.ece_1view)} ({r.n_1view}) & {f3(r.ece_2view)} ({r.n_2view})" for r in TCR.itertuples()]
diff = [d for d in RP["per_key"] if d["queries_differing_gt_1e-9"] > 0]
tb = CK["tie_blocks"]; cal = CK["calibration_dev"]
S.append(r"\section{Post hoc analyses (exploratory, after unblinding)}\label{sec:s-posthoc}"
         "Everything in this section was computed after the single confirmatory run, is exploratory and decides no gate. The investigator's decisions of 22 Dec 2026 are recorded in \\texttt{docs/investigator\\_decisions\\_2026-12-22.md}. "
         "Two scripts produced the results. \\texttt{scripts/22\\_reviewer\\_checks\\_from\\_stored\\_outputs.py} works only from stored outputs (no test query is ranked again): it reproduces H1 and HI from the stored per-query values, "
         "recomputes the intervals with one bootstrap cluster per person, describes the tie blocks, stratifies queries by annotation completeness and reports the development AUROC of the calibrated probabilities. "
         "\\texttt{scripts/23\\_sensitivity\\_exploratory.py} ranks the test queries again with the frozen configuration for S1, S3, S4, S5 and the complete-annotation analysis (queries and gallery restricted to lesions with both fields recorded). "
         "It first rebuilds the locked keys: the embedding key and the mass concepts reproduce the stored per-query values exactly"
         + ("" if not diff else f"; the refitted calcification concept heads differ at floating-point level (test concept AUROC by at most {max(d['test_concept_auroc_max_abs_diff'] for d in diff):.1e}, ECE by at most {max(d['test_concept_ece_max_abs_diff'] for d in diff):.1e}; smallest within-block score gap {min(d['min_within_block_gap_soft_scores'] for d in diff):.1e}), which reorders near-tied scores in "
            + ", ".join(f"{d['queries_differing_gt_1e-9']} of {d['queries']}" for d in diff) + f" calcification queries (largest change {max(d['max_abs_diff'] for d in diff):.1e}; pooled estimates within {max(abs(RP['pooled_soft_minus_gate_H1']), abs(RP['pooled_difference_minus_gate_HI'])):.1e} of the gates). This deviates from the {RP['post_hoc_rule_tolerance']:.0e} reproduction rule of the post hoc procedure; tolerances used: {RP['tolerance_used_per_query']:.0e} per query, {RP['tolerance_used_pooled']:.0e} pooled. Every exploratory estimate uses the rebuilt concepts")
         + ". Bootstrap seeds of the post hoc analyses differ from those of the locked run, so the locked row of Table~\\ref{tab:s-sens} has slightly different intervals from the gates table of the article.\n"
         + f"Tie blocks: of {tb['eligible_queries']} eligible queries, {tb['queries_top_J_1']} have a top block at $J=1$; {tb['queries_with_any_one_field_member']} blocks contain lesions compared with the query on one field only (mean share {tb['mean_share_one_field_members']:.3f}). "
         + f"Bootstrap unit: {bu['task_prefixed_clusters']} task-prefixed clusters, {bu['person_clusters']} persons, {bu['persons_with_mass_and_calc_queries']} persons with both lesion types.\n"
         + longtable("@{}p{0.27\\textwidth}rp{0.2\\textwidth}rp{0.22\\textwidth}@{}", "Analysis & Queries & Soft concepts [95\\% CI] & Embedding & Difference [95\\% CI]", srow,
                     r"Exploratory sensitivity analyses (\texttt{results/real/post\_hoc/sensitivity\_exploratory/summary.csv}): within-tie AUC of ResNet-18 soft concepts and of the ResNet-18 embedding, and their paired difference, with patient-bootstrap intervals. S5 is invariant by construction: a weight that depends only on the gallery lesion's pathology scales every pair of a query equally.", "tab:s-sens")
         + longtable("@{}lrrr@{}", "Estimate & Value & 95\\% CI & One-sided bound", bur,
                     r"H1 and HI with task-prefixed clusters (as locked) and with one cluster per person (\texttt{checks.json}).", "tab:s-boot")
         + longtable("@{}llrrl@{}", "Stratum (queries) & Key & Queries & Within-tie AUC & 95\\% CI", anr,
                     r"Queries stratified by annotation completeness, gallery unchanged, from the stored per-query values (\texttt{strata\_annotation.csv}).", "tab:s-annot")
         + longtable("@{}llrrrr@{}", "Field & Concept & Pos. & Views 1/2 & AUROC (logits) & AUROC (cal.)", dcr,
                     f"Development (out-of-fold) AUROC of every concept (reportable: at least 20 positive lesions) on fused logits (as HF) and on the A5-calibrated probabilities that enter the ranking; medians {cal['HF_median_fused_logits']:.3f} and {cal['HF_median_calibrated_A5']:.3f} over the {cal['reportable_concepts']} reportable concepts. For non-reportable concepts whose logits rank against the label, the Platt maps take negative slopes; the calibrated AUROC is then an in-sample figure. These concepts are not explained but enter $S$ (\\texttt{{dev\\_calibrated\\_auroc.csv}}).", "tab:s-calauroc")
         + longtable("@{}llrrrr@{}", "Field & Concept & Pos. & AUROC & ECE 1v (n) & ECE 2v (n)", tcr,
                     r"Test concepts (ResNet-18; refitted heads with the development Platt maps): AUROC and expected calibration error by view count, with the number of lesions in each stratum (\texttt{test\_concept\_report.csv}).", "tab:s-testcal"))

# --------------------------------------------------------------------------------------------- S10 other outputs
AS = pd.read_csv(cd / "arm_A_seed_variation.csv"); TM = pd.read_csv(cd / "test_missingness.csv")
S.append(r"\section{Other confirmatory outputs}"
         "Arm A (log-ratio metric learning) is the only stochastic arm; between-seed SD of its mean within-tie AUC: "
         + "; ".join(f"{tex(r.task)} {r.between_seed_sd_of_mean_auc:.3f} (seeds {tex(r.seeds)})" for r in AS.itertuples()) + ". "
         "Image availability by partition (\\texttt{test\\_missingness.csv}): "
         + "; ".join(f"{tex(r.task)} {tex(r.partition)} {r.views_used}/{r.views_in_csv} views, {r.lesions_used}/{r.lesions_in_csv} lesions" for r in TM.itertuples()) + ".")

# --------------------------------------------------------------------------------------------- S11 software validation and file map
smoke = sorted(p.name for p in RES.glob("smoke_test_*") if p.is_dir())
# The release ships only smoke_test_confirm_v132; the names of the other test folders of the build workspace are kept here
# so that a rebuild from the release lists the same folders.
SMOKE_IN_WORKSPACE = ("smoke_test_calc_train", "smoke_test_colab_staged", "smoke_test_confirm_signal", "smoke_test_confirm_v131",
                      "smoke_test_confirm_v132", "smoke_test_featurebank", "smoke_test_idc_route", "smoke_test_mass_pilot_v13",
                      "smoke_test_staged", "smoke_test_staged__dinov2_vits14", "smoke_test_staged__resnet18",
                      "smoke_test_staged__resnet50", "smoke_test_synthetic")
smoke = sorted(set(smoke) | set(SMOKE_IN_WORKSPACE))
S.append(r"\section{Software validation (synthetic data; not results)}"
         "Before any real image was used, every notebook ran end to end on synthetic fixtures, including a fixture with a planted within-tie signal to check that the confirmatory code recovers a known effect, and after each software fix. "
         "Their outputs carry the banner ``SYNTHETIC SOFTWARE VALIDATION -- NOT A RESULT''. The release includes the report of the end-to-end confirmatory software test (\\texttt{results/smoke\\_test\\_confirm\\_v132}); the other test folders (" + ", ".join(f"\\texttt{{{tex(s)}}}" for s in smoke if s != "smoke_test_confirm_v132") + ") are regenerated with \\texttt{scripts/make\\_synthetic\\_fixture.py} and the pipeline. "
         "No number from them appears in the article.")
fm = [("Table 1 (cohort)", "descriptor reanalysis: T1b_lesions.csv (scripts 01--05)"),
      ("Table 2 (ties)", "descriptor reanalysis: K1_ties.csv; results/protocol_descriptor_only/eligible_queries.csv"),
      ("Table 3 (extraction), Fig. 2", "results/real_idc/bank/{extraction_report.json, stage_gates.json}, manuscript/figures/real_examples_224_448.pdf"),
      ("Table 4 (input resolution)", "results/real_idc/bank/resolution_decision.json"),
      ("Table 6 (pilot)", "results/real_pilot_mass/ (07_pilot_stop_rule.json and the pilot within-tie table)"),
      ("Table 7, Fig. 3 (development)", "results/real/development/{dev_within_tie_pooled.csv, dev_concept_report.csv, development_selection.json}"),
      ("Table 5 (gates)", "results/real/confirmatory/attempt_0/gates.json"),
      ("Table 8, Fig. 4 (all keys)", "results/real/confirmatory/attempt_0/comparison_all_keys.csv"),
      ("Table 9 (backbones)", "results/real/confirmatory/attempt_0/comparison_backbones.csv"),
      ("Table 10 (secondary)", "results/real/confirmatory/attempt_0/secondary_holm.csv"),
      ("Post hoc analyses (article, Results; Section S11)", "results/real/post_hoc/{reviewer_checks/, sensitivity_exploratory/}")]
S.append(r"\section{Where each result comes from}" + longtable("@{}p{0.3\\textwidth}p{0.64\\textwidth}@{}", "Article item & Source file in the package", [f"{tex(a)} & \\texttt{{{brk(tex(b))}}}" for a, b in fm],
                                                               "Source files of the article's tables and figures; the build script fills every number from them.", "tab:s-files"))

doc = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=2cm]{geometry}
\usepackage{booktabs,longtable,tabularx,array,xcolor}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype}
\usepackage[font=small,labelfont=bf,justification=raggedright,singlelinecheck=false]{caption}
\usepackage{tocloft}
\setlength{\cftsecnumwidth}{2.8em}
\usepackage[hidelinks]{hyperref}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thesection}{S\arabic{section}}
\setlength{\LTcapwidth}{\textwidth}
\title{Online Resource 1\\[4pt]\large Beyond Discrete BI-RADS: Semantic-Order-Preserving Concept-Based Retrieval of Mammographic Lesions\\[4pt]\normalsize\emph{Pattern Analysis and Applications}}
\author{Mahbouba Hattab, Tasnim Kheder, Ahmed Maalel\\ \small Mahbouba Hattab: Institut Sup\'erieur d'Informatique et des Techniques de Communication (ISITCOM)\\ \small Universit\'e de Sousse, Hammam Sousse, Tunisia\\ \small and RIADI Laboratory, National School of Computer Science (ENSI), Universit\'e de la Manouba, Manouba, Tunisia\\ \small Tasnim Kheder: ESPRIT, Tunis, Tunisia\\ \small Ahmed Maalel: ISSAT Sousse, Universit\'e de Sousse, Tunisia\\ \small and RIADI Laboratory, National School of Computer Science (ENSI), Universit\'e de la Manouba, Manouba, Tunisia\\ \small Corresponding author: \texttt{hattab.mahbouba@gmail.com}}
\date{}
\begin{document}
\maketitle\sloppy
\noindent Every value in this document is read from the result files of the released package by \texttt{manuscript/build\_supplement.py}; none is typed by hand.
\tableofcontents
""" + "\n\n".join(S) + "\n\\end{document}\n"
OUT.mkdir(parents=True, exist_ok=True)
doc = re.sub(r"\\(midrule|toprule|bottomrule)(?=[A-Za-z0-9])", r"\\\1\n", doc)
(OUT / "supplementary.tex").write_text(doc)
for _ in range(2):
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplementary.tex"], cwd=OUT, capture_output=True, text=True)
print(json.dumps({"pdf": (OUT / "supplementary.pdf").exists(), "pdflatex_rc": r.returncode, "tail": r.stdout[-600:] if r.returncode else ""}, indent=1))

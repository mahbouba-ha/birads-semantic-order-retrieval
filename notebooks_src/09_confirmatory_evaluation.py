# %% [markdown]
# # 09 Confirmatory evaluation on the held-out test partition (run once)
# Official test lesions are the queries; the official training lesions are the gallery. Every rule comes from
# config/frozen_protocol.yaml (protocol 1.1.0) and from development/development_selection.json (notebook 08).
#
# Before any test embedding is read, this notebook (1) checks that its own code, the library and the protocol match
# config/confirmatory_lock.json byte for byte, (2) checks the development record and its arrays by SHA-256, and
# (3) writes an unblinding record. A second run is refused unless CBIS_RERUN_REASON gives a reason; every run is kept
# under its own attempt folder and listed in the record.
#
# Evidence level: experimental effectiveness on a held-out partition of a public dataset. Not independent clinical
# validation (H7 reader study and H8 external cohort are not run here).
# %%
import os, sys, json, time, platform
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(os.environ["CBIS_ROOT"]).resolve(); sys.path.insert(0, str(ROOT / "src")); import cbisret as cr, confirm as cf
CFG = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))
CSV_DIR = os.environ["CBIS_CSV_DIR"]; BANK = Path(os.environ["CBIS_FEATURE_BANK"]); RUN = os.environ["CBIS_RUN"]
SYNTHETIC = RUN.startswith("smoke_test"); BANNER = cf.EVIDENCE["synthetic"] if SYNTHETIC else cf.EVIDENCE["confirmatory"]
ok, bad, CODE_LOCK, LOCK = cf.verify_lock(ROOT, ROOT / "config" / "confirmatory_lock.json")
assert ok, f"REFUSED: the code differs from config/confirmatory_lock.json ({bad}). Restore the locked files; a change needs a documented amendment and a new lock before unblinding."
RES = Path(os.environ.get("CBIS_RESULTS_DIR", ROOT / "results")); DEVDIR = RES / RUN / "development"; SEL = json.load(open(DEVDIR / "development_selection.json"))
assert SEL["code_lock_sha256"] == CODE_LOCK, "REFUSED: notebook 08 ran with other code; run it again with the locked code"
for f, h in SEL["dev_arrays_sha256"].items():
    assert cf.sha256_file(DEVDIR / f) == h, f"REFUSED: {f} changed after development"
assert cf.sha256_file(BANK / "manifest.json") == SEL["bank_manifest_sha256"], "REFUSED: the feature bank changed after development"
assert SYNTHETIC == SEL["synthetic"]
CONF = RES / RUN / "confirmatory"; CONF.mkdir(parents=True, exist_ok=True); REC = CONF / "UNBLINDING_RECORD.json"
entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "code_lock_sha256": CODE_LOCK, "locked_on": LOCK.get("locked_on"),
         "development_selection_sha256": cf.sha256_file(DEVDIR / "development_selection.json"), "bank_manifest_sha256": SEL["bank_manifest_sha256"],
         "hi_selected_baseline": SEL["hi_selected_baseline"], "h1_status": SEL["power"]["h1_status"], "python": platform.python_version()}
if REC.exists():
    reason = os.environ.get("CBIS_RERUN_REASON", "").strip()
    assert reason, "REFUSED: the test partition was already evaluated (see confirmatory/UNBLINDING_RECORD.json). Give CBIS_RERUN_REASON to run again; the reason is recorded and every attempt is reported."
    rec = json.load(open(REC)); entry["rerun_reason"] = reason; rec["attempts"].append(entry)
else:
    rec = {"first_unblinding": entry, "attempts": [entry], "banner": BANNER}
ATTEMPT = len(rec["attempts"]) - 1; OUT = CONF / f"attempt_{ATTEMPT}"; OUT.mkdir(exist_ok=True)
json.dump(rec, open(REC, "w"), indent=1)   # written before any test embedding is read
B = CFG["statistics"]["bootstrap"]["B"]; SEEDS = CFG["statistics"]["seeds"]; C_GRID = CFG["concept_model"]["C_grid"]
ENCS = SEL["encoders_used"]; P = cf.PRIMARY; BASE = SEL["hi_selected_baseline"]; T0 = time.time()
print(BANNER, "| attempt", ATTEMPT, "| code", CODE_LOCK[:12], "| HI baseline (development):", BASE)

# %% test queries against the training gallery, per task
perq, tab_hmv, tab_h2, tab_hma, hc_pairs, hl, conc_rows, arm_sd, miss_all, test_auroc = [], [], [], [], [], {}, [], [], [], []
for task in ("mass", "calc"):
    Dp, voc, miss = cf.assemble(CSV_DIR, BANK, task, ENCS, parts=("train", "test")); miss_all.append(miss); Tr, Te = Dp["train"], Dp["test"]
    assert miss.missing_view_share.max() <= cf.MAX_MISSING_VIEW_SHARE, f"{task}: more than 1% of a partition's views lack a usable image (D10)"
    dev = np.load(DEVDIR / f"dev_arrays_{task}.npz", allow_pickle=False)
    assert dev["lesion_id"].tolist() == Tr["L"].lesion_id.tolist() and dev["view_id"].tolist() == Tr["rows"].view_id.tolist(), "training set differs from development"
    assert list(dev["vocab"]) == list(voc)
    Ltr, Lte = Tr["L"], Te["L"]; ytr, yte = Ltr.y.values.astype(int), Lte.y.values.astype(int)
    gtr, gte = np.array(Ltr.patient_id.tolist(), dtype=str), np.array(Lte.patient_id.tolist(), dtype=str); nv_tr, nv_te = Ltr.n_views.values, Lte.n_views.values
    J = cf.key_rect(Lte, Ltr, task, "observed_fields"); Ju = cf.key_rect(Lte, Ltr, task, "union"); htr = cr.tie_hash(Ltr.lesion_id)
    blocks = cf.tie_blocks(J, gte, gtr, yte, ytr)
    Qte, Vte = {}, {}
    for e in ENCS:   # concept heads refitted on all training views of this encoder; Platt maps from the development OOF logits
        vl, _ = cf.fit_heads_predict(Tr["Ev"][e], Tr["Yv"], Tr["Mv"], Tr["rows"].patient_id.values, Te["Ev"][e], C_GRID)
        Zte = pd.DataFrame(vl).groupby(Te["view_lesion"]).mean().sort_index().values; Vte[e] = vl
        Qte[e] = cf.platt_fit_apply(dev[f"Z__{e}"], Tr["Yl"], Tr["Ml"], nv_tr, Zte, nv_te)
        r_ = cr.concept_report(Qte[e], Te["Yl"], Te["Ml"], voc, nv_te); r_["task"] = task; r_["encoder"] = e; test_auroc.append(r_)
    _, pv_te = cf.pathology_oof_and_test(Tr["Ev"][P], Tr["rows"].y.values, Tr["rows"].patient_id.values, Te["Ev"][P])
    p_tr = pd.Series(dev["path_view_oof"]).groupby(Tr["view_lesion"]).mean().sort_index().values
    p_te = pd.Series(pv_te).groupby(Te["view_lesion"]).mean().sort_index().values
    sig = lambda z: 1 / (1 + np.exp(-z))
    KEYS = {"random": np.random.default_rng(20261213).random(J.shape), "reader subtlety+density (non-image)": cf.reader_rect(Lte, Ltr),
            f"pathology classifier | {P}": cf.risk_rect(sig(p_te), sig(p_tr)), f"hard concepts | {P}": cf.hard_rect(Qte[P], dev[f"Q__{P}"])}
    for e in ENCS:
        KEYS[f"soft concepts | {e}"] = cf.fuzzy_rect(Qte[e], dev[f"Q__{e}"]); KEYS[f"embedding | {e}"] = cf.cosine_rect(Te["El"][e], Tr["El"][e])
    # Arm A: log-ratio metric learning on frozen ResNet-18 lesion embeddings, one model per seed fitted on the training gallery (D7)
    Jtr = cr.primary_key(Ltr, task, "observed_fields"); arm = []
    for s in SEEDS:
        Ztr_, Zte_ = cf.logratio_fit_project(Tr["El"][P], Jtr, gtr, Te["El"][P], seed=s); arm.append(cf.within_tie(blocks, cf.negeuclid_rect(Zte_, Ztr_)))
    arm = np.array(arm); arm_sd.append({"task": task, "between_seed_sd_of_mean_auc": float(np.nanmean(arm, axis=1).std(ddof=1)), "seeds": SEEDS})
    AUC = {k: cf.within_tie(blocks, S) for k, S in KEYS.items()}; AUC["log-ratio metric learning (5-seed mean) | resnet18"] = np.nanmean(arm, axis=0)
    for k, a in AUC.items():
        perq += [{"task": task, "query": Lte.lesion_id[i], "patient": f"{task}|{gte[i]}", "key": k, "auc": a[i], "n_views": int(nv_te[i])}
                 for i in range(len(Lte)) if blocks[i]["eligible"]]
    # HO: reversals of the tie-resolving ranking against J; top-10 sets under the observed-field and union keys (HMA b); pathology AP
    S_soft = KEYS[f"soft concepts | {P}"]
    ap_soft, rev, top_obs = cf.per_query_ranking_metrics(J, S_soft, blocks, None, htr, yte, ytr)
    bu = cf.tie_blocks(Ju, gte, gtr, yte, ytr); _, _, top_uni = cf.per_query_ranking_metrics(Ju, S_soft, bu, None, htr, yte, ytr)
    ov = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(top_obs, top_uni)]
    tab_hma += [{"task": task, "part": "b", "patient": f"{task}|{gte[i]}", "top10_overlap": ov[i], "reversals": int(rev[i])} for i in range(len(Lte))]
    # H3: cross-fitted concordance (one field's concepts, scored on the other field's descriptors), soft concepts vs pathology classifier
    F1, F2 = cr.FIELDS[task]; c1 = [i for i, c in enumerate(voc) if c.startswith(f"{F1}=")]; c2 = [i for i, c in enumerate(voc) if c.startswith(f"{F2}=")]
    fs_q = {f: [frozenset(s) for s in Lte[f"{f}_items"]] for f in (F1, F2)}; fs_g = {f: [frozenset(s) for s in Ltr[f"{f}_items"]] for f in (F1, F2)}
    Qg = dev[f"Q__{P}"]; Sp = KEYS[f"pathology classifier | {P}"]
    soft_c = (cf.concordance_rect(cf.fuzzy_rect(Qte[P][:, c1], Qg[:, c1]), blocks, htr, fs_q[F2], fs_g[F2]) +
              cf.concordance_rect(cf.fuzzy_rect(Qte[P][:, c2], Qg[:, c2]), blocks, htr, fs_q[F1], fs_g[F1])) / 2
    path_c = (cf.concordance_rect(Sp, blocks, htr, fs_q[F2], fs_g[F2]) + cf.concordance_rect(Sp, blocks, htr, fs_q[F1], fs_g[F1])) / 2
    conc_rows += [{"task": task, "patient": f"{task}|{gte[i]}", "soft": soft_c[i], "pathology": path_c[i]} for i in range(len(Lte))]
    # HMV: withhold one view of two-view eligible queries (the remaining view's logits through the 1-view Platt map)
    Qv1 = cf.platt_fit_apply(dev[f"Z__{P}"], Tr["Yl"], Tr["Ml"], nv_tr, Vte[P], np.ones(len(Vte[P]), int))
    from sklearn.metrics import roc_auc_score
    for i in np.where([b["eligible"] for b in blocks])[0]:
        vs = np.where(Te["view_lesion"] == i)[0]
        if len(vs) != 2:
            continue
        b = blocks[i]; one = [roc_auc_score(b["rel"], cf.fuzzy_rect(Qv1[[v]], Qg[b["blk"]])[0]) for v in vs]
        tab_hmv.append({"task": task, "patient": f"{task}|{gte[i]}", "auc_full": AUC[f"soft concepts | {P}"][i], "auc_one_view": float(np.mean(one))})
    # HC: calibration of the test concepts against the radiologist labels (recorded fields only)
    for i in range(len(Lte)):
        o = Te["Ml"][i] == 1
        hc_pairs.append({"patient": f"{task}|{gte[i]}", "n_views": int(nv_te[i]), "p": Qte[P][i, o], "y": Te["Yl"][i, o]})
    # HL: CTL and DIS per task, test lesions with both fields recorded (D4)
    comp = (Lte[[f"{f}_recorded" for f in (F1, F2)]].sum(axis=1) == 2).values
    hl[task] = cf.hl_task(Te["Yl"][comp], Qte[P][comp], yte[comp].astype(float), gte[comp], B=B, seed=7)
    # H2: cross-view Recall@10, CC view queries against training MLO views (+ the lesion's own MLO view), view-level keys
    rte, rtr = Te["rows"], Tr["rows"]; Vtr1 = cf.platt_fit_apply(dev[f"Z__{P}"], Tr["Yl"], Tr["Ml"], nv_tr, dev[f"V__{P}"], np.ones(len(rtr), int))
    cc = np.where(rte.view.values == "CC")[0]; mlo_tr = np.where(rtr.view.values == "MLO")[0]
    Jv = cf.key_rect(rte.iloc[cc].reset_index(drop=True), pd.concat([rtr.iloc[mlo_tr], rte], ignore_index=True), task)
    Sv = cf.fuzzy_rect(Qv1[cc], np.vstack([Vtr1[mlo_tr], Qv1]))
    gal_pat = np.concatenate([rtr.patient_id.values[mlo_tr], rte.patient_id.values])
    gal_les = np.array(["train|" + x for x in rtr.lesion_id.values[mlo_tr]] + ["test|" + x for x in rte.lesion_id.values])
    gal_view = np.concatenate([rtr.view.values[mlo_tr], rte.view.values]); is_tr = np.arange(len(gal_pat)) < len(mlo_tr)
    for qi, v in enumerate(cc):
        tgt = np.where((~is_tr) & (gal_les == "test|" + rte.lesion_id.values[v]) & (gal_view == "MLO"))[0]
        if len(tgt) != 1:
            continue
        keep = (is_tr & (gal_pat != rte.patient_id.values[v])); keep[tgt[0]] = True; idx = np.where(keep)[0]
        hit = {}
        for name, S in (("soft", Sv[qi]), ("descriptor", Jv[qi])):
            s = S[idx]; st = S[tgt[0]]; r = 1 + int((s > st).sum()) + 0.5 * int((s == st).sum() - 1); hit[name] = float(r <= 10)
        tab_h2.append({"task": task, "patient": f"{task}|{rte.patient_id.values[v]}", **hit})
    # HMA (a): calcification pathology mAP, all lesions vs non-BWC lesions, soft concepts vs descriptor Jaccard alone
    if task == "calc":
        nb_q = (Lte.bwc.values == 0); nb_g = (Ltr.bwc.values == 0); zero = np.zeros_like(S_soft)
        ap_desc, _, _ = cf.per_query_ranking_metrics(J, zero, blocks, None, htr, yte, ytr)
        bn = cf.tie_blocks(J[np.ix_(nb_q, nb_g)], gte[nb_q], gtr[nb_g], yte[nb_q], ytr[nb_g]); hn = htr[nb_g]
        ap_soft_n, _, _ = cf.per_query_ranking_metrics(J[np.ix_(nb_q, nb_g)], S_soft[np.ix_(nb_q, nb_g)], bn, None, hn, yte[nb_q], ytr[nb_g])
        ap_desc_n, _, _ = cf.per_query_ranking_metrics(J[np.ix_(nb_q, nb_g)], zero[np.ix_(nb_q, nb_g)], bn, None, hn, yte[nb_q], ytr[nb_g])
        sn, dn = np.full(len(Lte), np.nan), np.full(len(Lte), np.nan); sn[nb_q] = ap_soft_n; dn[nb_q] = ap_desc_n
        tab_hma += [{"task": task, "part": "a", "patient": f"{task}|{gte[i]}", "soft_all": ap_soft[i], "desc_all": ap_desc[i], "soft_non": sn[i], "desc_non": dn[i]}
                    for i in range(len(Lte))]
    print(task, f"done at {time.time() - T0:.0f} s", flush=True)
PQ = pd.DataFrame(perq); PQ.to_csv(OUT / "test_within_tie_per_query.csv", index=False)
pd.concat(miss_all).to_csv(OUT / "test_missingness.csv", index=False); pd.concat(test_auroc).to_csv(OUT / "test_concept_report.csv", index=False)

# %% the five gates (intersection-union; one-sided alpha 0.05, patient bootstrap, task-prefixed patients)
W = PQ.pivot_table(index=["task", "query", "patient"], columns="key", values="auc").reset_index()
soft = f"soft concepts | {P}"; G = {}
h1 = cf.boot_mean(W[soft].values, W.patient.values, B, 11)
G["H1"] = {"estimate": cf.strip(h1), "rejected": bool(h1["lower_one_sided_95"] <= 0.50 or h1["estimate"] < 0.55), "status": SEL["power"]["h1_status"],
           "rule": CFG["endpoints"]["G_H1_tie_resolution"]["reject_if"], "per_task": {t: cf.strip(cf.boot_mean(W[W.task == t][soft].values, W[W.task == t].patient.values, B, 12)) for t in ("mass", "calc")}}
hi = cf.boot_mean((W[soft] - W[f"embedding | {BASE}"]).values, W.patient.values, B, 13)
G["HI"] = {"baseline": BASE, "estimate": cf.strip(hi), "rejected": bool(hi["lower_one_sided_95"] < -0.02), "superiority": bool(hi["lower_one_sided_95"] > 0),
           "rule": CFG["endpoints"]["G_HI_incremental_utility"]["reject_if"]}
G["HF"] = {**SEL["HF"], "computed_in": "development (out-of-fold), as the protocol defines HF"}
hl_rej = any(v["ctl_detected"] and v["dis"]["upper_one_sided_95"] > 0.35 for v in hl.values())
G["HL"] = {"per_task": hl, "rejected": bool(hl_rej), "applicable": any(v["ctl_detected"] for v in hl.values()),
           "target_dis_le_0.25_met": {t: bool(v["dis"]["estimate"] <= 0.25) for t, v in hl.items()}}
CR = pd.DataFrame(conc_rows); h3 = cf.boot_mean((CR.soft - CR.pathology).values, CR.patient.values, B, 14)
G["H3"] = {"estimate": cf.strip(h3), "rejected": bool(h3["lower_one_sided_95"] <= 0), "target_0.05_met": bool(h3["estimate"] >= 0.05)}
tested = ["HF", "HL", "HI", "H3"] + (["H1"] if SEL["power"]["h1_status"] == "test" else [])
G["method_claim"] = {"gates_tested": tested, "all_tested_gates_pass": not any(G[k]["rejected"] for k in tested),
                     "h1_reported_as": "test" if "H1" in tested else "estimation (pre-registered: power < 0.8 at AUC 0.55)"}
G["banner"] = BANNER; json.dump(G, open(OUT / "gates.json", "w"), indent=1, default=float); print(json.dumps({k: (v.get("rejected") if isinstance(v, dict) else v) for k, v in G.items()}, indent=1, default=str))

# %% secondary hypotheses, Holm-corrected as one family (D6)
def pval(st, null, side):   # bootstrap one-sided p-value of the null region
    st = np.asarray(st); return float((1 + ((st <= null) if side == "le" else (st >= null)).sum()) / (len(st) + 1))
sec = []
HCd = pd.DataFrame(hc_pairs)
def ece_of(idx, nv):
    d = HCd.iloc[idx]; d = d[d.n_views == nv]
    if not len(d): return np.nan
    return cr.ece(np.concatenate(d.p.values), np.concatenate(d.y.values))
e1 = cf.boot_stat(HCd.patient.values, lambda i: ece_of(i, 1), B, 21); e2 = cf.boot_stat(HCd.patient.values, lambda i: ece_of(i, 2), B, 22)
slope = {nv: cf.calib_slope(np.concatenate(HCd[HCd.n_views == nv].p.values), np.concatenate(HCd[HCd.n_views == nv].y.values)) for nv in (1, 2) if (HCd.n_views == nv).any()}
sec.append({"hypothesis": "HC", "estimate": e2["estimate"], "detail": json.dumps({"ece_1view": e1["estimate"], "ece_2view_upper": e2["upper_one_sided_95"], "slope": slope}, default=float),
            "p": pval(e2["_boot"], 0.05, "ge"), "rejected_by_rule": bool(e2["upper_one_sided_95"] > 0.05),
            "target_met": bool(e1["estimate"] <= 0.05 and e2["estimate"] <= 0.05 and all(0.8 <= s <= 1.2 for s in slope.values()))})
HMA = pd.DataFrame(tab_hma); nrev = int(HMA[HMA.part == "b"].reversals.sum())
sec.append({"hypothesis": "HO", "estimate": nrev, "detail": "reversals against J, tie-resolving mode, all test queries", "p": 0.0 if nrev == 0 else 1.0,
            "rejected_by_rule": nrev > 0, "target_met": nrev == 0})
HV = pd.DataFrame(tab_hmv); hv = cf.boot_mean((HV.auc_one_view - HV.auc_full).values, HV.patient.values, B, 23)
sec.append({"hypothesis": "HMV", "estimate": hv["estimate"], "detail": json.dumps(cf.strip(hv), default=float), "p": pval(hv["_boot"], -0.03, "le"),
            "rejected_by_rule": bool(hv["lower_one_sided_95"] < -0.03), "target_met": bool(hv["estimate"] >= -0.03)})
A = HMA[HMA.part == "a"]
fa = lambda i: (np.nanmean(A.desc_all.values[i]) - np.nanmean(A.desc_non.values[i])) - (np.nanmean(A.soft_all.values[i]) - np.nanmean(A.soft_non.values[i]))
ha = cf.boot_stat(A.patient.values, fa, B, 24); Bb = HMA[HMA.part == "b"]; hb = cf.boot_mean(Bb.top10_overlap.values, Bb.patient.values, B, 25)
sec.append({"hypothesis": "HMA", "estimate": ha["estimate"], "detail": json.dumps({"a_drop_difference_desc_minus_soft": cf.strip(ha), "b_top10_overlap": cf.strip(hb)}, default=float),
            "p": max(pval(ha["_boot"], 0.0, "le"), pval(hb["_boot"], 0.80, "le")), "rejected_by_rule": bool(ha["lower_one_sided_95"] <= 0 or hb["estimate"] < 0.80),
            "target_met": bool(ha["estimate"] >= 0.03 and hb["estimate"] >= 0.80)})
H2 = pd.DataFrame(tab_h2); h2 = cf.boot_mean((H2.soft - H2.descriptor).values, H2.patient.values, B, 26)
sec.append({"hypothesis": "H2", "estimate": h2["estimate"], "detail": json.dumps({**cf.strip(h2), "recall10_soft": float(H2.soft.mean()), "recall10_descriptor": float(H2.descriptor.mean())}, default=float),
            "p": pval(h2["_boot"], 0.0, "le"), "rejected_by_rule": bool(h2["lower_one_sided_95"] <= 0), "target_met": bool(h2["estimate"] >= 0.10)})
for hname, why in (("H7", "reader study: not run in this package"), ("H8", "external cohort: not run in this package")):
    sec.append({"hypothesis": hname, "estimate": np.nan, "detail": why, "p": 1.0, "rejected_by_rule": None, "target_met": None})
SEC = pd.DataFrame(sec); _padj, _sup = cf.holm(SEC.p.values); SEC["p_holm"] = _padj
SEC["supported_after_holm"] = pd.Series([bool(x) for x in _sup], index=SEC.index, dtype=object)   # object: H7/H8 get None (pandas 3 refuses None in a bool column)
SEC.loc[SEC.hypothesis.isin(["H7", "H8"]), "supported_after_holm"] = None; SEC["banner"] = BANNER
SEC.to_csv(OUT / "secondary_holm.csv", index=False); print(SEC.drop(columns=["detail", "banner"]).to_string(index=False))

# %% descriptive comparisons: every key; same-backbone (soft(X) - embedding(X)); ResNet-18 soft concepts minus every eligible baseline
rows_k = []
for k in [c for c in W.columns if c not in ("task", "query", "patient")]:
    s = cf.boot_mean(W[k].values, W.patient.values, B, 31)
    rows_k.append({"key": k, "within_tie_auc": s["estimate"], "ci95_low": s["ci95_low"], "ci95_high": s["ci95_high"], "queries": s["n"],
                   **{f"{t}_auc": float(W[W.task == t][k].mean()) for t in ("mass", "calc")}})
pd.DataFrame(rows_k).assign(banner=BANNER).to_csv(OUT / "comparison_all_keys.csv", index=False)
cmp = []
for e in ENCS:
    d1 = cf.boot_mean((W[f"soft concepts | {e}"] - W[f"embedding | {e}"]).values, W.patient.values, B, 32)
    d2 = cf.boot_mean((W[soft] - W[f"embedding | {e}"]).values, W.patient.values, B, 33)
    cmp.append({"encoder": e, "same_backbone_soft_minus_embedding": d1["estimate"], "sb_ci95": (d1["ci95_low"], d1["ci95_high"]),
                "resnet18_soft_minus_this_embedding": d2["estimate"], "r18_ci95": (d2["ci95_low"], d2["ci95_high"]), "r18_lower_one_sided": d2["lower_one_sided_95"],
                "is_gate_baseline": e == BASE})
CMP = pd.DataFrame(cmp); CMP["banner"] = BANNER; CMP.to_csv(OUT / "comparison_backbones.csv", index=False); print(CMP.drop(columns="banner").round(4).to_string(index=False))
pd.DataFrame(arm_sd).to_csv(OUT / "arm_A_seed_variation.csv", index=False)

# %% report
lines = [f"# Confirmatory evaluation, attempt {ATTEMPT}", "", f"**{BANNER}**", "",
         f"Protocol {CFG['protocol_version']}; code lock `{CODE_LOCK}`; HI baseline selected in development: `{BASE}`; H1 status: {SEL['power']['h1_status']}.", "",
         "| Gate | Estimate | One-sided 95% bound | Rejected |", "| --- | --- | --- | --- |",
         f"| H1 within-tie AUC (pooled) | {h1['estimate']:.4f} | lower {h1['lower_one_sided_95']:.4f} | {G['H1']['rejected']} ({G['H1']['status']}) |",
         f"| HI soft(ResNet-18) - {BASE} | {hi['estimate']:.4f} | lower {hi['lower_one_sided_95']:.4f} | {G['HI']['rejected']} |",
         f"| HF median OOF AUROC (development) | {SEL['HF']['median_oof_auroc_pooled']:.4f} | point rule | {SEL['HF']['rejected']} |",
         f"| HL (per task, if CTL detected) | " + "; ".join(f"{t}: DIS {v['dis']['estimate']:.3f}, CTL {'detected' if v['ctl_detected'] else 'not detected'}" for t, v in hl.items()) + f" | upper 0.35 | {G['HL']['rejected']} |",
         f"| H3 concordance, soft - pathology | {h3['estimate']:.4f} | lower {h3['lower_one_sided_95']:.4f} | {G['H3']['rejected']} |", "",
         f"All tested gates pass: **{G['method_claim']['all_tested_gates_pass']}** (tested: {', '.join(tested)}; H1 reported as {G['method_claim']['h1_reported_as']}).", "",
         "Secondary hypotheses (Holm, m = 7): see secondary_holm.csv. Same-backbone and baseline comparisons: comparison_backbones.csv.", "",
         "Scope: a retrieval-method result on the official held-out partition of CBIS-DDSM, whose descriptors were analysed during design. "
         "It is not independent clinical validation: no reader study (H7) and no external cohort (H8) were run."]
(OUT / "REPORT.md").write_text("\n".join(lines)); print("\n".join(lines)); print(f"runtime {time.time() - T0:.0f} s")

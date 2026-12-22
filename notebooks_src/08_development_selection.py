# %% [markdown]
# # 08 Development: concept fidelity (HF), the strongest visual baseline (HI) and power, before unblinding
# Reads the official TRAINING partition's embeddings only (patient-grouped 5-fold cross-validation). The power
# calculation uses the test partition's DESCRIPTORS and the extraction status table (no test image, crop or embedding
# is read). Writes development/development_selection.json; notebook 09 refuses to run without it.
# Protocol 1.1.0: HI's baseline is the eligible visual embedding with the highest pooled development within-tie AUC.
# %%
import os, sys, json, time, platform
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(os.environ["CBIS_ROOT"]).resolve(); sys.path.insert(0, str(ROOT / "src")); import cbisret as cr, confirm as cf
CFG = yaml.safe_load(open(ROOT / "config" / "frozen_protocol.yaml"))
CSV_DIR = os.environ["CBIS_CSV_DIR"]; BANK = Path(os.environ["CBIS_FEATURE_BANK"]); RUN = os.environ["CBIS_RUN"]
RES = Path(os.environ.get("CBIS_RESULTS_DIR", ROOT / "results")); OUT = RES / RUN / "development"; OUT.mkdir(parents=True, exist_ok=True)
SYNTHETIC = RUN.startswith("smoke_test"); man = json.load(open(BANK / "manifest.json"))
assert SYNTHETIC or not man.get("synthetic_software_test"), "this feature bank is synthetic: use a run name that starts with smoke_test"
BANNER = cf.EVIDENCE["synthetic"] if SYNTHETIC else cf.EVIDENCE["development"]
B = CFG["statistics"]["bootstrap"]["B"]; C_GRID = CFG["concept_model"]["C_grid"]; MINPOS = CFG["concept_model"]["min_positive_lesions_for_reporting"]
POWER_REPS = int(os.environ.get("CBIS_POWER_REPS", 40)); HL_REPS = int(os.environ.get("CBIS_HL_POWER_REPS", 20))
FILE_HASHES, CODE_LOCK = cf.lock_digest(ROOT); T0 = time.time()
print(BANNER, "| protocol", CFG["protocol_version"], "| code", CODE_LOCK[:12])

# %% eligible visual baselines (protocol 1.1.0, encoder.roles)
present = [e for e in cf.ELIGIBLE_ORDER if (BANK / f"embeddings__{e}.npy").exists()]
assert cf.PRIMARY in present, "the bank has no ResNet-18 embeddings"
vids = np.load(BANK / "view_ids.npy").astype(str); pos = {v: i for i, v in enumerate(vids)}
Vst = pd.read_parquet(BANK / "views.parquet", columns=["view_id", "status"]); ok_views = set(Vst.view_id[Vst.status == "ok"])
train_views = pd.concat([cr.load_rows(CSV_DIR, t, "train") for t in ("mass", "calc")]).view_id
prim = np.load(BANK / f"embeddings__{cf.PRIMARY}.npy", mmap_mode="r")
used = [v for v in train_views if v in ok_views and v in pos and np.isfinite(prim[pos[v], 0])]
missing_share = 1 - len(used) / len(train_views)
assert missing_share <= cf.MAX_MISSING_VIEW_SHARE, f"{missing_share:.1%} of training views lack a usable image: finish stage 4 first (D10)"
elig = []
for e in present:
    info = cf.encoder_info(man, e) or {}; M = np.load(BANK / f"embeddings__{e}.npy", mmap_mode="r")
    cover = all(np.isfinite(M[pos[v], 0]) for v in used); why = []
    if not cover: why.append("missing for some training views used by ResNet-18")
    if not SYNTHETIC and not info.get("pretrained"): why.append("random weights")
    if e == "mammoclip_b5" and not (info.get("checkpoint_sha256") and info.get("tensors_loaded") == info.get("tensors_in_backbone")):
        why.append("checkpoint not verified by the strict loader")
    elig.append({"encoder": e, "eligible": not why, "reason": "; ".join(why), "dim": info.get("dim"), "source": info.get("source")})
ELIG = pd.DataFrame(elig); ENCS = list(ELIG.encoder[ELIG.eligible]); assert cf.PRIMARY in ENCS
print(ELIG.to_string(index=False))

# %% development: out-of-fold concepts, keys and within-tie AUC per training query, both tasks
perq, fid, miss_all, arr_hash = [], [], [], {}
for task in ("mass", "calc"):
    Dp, voc, miss = cf.assemble(CSV_DIR, BANK, task, ENCS, parts=("train",)); D = Dp["train"]; miss_all.append(miss)
    L = D["L"]; y = L.y.values.astype(int); g = L.patient_id.values; n = len(L)
    J = cr.primary_key(L, task, "observed_fields"); blocks = cf.tie_blocks(J, g, g, y, y)
    keys, save = {}, {"lesion_id": np.array(L.lesion_id.tolist(), dtype=str), "view_id": np.array(D["rows"].view_id.tolist(), dtype=str), "vocab": np.array(voc, dtype=str)}
    for e in ENCS:
        t0 = time.time(); dc = cf.development_concepts(D, e, C_GRID)
        save.update({f"Q__{e}": dc["Q"], f"Qcf__{e}": dc["Q_crossfit"], f"Z__{e}": dc["Z"], f"V__{e}": dc["view_logits"], f"C__{e}": dc["C"]})
        keys[f"soft concepts | {e}"] = cr.sim_fuzzy_minmax(dc["Q"]); keys[f"embedding | {e}"] = cr.sim_cosine(D["El"][e])
        # A5: concept AUROC on the out-of-fold fused logits Z (rank-based; calibration does not change discrimination);
        # calibration error from the cross-fitted maps (out of sample); AUROC of the cross-fitted probabilities kept for comparison
        rep = cr.concept_report(dc["Q_crossfit"], D["Yl"], D["Ml"], voc, L.n_views.values)
        rep_z = cr.concept_report(1 / (1 + np.exp(-dc["Z"])), D["Yl"], D["Ml"], voc, L.n_views.values)
        rep["auroc_crossfit_q"] = rep["auroc"]; rep["auroc"] = rep_z["auroc"].values
        rep["task"] = task; rep["encoder"] = e; fid.append(rep)
        if e == cf.PRIMARY:
            keys[f"hard concepts | {e}"] = cr.sim_hard_jaccard(dc["Q"])
        print(task, e, f"concept heads {time.time() - t0:.0f} s", flush=True)
    pv, _ = cf.pathology_oof_and_test(D["Ev"][cf.PRIMARY], D["rows"].y.values, D["rows"].patient_id.values); save["path_view_oof"] = pv
    pl = pd.Series(pv).groupby(D["view_lesion"]).mean().sort_index().values
    keys[f"pathology classifier | {cf.PRIMARY}"] = cr.sim_risk(1 / (1 + np.exp(-pl)))
    keys["random"] = np.random.default_rng(20261213).random((n, n)); keys["reader subtlety+density (non-image)"] = cf.reader_rect(L, L)
    for k, S in keys.items():
        auc = cf.within_tie(blocks, S)
        perq += [{"task": task, "query": L.lesion_id[i], "patient": f"{task}|{g[i]}", "key": k, "auc": auc[i]} for i in range(n) if blocks[i]["eligible"]]
    f = OUT / f"dev_arrays_{task}.npz"; np.savez_compressed(f, **save); arr_hash[f.name] = cf.sha256_file(f)
PQ = pd.DataFrame(perq); PQ.to_csv(OUT / "dev_within_tie_per_query.csv", index=False)
MISS = pd.concat(miss_all); MISS.to_csv(OUT / "dev_missingness.csv", index=False)

# %% pooled development within-tie AUC per key (patient bootstrap, task-prefixed patients) and the HI baseline selection
dev_tab = []
for k, d in PQ.groupby("key", sort=False):
    s = cf.strip(cf.boot_mean(d.auc.values, d.patient.values, B, 1))
    dev_tab.append({"key": k, "within_tie_auc": s["estimate"], "ci95_low": s["ci95_low"], "ci95_high": s["ci95_high"], "queries": s["n"],
                    **{f"{t}_auc": float(d[d.task == t].auc.mean()) for t in ("mass", "calc")}})
DEV = pd.DataFrame(dev_tab); DEV["banner"] = BANNER; DEV.to_csv(OUT / "dev_within_tie_pooled.csv", index=False)
cand = [(e, float(DEV.set_index("key").loc[f"embedding | {e}", "within_tie_auc"])) for e in cf.ELIGIBLE_ORDER if e in ENCS]
best = max(cand, key=lambda t: (t[1], -cf.ELIGIBLE_ORDER.index(t[0])))   # highest AUC; ties -> earlier in the protocol's order
print(DEV.round(4).to_string(index=False)); print("HI baseline selected on development data:", best)

# %% HF (gate, defined out-of-fold): ResNet-18 concepts, reportable concepts of both tasks pooled
FID = pd.concat(fid); FID.to_csv(OUT / "dev_concept_report.csv", index=False)
F = FID[(FID.encoder == cf.PRIMARY) & (FID.positives >= MINPOS)]
hf_med = float(F.auroc.median()); low = F[F.auroc < 0.60].concept.tolist()
HF = {"median_oof_auroc_pooled": hf_med, "n_reportable": int(len(F)), "per_task_median": F.groupby("task").auroc.median().to_dict(),
      "threshold": CFG["endpoints"]["G_HF_concept_fidelity"]["threshold"], "rejected": bool(hf_med < 0.70),
      "concepts_below_0.60_excluded_from_explanations": low, "decision_rule": "reject if the point estimate < 0.70 (D1, D3)"}
print(json.dumps(HF, indent=1))

# %% power before unblinding: section-6 semi-synthetic procedure on the actual test queries and training gallery (descriptors only)
prep, hl_prep = {}, {}
for task in ("mass", "calc"):
    parts = []
    for part in ("train", "test"):
        r = cr.load_rows(CSV_DIR, task, part); okl = r.groupby("lesion_id").view_id.apply(lambda s: all(v in ok_views for v in s))
        r = r[r.lesion_id.isin(okl[okl].index)]; parts.append(cr.lesion_table(r, task).assign(part=part))
    La = pd.concat(parts, ignore_index=True); voc = cr.vocabulary(cr.load_rows(CSV_DIR, task, "train"), task)
    C, Mm = cr.lesion_label_matrix(La, task, voc); J = cr.primary_key(La, task, "observed_fields")
    y_ = La.y.values.astype(float); g_ = La.patient_id.values.astype(str)
    prep[task] = (C, J, y_, g_, np.where(La.part == "train")[0], np.where(La.part == "test")[0])
    te = np.where((La.part == "test").values & (La[[f + "_recorded" for f in cr.FIELDS[task]]].sum(axis=1) == 2).values)[0]
    hl_prep[task] = (C[te], y_[te], g_[te])
P = cf.h1_power(prep, shifts=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35), reps=POWER_REPS)
dev_soft = float(DEV.set_index("key").loc[f"soft concepts | {cf.PRIMARY}", "within_tie_auc"])
pw055 = cf.interp_power(P, 0.55); pw_dev = cf.interp_power(P, dev_soft); shift_dev = cf.interp_shift(P, dev_soft)
P["banner"] = BANNER; P.to_csv(OUT / "power_h1_semisynthetic.csv", index=False); print(P.round(3).to_string(index=False))
# HL power at the development-matched shift (reduced replicates: a planning figure)
from scipy.stats import norm
hl_rows = []
for rep in range(HL_REPS):
    for task, (C, y_, g_) in hl_prep.items():
        a_ = (C * y_[:, None]).sum(0) + .5; b_ = (C * (1 - y_)[:, None]).sum(0) + .5; c_ = ((1 - C) * y_[:, None]).sum(0) + .5; d_ = ((1 - C) * (1 - y_)[:, None]).sum(0) + .5
        sign = np.sign(np.log(a_ * d_ / (b_ * c_))); prev = C.mean(0).clip(1e-3, 1 - 1e-3); r = np.random.default_rng(9000 + rep)
        z = 0.595 * (2 * C - 1) + r.standard_normal(C.shape) + shift_dev * sign[None, :] * (2 * y_[:, None] - 1)
        l1, l0 = norm.pdf(z - 0.595), norm.pdf(z + 0.595); Qs = prev * l1 / (prev * l1 + (1 - prev) * l0)
        h = cf.hl_task(C, Qs, y_, g_, B=200, seed=rep)
        hl_rows.append({"rep": rep, "task": task, "ctl_detected": h["ctl_detected"], "dis_upper": h["dis"]["upper_one_sided_95"],
                        "hl_rejects": bool(h["ctl_detected"] and h["dis"]["upper_one_sided_95"] > 0.35)})
HLP = pd.DataFrame(hl_rows); HLP.to_csv(OUT / "power_hl_semisynthetic.csv", index=False)
hl_pass = float((~HLP.groupby("rep").hl_rejects.any()).mean())
POWER = {"h1_power_at_auc_0.55": pw055, "h1_power_at_development_auc": pw_dev, "development_within_tie_auc_soft_resnet18": dev_soft,
         "development_matched_shift": shift_dev, "h1_status": "test" if pw055 >= 0.8 else "estimation",
         "hl_share_not_rejected_at_development_shift": hl_pass, "hl_share_ctl_detected": float(HLP.ctl_detected.mean()),
         "reps": {"h1": POWER_REPS, "h1_inner_bootstrap": 500, "hl": HL_REPS, "hl_inner_bootstrap": 200},
         "note": "decision rule as in D1/D2 (one-sided lower bound > 0.50 and point >= 0.55); under it power at a true AUC of 0.55 is bounded near 0.5 (D8)"}
print(json.dumps(POWER, indent=1))

# %% the selection record (hashed into the unblinding record by notebook 09)
emb_hash = {f"embeddings__{e}.npy": man["files"].get(f"embeddings__{e}.npy", {}).get("sha256") for e in ENCS}
sel = {"protocol_version": CFG["protocol_version"], "code_lock_sha256": CODE_LOCK, "code_file_sha256": FILE_HASHES,
       "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runtime_s": round(time.time() - T0, 1), "python": platform.python_version(),
       "synthetic": SYNTHETIC, "banner": BANNER, "bank": str(BANK), "bank_manifest_sha256": cf.sha256_file(BANK / "manifest.json"),
       "bank_embedding_sha256": emb_hash, "encoders_eligibility": elig, "encoders_used": ENCS,
       "hi_selected_baseline": best[0], "hi_selection_rule": CFG["endpoints"]["G_HI_incremental_utility"]["baseline_selection"],
       "hi_candidates_development_auc": dict(cand), "HF": HF, "power": POWER,
       "missingness": MISS.to_dict("records"), "dev_arrays_sha256": arr_hash,
       "test_partition_access": "descriptors and extraction status only; no test image, crop or embedding was read"}
json.dump(sel, open(OUT / "development_selection.json", "w"), indent=1, default=float)
print("written", OUT / "development_selection.json", "|", BANNER)

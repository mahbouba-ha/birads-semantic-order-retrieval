"""Development selection (notebook 08) and the single confirmatory evaluation (notebook 09), protocol 1.1.0.

Functions of arrays only. File handling, the code lock, the unblinding record and the run-once guard are in the
notebooks and in scripts/run_confirmatory.py. Definitions follow config/frozen_protocol.yaml (endpoints, statistics,
amendment_1_1_0.operational_definitions D1-D10).

Partition roles
  development  the official training partition, patient-grouped 5-fold cross-validation (out-of-fold everything)
  evaluation   official test lesions as queries against the training gallery, once
Gallery representations in the evaluation are the development out-of-fold ones (concepts, pathology score), so a
gallery lesion is never described by a model that was fitted on it (D9). Arm A projects both sides with one model.
"""
import hashlib, json
from pathlib import Path

import numpy as np
import pandas as pd

import cbisret as cr

ELIGIBLE_ORDER = ("resnet18", "resnet50", "dinov2_vits14", "mammoclip_b5")
PRIMARY = "resnet18"
LOCKED_FILES = ("src/cbisret.py", "src/confirm.py", "config/frozen_protocol.yaml",
                "notebooks_src/08_development_selection.py", "notebooks_src/09_confirmatory_evaluation.py",
                "scripts/run_confirmatory.py")
EVIDENCE = {"synthetic": "SYNTHETIC SOFTWARE VALIDATION - NOT A RESULT",
            "development": "EXPERIMENTAL EFFECTIVENESS - DEVELOPMENT (official training partition, cross-validated; no gate except HF)",
            "confirmatory": "EXPERIMENTAL EFFECTIVENESS - CONFIRMATORY (held-out official test partition of a public dataset; NOT independent clinical validation)"}
MAX_MISSING_VIEW_SHARE = 0.01   # D10


# ----------------------------------------------------------------------------- code lock
def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def lock_digest(root, files=LOCKED_FILES):
    root = Path(root); fh = {f: sha256_file(root / f) for f in files}
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(fh.items())).encode()).hexdigest()
    return fh, combined


def verify_lock(root, lock_path):
    lock = json.load(open(lock_path)); fh, combined = lock_digest(root, tuple(lock["files"]))
    bad = [f for f in lock["files"] if fh[f] != lock["files"][f]]
    return (not bad and combined == lock["lock_sha256"]), bad, combined, lock


# ----------------------------------------------------------------------------- data
def encoder_info(man, enc):
    return man.get("config", {}).get("encoders", {}).get(enc) or man.get("added_encoders", {}).get(enc)


def assemble(csv_dir, bank, task, encoders, parts=("train", "test")):
    """Views with status ok and a finite embedding for every requested encoder; lesion tables per partition.
    Returns {part: dict(rows, L, Ev{enc}, El{enc}, view_lesion, Yv, Mv, Yl, Ml)}, vocabulary, missingness table."""
    bank = Path(bank); vids = np.load(bank / "view_ids.npy").astype(str); pos = {v: i for i, v in enumerate(vids)}
    V = pd.read_parquet(bank / "views.parquet", columns=["view_id", "status"]); ok = set(V.view_id[V.status == "ok"])
    emb = {e: np.load(bank / f"embeddings__{e}.npy", mmap_mode="r") for e in encoders}
    voc = cr.vocabulary(cr.load_rows(csv_dir, task, "train"), task)   # vocabulary from the training partition
    out, miss = {}, []
    for part in parts:
        rows = cr.load_rows(csv_dir, task, part); n0 = len(rows); l0 = rows.lesion_id.nunique()
        keep = rows.view_id.isin(ok) & rows.view_id.isin(pos.keys())
        for e in encoders:
            keep &= rows.view_id.map(lambda v: v in pos and bool(np.isfinite(emb[e][pos[v], 0])))
        rows = rows[keep].reset_index(drop=True)
        L = cr.lesion_table(rows, task).reset_index(drop=True)
        idx = np.array([pos[v] for v in rows.view_id])
        Ev = {e: np.asarray(emb[e][idx], np.float32) for e in encoders}
        lid_index = {l: i for i, l in enumerate(L.lesion_id)}; vl = rows.lesion_id.map(lid_index).values
        El = {e: pd.DataFrame(Ev[e]).groupby(vl).mean().sort_index().values for e in encoders}
        Yv, Mv = cr.view_label_matrix(rows, task, voc); Yl, Ml = cr.lesion_label_matrix(L, task, voc)
        out[part] = dict(rows=rows, L=L, Ev=Ev, El=El, view_lesion=vl, Yv=Yv, Mv=Mv, Yl=Yl, Ml=Ml)
        miss.append({"task": task, "partition": part, "views_in_csv": n0, "views_used": len(rows), "views_missing": n0 - len(rows),
                     "lesions_in_csv": l0, "lesions_used": len(L), "lesions_missing": l0 - len(L),
                     "missing_view_share": round((n0 - len(rows)) / max(n0, 1), 5)})
    return out, voc, pd.DataFrame(miss)


# ----------------------------------------------------------------------------- concept model
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def _choose_C(X, y, groups, C_grid, cap):
    """The inner grouped CV of cr.fit_masked_heads, on one concept's masked training views."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    best, bestC = np.inf, C_grid[0]
    k = min(3, len(np.unique(groups)))
    if k < 2:
        return bestC
    for Cv in C_grid:
        ll = []
        for a, b in GroupKFold(k).split(X, groups=groups):
            if y[a].min() == y[a].max():
                continue
            sc = StandardScaler().fit(X[a]); w = min(cap, (1 - y[a].mean()) / max(y[a].mean(), 1e-6))
            m = LogisticRegression(C=Cv, max_iter=3000, class_weight={0: 1.0, 1: w}).fit(sc.transform(X[a]), y[a])
            p = np.clip(m.predict_proba(sc.transform(X[b]))[:, 1], 1e-6, 1 - 1e-6)
            ll.append(-np.mean(y[b] * np.log(p) + (1 - y[b]) * np.log(1 - p)))
        if ll and np.mean(ll) < best:
            best, bestC = np.mean(ll), Cv
    return bestC


def fit_heads_predict(Xtr, Y, M, groups, Xte, C_grid=(0.01, 0.1, 1.0), cap=10.0):
    """Masked per-concept heads fitted on ALL training views (C by inner grouped CV, as in development); test view logits."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    K = Y.shape[1]; out = np.zeros((len(Xte), K)); chosen = np.full(K, np.nan)
    for c in range(K):
        tr = np.where(M[:, c] == 1)[0]; yt = Y[tr, c]
        if len(tr) == 0 or yt.min() == yt.max():
            out[:, c] = _logit(np.full(len(Xte), yt.mean() if len(tr) else 0.5)); continue
        Cb = _choose_C(Xtr[tr], yt, groups[tr], C_grid, cap)
        sc = StandardScaler().fit(Xtr[tr]); w = min(cap, (1 - yt.mean()) / max(yt.mean(), 1e-6))
        m = LogisticRegression(C=Cb, max_iter=3000, class_weight={0: 1.0, 1: w}).fit(sc.transform(Xtr[tr]), yt)
        out[:, c] = m.decision_function(sc.transform(Xte)); chosen[c] = Cb
    return out, chosen


def platt_fit_apply(Ztr, Ytr, Mtr, nv_tr, Zte, nv_te):
    """Per-concept Platt maps fitted on training out-of-fold lesion logits, separately by view count, applied to new logits."""
    from sklearn.linear_model import LogisticRegression
    q = np.full(Zte.shape, np.nan)
    for nv in (1, 2):
        te = np.where(nv_te == nv)[0]
        if not len(te):
            continue
        for c in range(Zte.shape[1]):
            obs = np.where((nv_tr == nv) & (Mtr[:, c] == 1))[0]
            if len(obs) < 2 or Ytr[obs, c].min() == Ytr[obs, c].max():
                q[te, c] = 1 / (1 + np.exp(-Zte[te, c])); continue
            m = LogisticRegression(C=1e4, max_iter=2000).fit(Ztr[obs, c][:, None], Ytr[obs, c])
            q[te, c] = m.predict_proba(Zte[te, c][:, None])[:, 1]
    return q


def pathology_oof_and_test(Xv_tr, y_tr, g_tr, Xv_te=None):
    """Baseline pathology classifier (never part of the concept model): view logits, OOF on training, full fit for test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y_tr))
    for tr, te in GroupKFold(5).split(Xv_tr, y_tr, g_tr):
        sc = StandardScaler().fit(Xv_tr[tr]); m = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(Xv_tr[tr]), y_tr[tr])
        oof[te] = m.decision_function(sc.transform(Xv_tr[te]))
    if Xv_te is None:
        return oof, None
    sc = StandardScaler().fit(Xv_tr); m = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(Xv_tr), y_tr)
    return oof, m.decision_function(sc.transform(Xv_te))


def development_concepts(D, enc, C_grid):
    """Out-of-fold lesion concepts on the training partition.
    Protocol 1.1.2, amendment A5: the gallery's calibrated concepts Q come from ONE Platt map per concept and view count,
    fitted on all training out-of-fold fused logits Z: the same map that calibrates test queries (platt_fit_apply).
    Cross-fitted maps (Q_crossfit, as in notebooks 04-05) are kept only to report out-of-sample calibration: pooled
    across folds, each fold's map has its own intercept, near the training fold's prevalence when the slope is weak,
    which reorders lesions between folds (on the real mass pilot it reversed 4 of 10 reportable concepts)."""
    rows, L = D["rows"], D["L"]; gv = rows.patient_id.values; nv = L.n_views.values
    oof_v, chosen = cr.fit_masked_heads(D["Ev"][enc], D["Yv"], D["Mv"], gv, tuple(C_grid))
    Z = pd.DataFrame(oof_v).groupby(D["view_lesion"]).mean().sort_index().values
    Q_cf = cr.platt_by_view_count(Z, D["Yl"], D["Ml"], nv, L.patient_id.values)
    Q = platt_fit_apply(Z, D["Yl"], D["Ml"], nv, Z, nv)
    return {"view_logits": oof_v, "Z": Z, "Q": Q, "Q_crossfit": Q_cf, "C": chosen}


# ----------------------------------------------------------------------------- similarities (queries x gallery)
def fuzzy_rect(Qq, Qg):
    S = np.empty((len(Qq), len(Qg)))
    for i in range(len(Qq)):
        mn = np.minimum(Qq[i], Qg).sum(1); mx = np.maximum(Qq[i], Qg).sum(1); S[i] = np.where(mx > 0, mn / np.maximum(mx, 1e-12), 1.0)
    return S


def cosine_rect(Eq, Eg):
    a = Eq / np.maximum(np.linalg.norm(Eq, axis=1, keepdims=True), 1e-12); b = Eg / np.maximum(np.linalg.norm(Eg, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def hard_rect(Qq, Qg, thr=0.5):
    A = (Qq > thr).astype(float); B = (Qg > thr).astype(float); inter = A @ B.T; un = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return np.where(un > 0, inter / np.maximum(un, 1e-12), 1.0)


def risk_rect(pq, pg):
    return -np.abs(np.asarray(pq)[:, None] - np.asarray(pg)[None, :])


def negeuclid_rect(Zq, Zg):
    sq = (Zq ** 2).sum(1)[:, None] + (Zg ** 2).sum(1)[None, :] - 2 * Zq @ Zg.T
    return -np.sqrt(np.maximum(sq, 0))


def reader_rect(Lq, Lg):
    return -(np.abs(Lq.subtlety.values[:, None] - Lg.subtlety.values[None, :]) + np.abs(Lq.breast_density.values[:, None] - Lg.breast_density.values[None, :]))


def key_rect(Lq, Lg, task, rule="observed_fields"):
    """Radiologist-descriptor key between two lesion (or view) tables, through one joint table."""
    A = pd.concat([Lq, Lg], ignore_index=True); J = cr.primary_key(A, task, rule)
    return J[:len(Lq), len(Lq):]


# ----------------------------------------------------------------------------- per-query metrics
def gallery_mask(gq, gg):
    return np.asarray(gq)[:, None] != np.asarray(gg)[None, :]


def tie_blocks(J, gq, gg, yq, yg):
    """For each query: its gallery (other patients), the top J-level block, and eligibility (block holds both pathologies)."""
    G = gallery_mask(gq, gg); out = []
    for q in range(len(J)):
        gal = np.where(G[q])[0]; top = J[q, gal].max(); blk = gal[np.isclose(J[q, gal], top)]
        rel = (yg[blk] == yq[q]).astype(int)
        out.append({"gal": gal, "blk": blk, "rel": rel, "eligible": bool(rel.min() != rel.max())})
    return out


def within_tie(blocks, S):
    """Per-query within-tie AUC of S (NaN for ineligible queries)."""
    from sklearn.metrics import roc_auc_score
    return np.array([roc_auc_score(b["rel"], S[q, b["blk"]]) if b["eligible"] else np.nan for q, b in enumerate(blocks)])


def ranked(J_row, S_row, h_row):
    return np.lexsort((h_row, -S_row, -J_row))


def average_precision(rel):
    if rel.sum() == 0:
        return np.nan
    hits = np.cumsum(rel); return float((hits[rel == 1] / (np.where(rel == 1)[0] + 1)).mean())


def per_query_ranking_metrics(J, S, blocks, hq, hg, yq, yg, field_sets_q=None, field_sets_g=None, K=10):
    """Pathology AP and reversals in the tie-resolving mode, per query."""
    ap, rev, topk = [], [], []
    for q, b in enumerate(blocks):
        gal = b["gal"]; o = gal[ranked(J[q, gal], S[q, gal], hg[gal])]
        rel = (yg[o] == yq[q]).astype(int); ap.append(average_precision(rel)); rev.append(cr.reversals(J[q, o])); topk.append(o[:K])
    return np.array(ap), np.array(rev), topk


def concordance_rect(S_q, blocks, hg, fs_q, fs_g, K=10):
    """Cross-fitted concordance: secondary-only ranking, mean Jaccard of the top-K's sets of the held-out field."""
    out = []
    for q, b in enumerate(blocks):
        gal = b["gal"]; o = gal[np.lexsort((hg[gal], -S_q[q, gal]))][:K]; a = fs_q[q]
        vals = [len(a & fs_g[j]) / len(a | fs_g[j]) if (a | fs_g[j]) else 1.0 for j in o]
        out.append(float(np.mean(vals)) if vals else np.nan)
    return np.array(out)


# ----------------------------------------------------------------------------- bootstrap and decisions
def boot_indices(groups, B, seed):
    g = np.asarray(groups); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; r = np.random.default_rng(seed)
    for _ in range(B):
        yield np.concatenate([idx[u] for u in r.choice(ug, len(ug))])


def boot_mean(values, groups, B=2000, seed=0):
    v = np.asarray(values, float); keep = np.isfinite(v); v, g = v[keep], np.asarray(groups)[keep]
    st = np.array([v[i].mean() for i in boot_indices(g, B, seed)])
    return summarise(float(v.mean()), st, n=len(v))


def boot_stat(groups, fn, B=2000, seed=0):
    """Patient bootstrap of any statistic fn(index array)."""
    g = np.asarray(groups); est = fn(np.arange(len(g))); st = np.array([fn(i) for i in boot_indices(g, B, seed)])
    return summarise(float(est), st, n=len(g))


def summarise(est, st, n=None):
    st = st[np.isfinite(st)]
    return {"estimate": est, "lower_one_sided_95": float(np.percentile(st, 5)), "upper_one_sided_95": float(np.percentile(st, 95)),
            "ci95_low": float(np.percentile(st, 2.5)), "ci95_high": float(np.percentile(st, 97.5)), "n": n, "_boot": st}


def strip(d):
    return {k: v for k, v in d.items() if k != "_boot"}


def holm(pvals, alpha=0.05):
    """Holm step-down: returns adjusted p-values and reject flags, in input order."""
    p = np.asarray(pvals, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj, adj <= alpha


# ----------------------------------------------------------------------------- leakage (HL)
def dis_value(C_rad, Lq, y, prof):
    """Directional inconsistency, as cr.leakage_report computes it."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    a = (C_rad * y[:, None]).sum(0) + .5; b = (C_rad * (1 - y)[:, None]).sum(0) + .5
    c = ((1 - C_rad) * y[:, None]).sum(0) + .5; d = ((1 - C_rad) * (1 - y)[:, None]).sum(0) + .5
    sign = np.sign(np.log(a * d / (b * c))); P = pd.get_dummies(pd.Series(prof)).values.astype(float)
    if y.min() == y.max():
        return np.nan
    m = LogisticRegression(C=1.0, max_iter=5000).fit(StandardScaler().fit_transform(np.hstack([Lq, P])), y)
    w = m.coef_[0][:Lq.shape[1]]
    return float(np.abs(w)[np.sign(w) != sign].sum() / max(np.abs(w).sum(), 1e-12))


def hl_task(C_rad, Q, y, groups, B=2000, seed=0):
    """CTL (nats per lesion, OOF) and DIS with patient-bootstrap one-sided bounds, for one task."""
    Lq = _logit(Q); ctl = cr.oof_logloss(C_rad, y, groups) - cr.oof_logloss(np.hstack([C_rad, Lq]), y, groups)
    prof = np.array(["|".join(map(str, r.astype(int))) for r in C_rad])
    c = boot_mean(ctl, groups, B, seed); detected = c["lower_one_sided_95"] > 0
    d = boot_stat(groups, lambda i: dis_value(C_rad[i], Lq[i], y[i], prof[i]), B, seed + 1)
    return {"ctl": strip(c), "ctl_detected": bool(detected), "dis": strip(d)}


# ----------------------------------------------------------------------------- calibration (HC)
def calib_slope(p, y):
    from sklearn.linear_model import LogisticRegression
    if y.min() == y.max():
        return np.nan
    return float(LogisticRegression(C=1e6, max_iter=5000).fit(_logit(p)[:, None], y).coef_[0, 0])


# ----------------------------------------------------------------------------- Arm A, fitted once on the training gallery
def logratio_fit_project(Xtr, Jtr, gtr, Xte, dim=64, hidden=256, epochs=60, anchors_per_step=64, pairs_per_anchor=8, eps=0.05,
                         lr=1e-3, weight_decay=1e-4, seed=0):
    """The training loop of cr.logratio_metric_oof on all training lesions; returns projections of training and test lesions."""
    import torch
    from sklearn.preprocessing import StandardScaler
    torch.manual_seed(seed); rng = np.random.default_rng(seed); g = np.asarray(gtr)
    sc = StandardScaler().fit(Xtr); X = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
    D = torch.tensor(1.0 - Jtr + eps, dtype=torch.float32); same = torch.tensor(g[:, None] == g[None, :])
    f = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, dim))
    opt = torch.optim.Adam(f.parameters(), lr=lr, weight_decay=weight_decay); m = len(Xtr)
    for _ in range(epochs * max(1, m // anchors_per_step)):
        a = torch.tensor(rng.integers(0, m, anchors_per_step)).repeat_interleave(pairs_per_anchor)
        i = torch.tensor(rng.integers(0, m, len(a))); j = torch.tensor(rng.integers(0, m, len(a)))
        keep = (~same[a, i]) & (~same[a, j]) & (D[a, i] != D[a, j])
        if keep.sum() < 2:
            continue
        a, i, j = a[keep], i[keep], j[keep]; z = f(X)
        dai = (z[a] - z[i]).norm(dim=1) + 1e-6; daj = (z[a] - z[j]).norm(dim=1) + 1e-6
        loss = ((dai.log() - daj.log()) - (D[a, i].log() - D[a, j].log())).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return f(X).numpy(), f(torch.tensor(sc.transform(Xte), dtype=torch.float32)).numpy()


# ----------------------------------------------------------------------------- power before unblinding (section 6 procedure)
def h1_power(prep, shifts, reps=40, B=500, beta=0.595, lo_threshold=0.5, point_threshold=0.55):
    """Section-6 semi-synthetic power on the actual test queries and training gallery (descriptors only, no image).
    prep[task] = (C, J, y, g, train_idx, test_idx). Decision as D1/D2: pass if one-sided lower bound > 0.50 and point >= 0.55."""
    from scipy.stats import norm
    from sklearn.metrics import roc_auc_score
    res = []
    for shift in shifts:
        hits, aucs = 0, []
        for rep in range(reps):
            per_q, grp = [], []
            for t, (C, J, y, g, tr, te) in prep.items():
                a_ = (C * y[:, None]).sum(0) + .5; b_ = (C * (1 - y)[:, None]).sum(0) + .5; c_ = ((1 - C) * y[:, None]).sum(0) + .5; d_ = ((1 - C) * (1 - y)[:, None]).sum(0) + .5
                sign = np.sign(np.log(a_ * d_ / (b_ * c_))); prev = C.mean(0).clip(1e-3, 1 - 1e-3)
                r = np.random.default_rng(5000 + rep + (0 if t == "mass" else 777))
                z = beta * (2 * C - 1) + r.standard_normal(C.shape) + shift * sign[None, :] * (2 * y[:, None] - 1)
                l1, l0 = norm.pdf(z - beta), norm.pdf(z + beta); Q = prev * l1 / (prev * l1 + (1 - prev) * l0)
                for q in te:
                    gal = tr[g[tr] != g[q]]; top = J[q, gal].max(); blk = gal[np.isclose(J[q, gal], top)]
                    rel = (y[blk] == y[q]).astype(int)
                    if rel.min() == rel.max():
                        continue
                    s = np.minimum(Q[q], Q[blk]).sum(1) / np.maximum(Q[q], Q[blk]).sum(1)
                    per_q.append(roc_auc_score(rel, s)); grp.append(t + "|" + g[q])
            s_ = boot_mean(per_q, grp, B, rep); aucs.append(s_["estimate"])
            hits += int(s_["lower_one_sided_95"] > lo_threshold and s_["estimate"] >= point_threshold)
        res.append({"severity_shift": shift, "reps": reps, "mean_within_tie_auc": float(np.mean(aucs)), "power": hits / reps,
                    "eligible_test_queries": len(per_q)})
    return pd.DataFrame(res)


def interp_power(P, auc):
    P = P.sort_values("mean_within_tie_auc")
    return float(np.interp(auc, P.mean_within_tie_auc.values, P.power.values))


def interp_shift(P, auc):
    P = P.sort_values("mean_within_tie_auc")
    return float(np.interp(auc, P.mean_within_tie_auc.values, P.severity_shift.values))

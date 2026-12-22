"""cbisret: semantic-order-preserving concept retrieval on CBIS-DDSM.

One module, imported by every notebook. Sections:
  1. descriptors  - CSV parsing, lesion keys, concept vocabulary, field masks
  2. dicom        - DICOM indexing, crop/mask identification by content, preprocessing
  3. features     - frozen torchvision encoders
  4. concepts     - masked per-concept heads, view fusion, calibration by view count
  5. retrieval    - primary key J, secondary keys, ranking modes
  6. metrics      - ties, reversals, within-tie AUC, cross-view recall, concordance, leakage, bootstrap
Nothing here reads pathology or BI-RADS assessment as a model input; both are used only by metrics/strata.
"""
from __future__ import annotations
import hashlib, os, re
from pathlib import Path
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- 1. descriptors
FIELDS = {"mass": ["mass_shape", "mass_margins"], "calc": ["calc_type", "calc_distribution"]}
SYNONYMS = {"LUCENT_CENTERED": "LUCENT_CENTER"}
KEY = ["patient_id", "side", "abnormality_id"]


def _items(v):
    if not isinstance(v, str) or not v.strip() or v.strip().upper() in ("NAN", "N/A"):
        return []
    return sorted({SYNONYMS.get(t.strip().upper(), t.strip().upper()) for t in v.split("-") if t.strip()})


def _series_uid(path):
    parts = [p for p in str(path).strip().replace("\\", "/").split("/") if p]
    return parts[2] if len(parts) >= 4 else None


def load_rows(csv_dir, task, split):
    """One row per (lesion, view) crop, as in the CSVs."""
    f = Path(csv_dir) / f"{task}_case_description_{split}_set.csv"
    d = pd.read_csv(f)
    d.columns = [c.strip().lower().replace(" ", "_") for c in d.columns]
    d = d.rename(columns={"left_or_right_breast": "side", "breast_density": "breast_density"})
    if "breast_density" not in d and "breast density" in d:
        d["breast_density"] = d["breast density"]
    d["task"], d["split"] = task, split
    d["y"] = (d["pathology"].str.upper() == "MALIGNANT").astype(int)
    d["bwc"] = (d["pathology"].str.upper() == "BENIGN_WITHOUT_CALLBACK").astype(int)
    for fld in FIELDS[task]:
        d[fld + "_items"] = d[fld].apply(_items)
        d[fld + "_recorded"] = d[fld + "_items"].apply(lambda s: int(len(s) > 0))
    d["view"] = d["image_view"].str.upper().str.strip()
    d["lesion_id"] = d["patient_id"] + "|" + d["side"] + "|" + d["abnormality_id"].astype(str) + "|" + task
    d["crop_path_csv"] = d["cropped_image_file_path"].astype(str).str.strip()
    d["mask_path_csv"] = d["roi_mask_file_path"].astype(str).str.strip()
    d["crop_series_uid"] = d["crop_path_csv"].apply(_series_uid)
    d["mask_series_uid"] = d["mask_path_csv"].apply(_series_uid)
    d["dicom_patient_folder"] = d["crop_path_csv"].str.split("/").str[0]
    d["view_id"] = d["lesion_id"] + "|" + d["view"]
    return d


def vocabulary(rows, task):
    voc = []
    for fld in FIELDS[task]:
        voc += [f"{fld}={it}" for it in sorted({i for s in rows[fld + "_items"] for i in s})]
    return voc


def view_label_matrix(rows, task, vocab):
    """Y[v, c] in {0,1}; M[v, c] = 1 if the field of concept c was recorded for that view."""
    Y = np.zeros((len(rows), len(vocab)), np.float32); M = np.zeros_like(Y)
    col = {c: k for k, c in enumerate(vocab)}
    for i, (_, r) in enumerate(rows.iterrows()):
        for fld in FIELDS[task]:
            rec = r[fld + "_recorded"]
            for c in vocab:
                if c.startswith(fld + "="):
                    M[i, col[c]] = rec
            for it in r[fld + "_items"]:
                k = col.get(f"{fld}={it}")
                if k is not None:
                    Y[i, k] = 1
    return Y, M


def lesion_table(rows, task):
    g = rows.groupby("lesion_id", sort=True)
    L = g.agg(patient_id=("patient_id", "first"), side=("side", "first"), abnormality_id=("abnormality_id", "first"),
              n_views=("view", "nunique"), views=("view", lambda s: "+".join(sorted(set(s)))), y=("y", "max"),
              bwc=("bwc", "max"), assessment=("assessment", "max"), breast_density=("breast_density", "max"),
              subtlety=("subtlety", "max")).reset_index()
    for fld in FIELDS[task]:
        u = g[fld + "_items"].apply(lambda col: sorted(set().union(*map(set, col))))
        L[fld + "_items"] = L["lesion_id"].map(u)
        L[fld + "_recorded"] = L[fld + "_items"].apply(lambda s: int(len(s) > 0))
        dis = g[fld + "_items"].apply(lambda col: int(len({tuple(x) for x in col}) > 1))
        L[fld + "_disagree"] = L["lesion_id"].map(dis)
    L["task"] = task
    return L


def lesion_label_matrix(L, task, vocab):
    rows = L.copy()
    return view_label_matrix(rows, task, vocab)


def pilot_patients(L, n, seed):
    """Seeded patient sample stratified by 'any malignant lesion'."""
    p = L.groupby("patient_id")["y"].max().reset_index()
    rng = np.random.default_rng(seed); out = []
    for val, grp in p.groupby("y"):
        k = int(round(n * len(grp) / len(p)))
        out += list(rng.choice(grp["patient_id"].values, size=min(k, len(grp)), replace=False))
    return sorted(out)


# ----------------------------------------------------------------------------- 2. dicom
def read_dicom(path, pixels=True):
    import pydicom
    ds = pydicom.dcmread(str(path), stop_before_pixels=not pixels)
    meta = {k: str(getattr(ds, k, "")) for k in ["SeriesInstanceUID", "SOPInstanceUID", "StudyInstanceUID", "PatientID",
                                                  "SeriesDescription", "ImageType", "Rows", "Columns", "BitsStored",
                                                  "PhotometricInterpretation", "DerivationDescription"]}
    arr = ds.pixel_array if pixels else None
    return arr, meta


def classify_image(arr, meta):
    """Return ('mask' | 'crop' | 'unknown', evidence). Pixel content decides; metadata only corroborates."""
    vals = np.unique(arr) if arr.size <= 4_000_000 else np.unique(arr[::4, ::4])
    binary = len(vals) <= 2 and vals.min() == 0
    frac_on = float((arr > 0).mean())
    desc = (meta.get("SeriesDescription", "") + " " + meta.get("ImageType", "") + " " + meta.get("DerivationDescription", "")).lower()
    meta_says = "mask" if ("mask" in desc or "roi" in desc) else ("crop" if "crop" in desc else "none")
    if binary and frac_on < 0.5:
        label = "mask"
    elif not binary and len(vals) > 16:
        label = "crop"
    else:
        label = "unknown"
    return label, {"n_unique": int(len(vals)), "binary": bool(binary), "frac_nonzero": round(frac_on, 4),
                   "rows": int(arr.shape[0]), "cols": int(arr.shape[1]), "meta_says": meta_says,
                   "meta_conflict": bool(meta_says != "none" and label != "unknown" and meta_says != label)}


def index_downloads(download_dir):
    """Walk <download_dir>/<SeriesInstanceUID>/*.dcm and classify every image."""
    recs = []
    for p in sorted(Path(download_dir).rglob("*.dcm")):
        arr, meta = read_dicom(p)
        lab, ev = classify_image(arr, meta)
        recs.append({"file": str(p), "folder_series_uid": p.parent.name, **meta, "label": lab, **ev,
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return pd.DataFrame(recs)


def map_rows_to_images(rows, index):
    """For each CSV row, find exactly one crop and one mask among the series its two CSV paths name."""
    by_series = {k: v for k, v in index.groupby("SeriesInstanceUID")}
    out = []
    for _, r in rows.iterrows():
        cand = pd.concat([by_series[u] for u in {r["crop_series_uid"], r["mask_series_uid"]} if u in by_series]) \
            if any(u in by_series for u in (r["crop_series_uid"], r["mask_series_uid"])) else pd.DataFrame()
        crops = cand[cand["label"] == "crop"] if len(cand) else cand
        masks = cand[cand["label"] == "mask"] if len(cand) else cand
        status = "ok" if (len(crops) == 1 and len(masks) == 1) else f"crops={len(crops)},masks={len(masks)}"
        pid_ok = bool(len(cand)) and all(cand["PatientID"].astype(str).str.strip() == r["dicom_patient_folder"])
        # does the file the CSV calls the crop exist under that name, and is it really the crop by content?
        named = cand[cand["file"].map(lambda f: Path(f).name) == Path(r["crop_path_csv"]).name] if len(cand) else cand
        swapped = (None if len(named) != 1 else bool(named["label"].iloc[0] != "crop"))
        out.append({"view_id": r["view_id"], "status": status, "patient_id_matches_folder": pid_ok,
                    "crop_file": crops["file"].iloc[0] if len(crops) == 1 else None,
                    "mask_file": masks["file"].iloc[0] if len(masks) == 1 else None,
                    "csv_named_crop_is_not_crop_by_content": swapped})
    return pd.DataFrame(out)


def preprocess_crop(arr, size=224, lo=0.5, hi=99.5):
    a = arr.astype(np.float32)
    p0, p1 = np.percentile(a, [lo, hi])
    a = np.clip((a - p0) / max(p1 - p0, 1e-6), 0, 1)
    h, w = a.shape; s = max(h, w)
    pad = np.zeros((s, s), np.float32); pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    from PIL import Image
    return np.asarray(Image.fromarray(pad).resize((size, size), Image.BILINEAR), dtype=np.float32)


# ----------------------------------------------------------------------------- 3. features
def get_encoder(name="resnet18", weights="IMAGENET1K_V1"):
    import torch, torchvision
    if name != "resnet18":
        raise ValueError("only resnet18 is wired in v1.0.0")
    w = None if weights in (None, "none", "None") else torchvision.models.ResNet18_Weights[weights]
    m = torchvision.models.resnet18(weights=w)
    m.fc = torch.nn.Identity(); m.eval()
    return m


def embed(model, images, batch=32):
    """images: (n, H, W) float in [0,1] -> (n, 512) embeddings."""
    import torch
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.asarray(images[i:i + batch], np.float32))[:, None].repeat(1, 3, 1, 1)
            out.append(model((x - mean) / std).numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- 4. concepts
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fit_masked_heads(X, Y, M, groups, C_grid=(0.01, 0.1, 1.0), seed=0, n_splits=5, cap=10.0):
    """Out-of-fold view-level logits for every concept. A view trains concept c only if M[v, c] == 1."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    n, K = Y.shape; oof = np.full((n, K), np.nan); chosen = np.full(K, np.nan)
    outer = list(GroupKFold(n_splits).split(X, groups=groups))
    for c in range(K):
        for tr, te in outer:
            tr = tr[M[tr, c] == 1]
            yt = Y[tr, c]
            if len(tr) == 0 or yt.min() == yt.max():
                oof[te, c] = _logit(np.full(len(te), yt.mean() if len(tr) else 0.5)); continue
            best, bestC = np.inf, C_grid[0]
            inner = list(GroupKFold(min(3, len(np.unique(groups[tr])))).split(X[tr], groups=groups[tr]))
            for Cv in C_grid:
                ll = []
                for a, b in inner:
                    if Y[tr[a], c].min() == Y[tr[a], c].max(): continue
                    sc = StandardScaler().fit(X[tr[a]])
                    w = min(cap, (1 - Y[tr[a], c].mean()) / max(Y[tr[a], c].mean(), 1e-6))
                    m = LogisticRegression(C=Cv, max_iter=3000, class_weight={0: 1.0, 1: w}).fit(sc.transform(X[tr[a]]), Y[tr[a], c])
                    p = np.clip(m.predict_proba(sc.transform(X[tr[b]]))[:, 1], 1e-6, 1 - 1e-6)
                    yb = Y[tr[b], c]; ll.append(-np.mean(yb * np.log(p) + (1 - yb) * np.log(1 - p)))
                if ll and np.mean(ll) < best:
                    best, bestC = np.mean(ll), Cv
            sc = StandardScaler().fit(X[tr]); w = min(cap, (1 - yt.mean()) / max(yt.mean(), 1e-6))
            m = LogisticRegression(C=bestC, max_iter=3000, class_weight={0: 1.0, 1: w}).fit(sc.transform(X[tr]), yt)
            oof[te, c] = m.decision_function(sc.transform(X[te]))
            chosen[c] = bestC
    return oof, chosen


def fuse_views(view_logits, view_lesion_ids, lesion_ids, rule="mean_logit"):
    """Lesion-level fused score per concept. mean_logit returns logits; noisy_or / max return probabilities."""
    df = pd.DataFrame(view_logits); df["lid"] = view_lesion_ids
    if rule == "mean_logit":
        return df.groupby("lid").mean().reindex(lesion_ids).values
    p = 1 / (1 + np.exp(-df.drop(columns="lid").values)); dp = pd.DataFrame(p); dp["lid"] = view_lesion_ids
    if rule == "max":
        return dp.groupby("lid").max().reindex(lesion_ids).values
    if rule == "noisy_or":
        lg = pd.DataFrame(np.log(np.clip(1 - p, 1e-12, 1))); lg["lid"] = view_lesion_ids
        return 1 - np.exp(lg.groupby("lid").sum().reindex(lesion_ids).values)
    raise ValueError(rule)


def platt_by_view_count(Z, Y, M, n_views, groups, n_splits=5):
    """Cross-fitted Platt scaling per concept, separately for 1-view and 2-view lesions. Z = fused logits."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    q = np.full(Z.shape, np.nan)
    for nv in (1, 2):
        idx = np.where(n_views == nv)[0]
        if len(idx) < 10: idx_all = idx
        for c in range(Z.shape[1]):
            obs = idx[M[idx, c] == 1]
            k = min(n_splits, len(np.unique(groups[obs]))) if len(obs) else 0
            if k < 2 or Y[obs, c].min() == Y[obs, c].max():
                q[idx, c] = 1 / (1 + np.exp(-Z[idx, c])); continue
            for tr, te in GroupKFold(k).split(obs, groups=groups[obs]):
                a, b = obs[tr], obs[te]
                if Y[a, c].min() == Y[a, c].max():
                    q[b, c] = Y[a, c].mean(); continue
                m = LogisticRegression(C=1e4, max_iter=2000).fit(Z[a, c][:, None], Y[a, c])
                q[b, c] = m.predict_proba(Z[b, c][:, None])[:, 1]
            # lesions whose field was not recorded still get a calibrated probability from the full fit
            unobs = idx[M[idx, c] == 0]
            if len(unobs):
                m = LogisticRegression(C=1e4, max_iter=2000).fit(Z[obs, c][:, None], Y[obs, c])
                q[unobs, c] = m.predict_proba(Z[unobs, c][:, None])[:, 1]
    return q


def ece(p, y, bins=10):
    """Expected calibration error with equal-mass bins."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0: return np.nan
    order = np.argsort(p); chunks = np.array_split(order, min(bins, len(p)))
    return float(sum(len(ch) / len(p) * abs(p[ch].mean() - y[ch].mean()) for ch in chunks if len(ch)))


def concept_report(q, Y, M, vocab, n_views=None):
    from sklearn.metrics import roc_auc_score
    rows = []
    for c, name in enumerate(vocab):
        obs = M[:, c] == 1; y = Y[obs, c]; p = q[obs, c]
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
        r = {"concept": name, "lesions_recorded": int(obs.sum()), "positives": int(y.sum()), "missing_field": int((~obs).sum()),
             "auroc": auc, "ece_all": ece(p, y)}
        if n_views is not None:
            for nv in (1, 2):
                s = obs & (n_views == nv); r[f"ece_{nv}view"] = ece(q[s, c], Y[s, c]); r[f"n_{nv}view"] = int(s.sum())
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 5. retrieval
def primary_key(L, task, rule="observed_fields"):
    """n x n radiologist-descriptor similarity J."""
    n = len(L); fields = FIELDS[task]
    sets = {f: [frozenset(s) for s in L[f + "_items"]] for f in fields}
    if rule == "union":
        items = [frozenset({f + ":" + x for f in fields for x in sets[f][i]}) for i in range(n)]
        return _jacc_sets(items)
    num = np.zeros((n, n)); cnt = np.zeros((n, n))
    for f in fields:
        jf = _jacc_sets(sets[f]); obs = np.array([len(s) > 0 for s in sets[f]])
        both = obs[:, None] & obs[None, :]
        num += np.where(both, jf, 0); cnt += both
    return np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0)


def _jacc_sets(sets):
    voc = sorted(set().union(*sets)); col = {v: k for k, v in enumerate(voc)}
    X = np.zeros((len(sets), max(len(voc), 1)))
    for i, s in enumerate(sets):
        for v in s: X[i, col[v]] = 1
    inter = X @ X.T; size = X.sum(1); union = size[:, None] + size[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 1.0)


def sim_fuzzy_minmax(Q):
    n = len(Q); S = np.empty((n, n))
    for i in range(n):
        mn = np.minimum(Q[i], Q).sum(1); mx = np.maximum(Q[i], Q).sum(1)
        S[i] = np.where(mx > 0, mn / np.maximum(mx, 1e-12), 1.0)
    return S


def sim_cosine(E):
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12); return En @ En.T


def sim_risk(p):
    p = np.asarray(p); return -np.abs(p[:, None] - p[None, :])


def sim_hard_jaccard(Q, thr=0.5):
    H = (Q > thr).astype(float); inter = H @ H.T; s = H.sum(1); un = s[:, None] + s[None, :] - inter
    return np.where(un > 0, inter / np.maximum(un, 1e-12), 1.0)


def tie_hash(lesion_ids, seed=20261213):
    return np.array([int(hashlib.sha256(f"{seed}|{x}".encode()).hexdigest()[:12], 16) for x in lesion_ids], float)


def rank(J_row, S_row, h_row, mode="tie_resolving", alpha=0.5, w=0.25):
    if mode == "tie_resolving":
        return np.lexsort((h_row, -S_row, -J_row))
    if mode == "fusion":
        # J is in [0, 1]; S is min-max scaled to [0, 1] over this query's gallery so that alpha means the same for every key
        lo, hi = np.min(S_row), np.max(S_row); Sn = (S_row - lo) / (hi - lo) if hi > lo else np.zeros_like(S_row, dtype=float)
        return np.lexsort((h_row, -(alpha * J_row + (1 - alpha) * Sn)))
    if mode == "secondary_only":
        return np.lexsort((h_row, -S_row))
    if mode == "band":
        return np.lexsort((h_row, -S_row, -np.floor(J_row / w + 1e-9)))
    raise ValueError(mode)


def gallery_index(groups, q):
    return np.where(groups != groups[q])[0]


def logratio_metric_oof(X, J, groups, dim=64, hidden=256, epochs=60, anchors_per_step=64, pairs_per_anchor=8, eps=0.05,
                        lr=1e-3, weight_decay=1e-4, n_splits=5, seed=0):
    """Arm A on frozen features: a small MLP f is trained so that log(|f(a)-f(i)| / |f(a)-f(j)|) matches
    log(D(a,i) / D(a,j)), D = 1 - J + eps (the log-ratio loss of Kim et al., CVPR 2019), with J the
    observed-field radiologist Jaccard between TRAINING-fold lesions only. Pairs are drawn uniformly at random
    (my simplification; the original mines label-space neighbours). Returns out-of-fold projections (n x dim):
    a test lesion's projection never used its own descriptors or pathology."""
    import torch
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    X = np.asarray(X, np.float32); n = len(X); out = np.zeros((n, dim), np.float32); g = np.asarray(groups)
    for fold, (tr, te) in enumerate(GroupKFold(n_splits).split(X, groups=g)):
        torch.manual_seed(seed + fold); rng = np.random.default_rng(seed + fold)
        sc = StandardScaler().fit(X[tr]); Xtr = torch.tensor(sc.transform(X[tr]), dtype=torch.float32)
        D = torch.tensor(1.0 - J[np.ix_(tr, tr)] + eps, dtype=torch.float32); same = torch.tensor(g[tr][:, None] == g[tr][None, :])
        f = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, dim))
        opt = torch.optim.Adam(f.parameters(), lr=lr, weight_decay=weight_decay); m = len(tr)
        for _ in range(epochs * max(1, m // anchors_per_step)):
            a = torch.tensor(rng.integers(0, m, anchors_per_step)).repeat_interleave(pairs_per_anchor)
            i = torch.tensor(rng.integers(0, m, len(a))); j = torch.tensor(rng.integers(0, m, len(a)))
            keep = (~same[a, i]) & (~same[a, j]) & (D[a, i] != D[a, j])
            if keep.sum() < 2:
                continue
            a, i, j = a[keep], i[keep], j[keep]; z = f(Xtr)
            dai = (z[a] - z[i]).norm(dim=1) + 1e-6; daj = (z[a] - z[j]).norm(dim=1) + 1e-6
            loss = ((dai.log() - daj.log()) - (D[a, i].log() - D[a, j].log())).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            out[te] = f(torch.tensor(sc.transform(X[te]), dtype=torch.float32)).numpy()
    return out


def sim_neg_euclid(Z):
    Z = np.asarray(Z, np.float64); sq = (Z ** 2).sum(1)
    return -np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0))


# ----------------------------------------------------------------------------- 6. metrics
def reversals(J_row_ordered):
    return int((np.diff(J_row_ordered) > 1e-12).sum())


def tie_stats(J, groups, K=10):
    rows = []
    for q in range(len(J)):
        g = gallery_index(groups, q); j = np.sort(J[q, g])[::-1]
        if len(j) < K: continue
        jK = j[K - 1]; n_gt = int((j > jK).sum()); n_eq = int((j == jK).sum())
        tie = n_gt + n_eq > K
        rows.append({"query": q, "boundary_tie": tie, "slots_by_secondary": (K - n_gt) if tie else 0, "tie_group_size": n_eq})
    return pd.DataFrame(rows)


def within_tie_auc(J, S, y, groups, queries=None):
    """Per query: AUC of S for same-pathology vs other-pathology gallery members inside the query's own J-level
    (the level of its best match, i.e. the block a tie-resolving rank orders first). Returns per-query table."""
    from sklearn.metrics import roc_auc_score
    out = []
    for q in (range(len(J)) if queries is None else queries):
        g = gallery_index(groups, q); top = J[q, g].max(); blk = g[np.isclose(J[q, g], top)]
        rel = (y[blk] == y[q]).astype(int)
        if rel.min() == rel.max(): continue
        out.append({"query": q, "auc": roc_auc_score(rel, S[q, blk]), "block": len(blk)})
    return pd.DataFrame(out)


def cross_view_recall(Scv, view_lesion, view_patient, view_name, K=10):
    """Scv: CC-view x MLO-view similarity; relevant = the same lesion's MLO view; gallery = MLO views of other patients + own."""
    cc = np.where(view_name == "CC")[0]; ml = np.where(view_name == "MLO")[0]; out = []
    for qi, v in enumerate(cc):
        target = ml[view_lesion[ml] == view_lesion[v]]
        if len(target) != 1: continue
        keep = (view_patient[ml] != view_patient[v]) | (ml == target[0])
        s = Scv[qi, keep]; cand = ml[keep]
        r = 1 + int((s > s[cand == target[0]][0]).sum()) + 0.5 * int((s == s[cand == target[0]][0]).sum() - 1)
        out.append({"query_view": v, "rank": r, "hit@K": r <= K, "rr": 1 / r})
    return pd.DataFrame(out)


def concordance_at_k(order_gallery, field_sets, q, K=10):
    a = field_sets[q]; top = order_gallery[:K]
    vals = [len(a & field_sets[j]) / len(a | field_sets[j]) if (a | field_sets[j]) else 1.0 for j in top]
    return float(np.mean(vals)) if vals else np.nan


def patient_bootstrap(values_by_query, query_groups, B=2000, seed=0):
    v = np.asarray(values_by_query, float); g = np.asarray(query_groups); ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}; r = np.random.default_rng(seed); stats = []
    for _ in range(B):
        take = np.concatenate([idx[u] for u in r.choice(ug, len(ug))]); stats.append(np.nanmean(v[take]))
    return float(np.nanmean(v)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def oof_logloss(X, y, groups, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
        p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def leakage_report(C_rad, Q, E, y, groups, profile, B=2000, seed=0):
    """CTL, soft-over-hard, residual information (nats/lesion, patient bootstrap) and directional inconsistency."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Lq = _logit(Q); H = (Q > 0.5).astype(float)
    base = oof_logloss(C_rad, y, groups)
    ctl = base - oof_logloss(np.hstack([C_rad, Lq]), y, groups)
    lsoft = oof_logloss(H, y, groups) - oof_logloss(np.hstack([H, Lq]), y, groups)
    beta, *_ = np.linalg.lstsq(np.hstack([Lq, np.ones((len(Lq), 1))]), E, rcond=None)
    R = E - np.hstack([Lq, np.ones((len(Lq), 1))]) @ beta
    resid = oof_logloss(Lq, y, groups) - oof_logloss(np.hstack([Lq, R]), y, groups)
    a = (C_rad * y[:, None]).sum(0) + .5; b = (C_rad * (1 - y)[:, None]).sum(0) + .5
    c = ((1 - C_rad) * y[:, None]).sum(0) + .5; d = ((1 - C_rad) * (1 - y)[:, None]).sum(0) + .5
    sign = np.sign(np.log(a * d / (b * c)))
    P = pd.get_dummies(pd.Series(profile)).values.astype(float)
    m = LogisticRegression(C=1.0, max_iter=5000).fit(StandardScaler().fit_transform(np.hstack([Lq, P])), y)
    w = m.coef_[0][:Lq.shape[1]]
    dis = float(np.abs(w)[np.sign(w) != sign].sum() / max(np.abs(w).sum(), 1e-12))
    rep = {}
    for name, v in (("ctl_nats", ctl), ("soft_over_hard_nats", lsoft), ("residual_nats", resid)):
        est, lo, hi = patient_bootstrap(v, groups, B, seed); rep[name] = est; rep[name + "_lo"] = lo; rep[name + "_hi"] = hi
    rep["ctl_detected"] = rep["ctl_nats_lo"] > 0; rep["dis"] = dis
    return rep

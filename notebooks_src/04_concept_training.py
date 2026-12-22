# %% [markdown]
# # 04 Concept prediction
# Frozen encoder embeddings; one masked logistic head per concept; out-of-fold (patient-grouped 5-fold) view logits.
# Baselines trained on the same embeddings and folds: a pathology classifier (baseline only, never part of the
# concept model). Encoder weights come from CBIS_WEIGHTS (IMAGENET1K_V1 for the pilot; none only in the software test).
# %%
exec(open("_setup.py").read())
crops = np.load(CACHE / "crops_224.npz", allow_pickle=True); rows = pd.read_pickle(CACHE / "rows.pkl"); lab = np.load(CACHE / "labels.npz")
if (CACHE / "view_embeddings_bank.npy").exists():   # feature bank: embeddings computed once, at extraction, by the frozen encoder
    E = np.load(CACHE / "view_embeddings_bank.npy"); weights = json.load(open(CACHE / "bank_encoder.json"))["encoder_name"]
    assert len(E) == len(rows), "feature-bank embeddings are not aligned with the rows"
else:
    weights = os.environ.get("CBIS_WEIGHTS", CFG["encoder"]["primary"]["weights"].split()[-1])
    import torch; torch.manual_seed(0)
    enc = cr.get_encoder("resnet18", weights); E = cr.embed(enc, crops["images"].astype(np.float32))
np.save(CACHE / "view_embeddings.npy", E)
groups = rows.patient_id.values
oof, chosenC = cr.fit_masked_heads(E, lab["Yv"], lab["Mv"], groups, tuple(CFG["concept_model"]["C_grid"]))
np.save(CACHE / "view_concept_logits_oof.npy", oof)
# pathology classifier baseline (view level, OOF)
from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import GroupKFold; from sklearn.preprocessing import StandardScaler
yv = rows.y.values; path_logit = np.zeros(len(yv))
for tr, te in GroupKFold(5).split(E, yv, groups):
    sc = StandardScaler().fit(E[tr]); m = LogisticRegression(C=0.1, max_iter=5000).fit(sc.transform(E[tr]), yv[tr])
    path_logit[te] = m.decision_function(sc.transform(E[te]))
np.save(CACHE / "view_pathology_logit_oof.npy", path_logit)
json.dump({"encoder": "resnet18", "weights": str(weights), "embedding_dim": int(E.shape[1]), "C_chosen": chosenC.tolist(), "banner": BANNER},
          open(OUT / "04_summary.json", "w"), indent=1)
print("embeddings", E.shape, "| weights:", weights)

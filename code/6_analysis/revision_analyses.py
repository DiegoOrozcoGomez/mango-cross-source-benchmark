# -*- coding: utf-8 -*-
"""Analyses added during peer review (AgriEngineering, agriengineering-4751314).

Run after all_summary.py and analysis.py (it reads work/runs/all_runs_targets.csv and
work/runs/validation_predictiveness.csv). Writes CSV tables to work/out/revision/.

  1  Multiple-comparison correction (Benjamini-Hochberg) of the validation correlations
  2  T5 versus T3 under matched conditions (T5 probabilities restricted to the T3 classes,
     same target images), with a hierarchical bootstrap over architectures and seeds
  3  Chance-level macro F1 (uniform guessing, prevalence guessing, majority class)
  4  Effect of the near-duplicate purge per dataset, class and split
  5  Blind check of the near-duplicate thresholds (120 pairs, data/threshold_check_pairs.csv)
  6  Matched background control (same photographs with and without background):
     cross-source macro F1 and Grad-CAM focus, hierarchical bootstrap over images and models
  7  Reference images versus dataset images (overlap check) and sensitivity of the
     reference-to-prototype agreement to centring
  8  Temperature scaling tested at the level of source-target pairs

Usage (from the repository root):
    python code/6_analysis/revision_analyses.py
"""
import glob, json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

REPO = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("MANGO_RUNS", REPO / "work" / "runs"))
BG = Path(os.environ.get("MANGO_RUNS_BG", REPO / "work" / "runs_background_control"))
GC = Path(os.environ.get("MANGO_GRADCAM", REPO / "work" / "gradcam"))
DATA = REPO / "data"
OUT = Path(os.environ.get("MANGO_OUT", REPO / "work" / "out")) / "revision"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
CL = {"T5": ["healthy", "anthracnose", "stem_end_rot", "scab", "bacterial_canker"],
      "T3A": ["healthy", "anthracnose", "stem_end_rot"], "T3B": ["healthy", "anthracnose", "scab"]}
runs = pd.read_csv(RUNS / "all_runs_targets.csv")


def pred(task, src, model, seed, tgt, root=RUNS):
    p = root / task / src / "training" / model / f"seed_{seed}" / f"target_{tgt}_predictions.csv"
    return pd.read_csv(p) if p.exists() else None


def boot_models(per_model, n=5000):
    """Hierarchical bootstrap: resample architectures, then seeds within each architecture."""
    ms = list(per_model.index); bs = []
    for _ in range(n):
        bs.append(np.mean([rng.choice(per_model[m], len(per_model[m])).mean() for m in rng.choice(ms, len(ms))]))
    return np.percentile(bs, [2.5, 97.5])


# 1 ------------------------------------------------------------------ BH correction
vp = pd.read_csv(RUNS / "validation_predictiveness.csv")
vp["q_tau"] = stats.false_discovery_control(vp.p_tau)
vp["q_within"] = stats.false_discovery_control(vp.p_within)
vp.to_csv(OUT / "validation_predictiveness_BH.csv", index=False)
print("1  significant before/after BH:  tau", (vp.p_tau < .05).sum(), (vp.q_tau < .05).sum(),
      "| within", (vp.p_within < .05).sum(), (vp.q_within < .05).sum())

# 2 ------------------------------------------------------------------ matched T5 vs T3
rows = []
for r in runs[runs.task == "T5"].itertuples():
    for t3 in ["T3A", "T3B"]:
        p5, p3 = pred("T5", r.source, r.model, r.seed, r.target), pred(t3, r.source, r.model, r.seed, r.target)
        if p5 is None or p3 is None:
            continue
        L = CL[t3]; p3 = p3[p3.true.isin(L)]
        if p3.true.nunique() < len(L):
            continue
        q = p5[p5.file.isin(p3.file)].copy()
        q["predicted"] = np.array(L)[q[[f"prob_{c}" for c in L]].values.argmax(1)]
        f = lambda d: f1_score(d.true, d.predicted, labels=L, average="macro", zero_division=0)
        rows.append(dict(t3=t3, source=r.source, target=r.target, model=r.model, seed=r.seed, n=len(q),
                         f1_T5_all=r.f1, f1_T5_restricted=f(q), f1_T3=f(p3)))
M = pd.DataFrame(rows); M["d"] = M.f1_T3 - M.f1_T5_restricted
out = []
for k, g in M.groupby(["t3", "source", "target"]):
    lo, hi = boot_models(g.groupby("model").d.apply(np.array))
    out.append(dict(task_T3=k[0], source=k[1], target=k[2], n_images=g.n.iloc[0], F1_T5_all_classes=g.f1_T5_all.mean(),
                    F1_T5_restricted=g.f1_T5_restricted.mean(), F1_T3=g.f1_T3.mean(), diff=g.d.mean(), ci_lo=lo, ci_hi=hi))
pd.DataFrame(out).round(3).to_csv(OUT / "t5_vs_t3_matched.csv", index=False)
print("2  matched T5 vs T3 written")

# 3 ------------------------------------------------------------------ chance level
ch = []
for (t, s, tg), g in runs[runs.in_task].groupby(["task", "source", "target"]):
    r = g.iloc[0]; p = pred(t, s, r.model, r.seed, tg); L = CL[t]; K = len(L)
    pk = p.true.value_counts(normalize=True).reindex(L).fillna(0).values
    ch.append(dict(task=t, source=s, target=tg, K=K,
                   uniform_random=np.mean([2 * x / K / (x + 1 / K) if x > 0 else 0 for x in pk]),
                   prevalence_random=pk.mean(),
                   majority=f1_score(p.true, [L[pk.argmax()]] * len(p), labels=L, average="macro", zero_division=0),
                   observed=g.f1.mean()))
pd.DataFrame(ch).round(3).to_csv(OUT / "chance_macroF1.csv", index=False)

# 4 ------------------------------------------------------------------ purge per class
P = pd.read_csv(DATA / "particiones_v2.csv")
t = P.groupby(["dataset", "clase", "split"]).agg(n=("id", "size"), purged=("purgado", "sum")).reset_index()
t["retained"] = t.n - t.purged; t["pct_purged"] = (100 * t.purged / t.n).round(1)
t.to_csv(OUT / "purge_by_class.csv", index=False)

# 5 ------------------------------------------------------------------ threshold check
j = pd.read_csv(DATA / "threshold_check_pairs.csv")
g = j.groupby("band").agg(pairs_available=("available", "first"), n=("par", "size"),
                          same_photo=("clase", lambda s: (s == "misma_foto").sum()),
                          same_fruit_other_shot=("clase", lambda s: (s == "mismo_fruto_otra_toma").sum()),
                          different_fruit=("clase", lambda s: (s == "frutos_distintos").sum()))
                          
rel = j[j.clase != "frutos_distintos"]
g["related_pairs_ending_in_different_splits"] = rel.groupby("band").residual_cross_split.sum().reindex(g.index).fillna(0).astype(int)
g.to_csv(OUT / "threshold_check_by_band.csv")
print("5  threshold check:\n", g)

# 6 ------------------------------------------------------------------ matched background control
def bg_runs(src):
    rows = []
    for f in glob.glob(str(BG / "T3A" / src / "training" / "*" / "seed_*" / "cross_source_metrics.json")):
        d = json.load(open(f))
        for tg, v in d["targets"].items():
            rows.append(dict(model=d["model"], seed=d["seed"], target=tg, val=d["source_val_f1_macro"],
                             test=d["source_test_f1_macro"], f1=v["f1_macro"]))
    return pd.DataFrame(rows)
if BG.exists():
    B = bg_runs("SenMango").merge(bg_runs("SenMango_bg"), on=["model", "seed", "target"], suffixes=("_orig", "_nb"))
    B = B[B.target.isin(["Amrapali", "MangoDHDS"])]; B["d"] = B.f1_nb - B.f1_orig
    o = []
    for tg, g in B.groupby("target"):
        lo, hi = boot_models(g.groupby("model").d.apply(np.array))
        o.append(dict(target=tg, f1_with_bg=g.f1_orig.mean(), f1_without_bg=g.f1_nb.mean(), diff=g.d.mean(), ci_lo=lo, ci_hi=hi,
                      wilcoxon_model_means_p=stats.wilcoxon(g.groupby("model").d.mean()).pvalue,
                      val_with=g.val_orig.mean(), val_without=g.val_nb.mean()))
    pd.DataFrame(o).round(4).to_csv(OUT / "background_matched_f1.csv", index=False)
    # Figure 10 of the article: per-architecture macro F1 with and without background
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    MM = 1 / 25.4; C1, C2, TXT2, GRID = "#2a78d6", "#eb6834", "#404040", "#d9d9d9"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "legend.frameon": False, "axes.linewidth": 0.6, "axes.edgecolor": TXT2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
                         "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.pad_inches": 0.02})
    NAMES = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "xception": "Xception", "efficientnet_b0": "EfficientNet-B0",
             "convnext_tiny": "ConvNeXt-T", "maxvit_tiny": "MaxViT-T", "swin_tiny": "Swin-T", "vit_base": "ViT-B/16"}
    fig, axs = plt.subplots(1, 2, figsize=(170 * MM, 62 * MM), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.2, wspace=0.08)
    for n, (ax, r) in enumerate(zip(axs, o)):
        pm = B[B.target == r["target"]].groupby("model")[["f1_orig", "f1_nb"]].mean() * 100
        for i, m in enumerate(NAMES):
            ax.plot([pm.loc[m, "f1_orig"], pm.loc[m, "f1_nb"]], [i, i], color=GRID, lw=1.6, zorder=1)
            ax.plot(pm.loc[m, "f1_orig"], i, "o", color=C1, ms=4.5, zorder=2)
            ax.plot(pm.loc[m, "f1_nb"], i, "o", color=C2, ms=4.5, zorder=3)
        ax.set_yticks(range(8), list(NAMES.values())); ax.set_xlim(0, 80); ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"Macro F1-score on {r['target']} (%)\n({'ab'[n]}) Δ = {r['diff'] * 100:+.1f} points "
                      f"(95% CI {r['ci_lo'] * 100:.1f} to {r['ci_hi'] * 100:.1f})", fontsize=8)
    axs[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C1, ms=4.5, label="Trained on SenMango (original background)"),
                        Line2D([], [], marker="o", ls="", color=C2, ms=4.5, label="Trained on SenMango-NB (same photographs, background removed)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0))
    fig.savefig(OUT / "fig10_background_matched.png", dpi=600); plt.close(fig)
    F = pd.read_csv(GC / "gradcam_background_control" / "foco_por_imagen.csv"); C = F[F.kind == "cross"]
    W = C.pivot_table(index=["target", "model", "seed", "file"], columns="source", values=["cam_in_fruit", "correct"]).dropna()
    W.columns = [f"{a}_{b}" for a, b in W.columns]; W = W.reset_index()
    W["dphi"] = W.cam_in_fruit_SenMango_bg - W.cam_in_fruit_SenMango
    o = []
    for tg, g in W.groupby("target"):
        A = g.groupby(["file", "model"]).dphi.mean().unstack().values; ni, nm = A.shape
        bs = [np.nanmean(A[np.ix_(rng.integers(0, ni, ni), rng.integers(0, nm, nm))]) for _ in range(4000)]
        fl = pd.crosstab(g.correct_SenMango, g.correct_SenMango_bg)
        o.append(dict(target=tg, n_images=ni, phi_with_bg=g.cam_in_fruit_SenMango.mean(), phi_without_bg=g.cam_in_fruit_SenMango_bg.mean(),
                      diff=g.dphi.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                      wrong_to_right=fl.loc[0, 1] / len(g), right_to_wrong=fl.loc[1, 0] / len(g)))
    pd.DataFrame(o).round(3).to_csv(OUT / "background_matched_gradcam.csv", index=False)
    print("6  background control written")

# 7 ------------------------------------------------------------------ reference images
E = np.load(DATA / "embeddings_dinov2.npz")["E"].astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
Rr = np.load(DATA / "emb_referencias.npz")["E"].astype(np.float32); Rr /= np.linalg.norm(Rr, axis=1, keepdims=True)
ref = pd.read_csv(DATA / "recortes_referencias.csv")
S = Rr @ E.T
ref.assign(max_similarity_to_any_dataset_image=S.max(1).round(3)).to_csv(OUT / "references_vs_datasets.csv", index=False)
print("7  max DINOv2 similarity of a reference to any dataset image:", S.max().round(3))
m = pd.read_csv(DATA / "manifiesto_limpio_v2.csv"); kk = m[(m.mantener == 1) & m.clase.isin(CL["T5"])]
keep = (ref.archivo != "tnau_stem_end_rot_04.JPG").values; Rf, rf = Rr[keep], ref[keep].reset_index(drop=True)
res = []
for ds in ["Amrapali", "MangoDHDS", "SenMango", "MangoFruitBD"]:
    kd = kk[kk.dataset == ds]; cl = [c for c in CL["T5"] if c in set(kd.clase)]; Xd = E[kd.id.values]; yd = kd.clase.values
    for cen in (False, True):
        mu = Xd.mean(0) if cen else 0
        Pp = np.stack([Xd[yd == c].mean(0) - mu for c in cl]); Pp /= np.linalg.norm(Pp, axis=1, keepdims=True)
        Q = Rf - mu; Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        for i, r in rf.iterrows():
            if r.clase in cl and r.clase not in ("healthy", "scab"):
                res.append(dict(dataset=ds, centred=cen, reference_class=r.clase, agrees=cl[int((Q[i] @ Pp.T).argmax())] == r.clase))
(pd.DataFrame(res).groupby(["reference_class", "dataset", "centred"]).agrees.mean().mul(100).round(0).unstack()
 .to_csv(OUT / "reference_anchoring_centring.csv"))

# 8 ------------------------------------------------------------------ temperature scaling per pair
ts_file = Path(os.environ.get("MANGO_OUT", REPO / "work" / "out")) / "temperature_scaling_runs.csv"
if ts_file.exists():
    ts = pd.read_csv(ts_file); pp = ts[ts.kind == "cross"].groupby(["task", "source", "target"])[["ece", "ece_ts"]].mean()
    up = int((pp.ece_ts > pp.ece).sum())
    print(f"8  temperature scaling raised cross-source ECE in {up} of {len(pp)} pairs; "
          f"sign test p = {stats.binomtest(up, len(pp)).pvalue:.2g}; Wilcoxon p = {stats.wilcoxon(pp.ece_ts, pp.ece).pvalue:.2g}")
print("Tables written to", OUT)

# -*- coding: utf-8 -*-
"""All numbers, tables and figures of the Horticulturae manuscript (mango cross-source study)."""
import json, math, glob, os
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
D = Path(os.environ.get("MANGO_RUNS", REPO / "work" / "runs"))        # unzipped archives/runs_*.zip
DATA = REPO / "data"                                                   # tables shipped with the repository
OUT = Path(os.environ.get("MANGO_OUT", REPO / "work" / "out")); FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4; WIDE = 170 * MM; COL = 125 * MM
C1, C2, C3, TXT, TXT2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#000000", "#404040", "#d9d9d9"
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("b", SEQ)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "legend.frameon": False, "axes.linewidth": 0.6, "axes.edgecolor": TXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.pad_inches": 0.02})
MODELS = {"resnet50": ("ResNet-50", "cnn"), "densenet121": ("DenseNet-121", "cnn"), "xception": ("Xception", "cnn"),
          "efficientnet_b0": ("EfficientNet-B0", "cnn"), "convnext_tiny": ("ConvNeXt-T", "cnn"),
          "maxvit_tiny": ("MaxViT-T", "hybrid"), "swin_tiny": ("Swin-T", "transformer"), "vit_base": ("ViT-B/16", "transformer")}
FAM_C = {"cnn": C1, "hybrid": C2, "transformer": C3}
FAM_N = {"cnn": "CNN", "hybrid": "Hybrid CNN–Transformer", "transformer": "Transformer"}
SRC = {"Amrapali": "Amrapali", "MangoDHDS": "MangoDHDS", "MangoFruitBD": "MangoFruitBD", "SenMango": "SenMango",
       "SenMango_bg": "SenMango-NB"}
AB = {"Amrapali": "AM", "MangoDHDS": "DH", "MangoFruitBD": "FB", "SenMango": "SM", "SenMango_bg": "SM-NB"}
TASK_SRC = {"T5": ["Amrapali", "MangoDHDS"], "T3A": ["Amrapali", "MangoDHDS", "SenMango", "SenMango_bg"],
            "T3B": ["Amrapali", "MangoDHDS", "MangoFruitBD"]}
CLS = {"healthy": "Healthy", "anthracnose": "Anthracnose", "stem_end_rot": "Stem-end rot", "scab": "Scab",
       "bacterial_canker": "Bacterial canker", "alternaria": "Alternaria rot", "black_mould_rot": "Black mould rot",
       "powdery_mildew": "Powdery mildew", "sooty_mould": "Sooty mould"}
facts = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=600)
    plt.close(fig)


# ============================================================ runs
runs = pd.read_csv(D / "all_runs_targets.csv")
runs["name"] = runs.model.map(lambda k: MODELS[k][0])
intask = runs[runs.in_task]
per_run = runs.drop_duplicates(["task", "source", "model", "seed"])

# ---- in-source performance per task/source/model (supplementary)
ins = per_run.groupby(["task", "source", "model"]).agg(val=("val", "mean"), test=("test", "mean"), sd=("test", "std"))
facts["in_source_range"] = [round(per_run.groupby(["task", "source"]).test.mean().min() * 100, 1),
                            round(per_run.groupby(["task", "source"]).test.mean().max() * 100, 1)]

# ---- pair table
pair = intask.groupby(["task", "source", "target"]).agg(test=("test", "mean"), f1=("f1", "mean"),
        f1_sd=("f1", "std"), ece_src=("test_ece", "mean"), ece_tgt=("ece", "mean")).reset_index()
pair["drop"] = (pair.test - pair.f1) * 100
pair.to_csv(OUT / "pairs.csv", index=False)
facts["n_pairs"] = len(pair); facts["drop_range"] = [round(pair["drop"].min(), 1), round(pair["drop"].max(), 1)]
facts["cross_range"] = [round(pair.f1.min() * 100, 1), round(pair.f1.max() * 100, 1)]
facts["ece_src_range"] = [round(pair.ece_src.min(), 3), round(pair.ece_src.max(), 3)]
facts["ece_tgt_range"] = [round(pair.ece_tgt.min(), 3), round(pair.ece_tgt.max(), 3)]

# ============================================================ Figure 2: cross-source matrices
fig, axs = plt.subplots(1, 3, figsize=(WIDE, 62 * MM), gridspec_kw={"width_ratios": [2, 4, 3]})
fig.subplots_adjust(left=0.1, right=0.9, top=0.93, bottom=0.27, wspace=0.55)
for n, (ax, t) in enumerate(zip(axs, ["T5", "T3A", "T3B"])):
    s = TASK_SRC[t]; M = np.full((len(s), len(s)), np.nan)
    for i, a in enumerate(s):
        for j, b in enumerate(s):
            if a == b:
                M[i, j] = per_run[(per_run.task == t) & (per_run.source == a)].test.mean() * 100
            else:
                r = pair[(pair.task == t) & (pair.source == a) & (pair.target == b)]
                if len(r): M[i, j] = r.f1.iloc[0] * 100
    im = ax.imshow(M, cmap=CMAP, vmin=0, vmax=100); ax.grid(False)
    for i in range(len(s)):
        for j in range(len(s)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "—", ha="center", va="center", fontsize=7, color=TXT2); continue
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if M[i, j] > 60 else TXT, fontweight="bold" if i == j else None)
            if i == j:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=1.0, ec=TXT))
    ax.set_xticks(range(len(s)), [AB[x] for x in s]); ax.set_yticks(range(len(s)), [AB[x] for x in s])
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel(f"({'abc'[n]}) {t}\nEvaluated on", fontsize=8, labelpad=3)
    if n == 0: ax.set_ylabel("Trained on")
cax = fig.add_axes([0.92, 0.27, 0.012, 0.66]); cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False)
cb.set_label("Macro F1-score (%)"); cb.ax.tick_params(length=0)
save(fig, "fig2_cross_source")

# ============================================================ Figure 3: per-class transfer T5
O = ["healthy", "anthracnose", "stem_end_rot", "scab", "bacterial_canker"]
def conf(src, tgt):
    fs = glob.glob(str(D / f"T5/{src}/training/*/seed_*/{'test' if src == tgt else 'target_' + tgt}_predictions.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return (pd.crosstab(d.true, d.predicted, normalize="index") * 100).reindex(index=O, columns=O, fill_value=0)
fig, axs = plt.subplots(1, 2, figsize=(WIDE, 72 * MM)); fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.36, wspace=0.12)
short = ["Healthy", "Anthracnose", "Stem-end rot", "Scab", "Bact. canker"]
recalls = {}
for n, (ax, (a, b)) in enumerate(zip(axs, [("Amrapali", "MangoDHDS"), ("MangoDHDS", "Amrapali")])):
    c = conf(a, b); recalls[f"{a}->{b}"] = {k: round(c.loc[k, k], 0) for k in O}
    ax.imshow(c.values, cmap=CMAP, vmin=0, vmax=100); ax.grid(False)
    for i in range(5):
        for j in range(5):
            v = c.values[i, j]
            if v >= 0.5: ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 55 else TXT)
    ax.set_xticks(range(5), short, rotation=40, ha="right"); ax.set_yticks(range(5), short if n == 0 else [])
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel(f"Predicted class\n({'ab'[n]}) Trained on {a}, evaluated on {b}", fontsize=8)
axs[0].set_ylabel("True class")
save(fig, "fig3_per_class_transfer")
facts["recall_T5"] = recalls
cin = {s: (pd.concat([pd.read_csv(f) for f in glob.glob(str(D / f"T5/{s}/training/*/seed_*/test_predictions.csv"))], ignore_index=True)
           .groupby("true").correct.mean() * 100).round(1).to_dict() for s in ["Amrapali", "MangoDHDS"]}
facts["recall_T5_in_source"] = cin

# ============================================================ validation vs target
vp = pd.read_csv(D / "validation_predictiveness.csv")
vp["loss"] = vp.f1_best_target - vp.f1_best_by_val
facts["tau_median"] = round(vp.tau_val.median(), 2); facts["tau_sig"] = int((vp.p_tau < .05).sum())
facts["rho_within_median"] = round(vp.rho_within.median(), 2); facts["rho_within_sig"] = int((vp.p_within < .05).sum())
facts["rho_within_sig_sources"] = vp[vp.p_within < .05].source.value_counts().to_dict()
facts["loss_by_val_max"] = round(vp.loss.max(), 1); facts["loss_by_val_median"] = round(vp.loss.median(), 1)
facts["loss_by_val_n_zero"] = int((vp.loss.abs() < 1e-9).sum())
facts["val_saturated_amrapali"] = vp[vp.source == "Amrapali"].val_sat.tolist()
vp.to_csv(OUT / "validation_predictiveness.csv", index=False)
lab = [f"{t} {AB[s]}→{AB[g]}" for t, s, g in zip(vp.task, vp.source, vp.target)]
order = np.argsort(vp.tau_val.values)
fig, axs = plt.subplots(1, 2, figsize=(WIDE, 88 * MM), sharey=True)
fig.subplots_adjust(left=0.17, right=0.98, top=0.9, bottom=0.22, wspace=0.08)
y = np.arange(len(vp))
ax = axs[0]
ax.axvline(0, color=TXT2, lw=0.6)
for k, i in enumerate(order):
    r = vp.iloc[i]
    ax.plot(r.tau_val, k, "o", ms=4, color=C1, mfc=C1 if r.p_tau < .05 else "white", mew=0.9)
    ax.plot(r.rho_within, k, "s", ms=3.5, color=C2, mfc=C2 if r.p_within < .05 else "white", mew=0.9)
ax.set_yticks(y, [lab[i] for i in order], fontsize=6.5); ax.set_xlim(-1, 1)
ax.set_xlabel("Correlation with cross-source macro F1\n(a) Validation as a predictor", fontsize=8)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C1, ms=4, label="Between architectures (Kendall τ)"),
                   Line2D([], [], marker="s", ls="", color=C2, ms=3.5, label="Within architecture (Spearman ρ)"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec=TXT2, ms=4, label="Hollow: p ≥ 0.05")],
          loc="upper center", bbox_to_anchor=(1.0, 1.13), ncol=3, fontsize=6.5, handletextpad=0.2, columnspacing=1.0)
ax = axs[1]
ax.barh(y, vp.loss.values[order], color=C1, height=0.6)
for k, i in enumerate(order):
    r = vp.iloc[i]
    ax.text(r.loss + 0.4, k, f"{MODELS[[m for m in MODELS if MODELS[m][0] == r.best_by_val][0]][0]} → {r.best_on_target}"
            if r.loss > 0 else "same architecture", va="center", fontsize=5.5, color=TXT2)
ax.set_xlim(0, 46); ax.set_xticks([0, 10, 20, 30]); ax.set_xlabel("Macro F1 lost by choosing the architecture\nwith the best validation score (points)\n(b) Cost of validation-based selection", fontsize=8)
ax.tick_params(axis="y", length=0)
save(fig, "fig4_validation")

# ============================================================ ranks + Friedman
piv = intask.groupby(["task", "source", "target", "model"]).f1.mean().unstack()
fr = stats.friedmanchisquare(*[piv[c] for c in piv]); k, n = piv.shape[1], piv.shape[0]
cd = stats.studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2) * math.sqrt(k * (k + 1) / (6 * n))
rk_t = piv.rank(axis=1, ascending=False).mean()
ins_p = per_run.groupby(["task", "source", "model"]).test.mean().unstack()
fr_i = stats.friedmanchisquare(*[ins_p[c] for c in ins_p])
rk_i = ins_p.rank(axis=1, ascending=False).mean()
cd_i = stats.studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2) * math.sqrt(k * (k + 1) / (6 * ins_p.shape[0]))
facts["friedman_cross"] = {"chi2": round(fr.statistic, 1), "p": float(f"{fr.pvalue:.2g}"), "n": n, "cd": round(cd, 2)}
facts["friedman_in"] = {"chi2": round(fr_i.statistic, 1), "p": float(f"{fr_i.pvalue:.2g}"), "n": ins_p.shape[0], "cd": round(cd_i, 2)}
facts["ranks_cross"] = {MODELS[m][0]: round(v, 2) for m, v in rk_t.sort_values().items()}
facts["ranks_in"] = {MODELS[m][0]: round(v, 2) for m, v in rk_i.sort_values().items()}
facts["kendall_ranks_in_vs_cross"] = round(stats.kendalltau(rk_i[rk_t.index], rk_t).statistic, 2)
sig_pairs = [(MODELS[a][0], MODELS[b][0], round(abs(rk_t[a] - rk_t[b]), 2)) for a, b in combinations(rk_t.index, 2)
             if abs(rk_t[a] - rk_t[b]) > cd]
facts["nemenyi_sig_cross"] = sig_pairs
mean_f1_model = intask.groupby("model").f1.mean() * 100
facts["mean_cross_f1_model"] = {MODELS[m][0]: round(v, 1) for m, v in mean_f1_model.sort_values(ascending=False).items()}
fig, ax = plt.subplots(figsize=(COL, 70 * MM)); fig.subplots_adjust(left=0.08, right=0.62, top=0.95, bottom=0.12)
def spread(vals, gap):
    order = sorted(vals, key=vals.get); pos = {}; last = -1e9
    for m in order:
        pos[m] = max(vals[m], last + gap); last = pos[m]
    return pos
pl, pr = spread(dict(rk_i), 0.2), spread(dict(rk_t), 0.2)
for m in MODELS:
    a, b = rk_i[m], rk_t[m]; c = FAM_C[MODELS[m][1]]
    ax.plot([0, 1], [a, b], color=c, lw=1.2, marker="o", ms=4, mec="white", mew=0.6)
    ax.text(1.05, pr[m], f"{MODELS[m][0]} ({b:.1f})", va="center", fontsize=7, color=TXT)
    ax.text(-0.05, pl[m], f"{a:.1f}", va="center", ha="right", fontsize=6.5, color=TXT2)
ax.set_xlim(-0.25, 1.0); ax.invert_yaxis(); ax.set_xticks([0, 1], ["Same source\n(test split)", "Other sources"])
ax.set_ylabel("Mean rank (1 = best)"); ax.grid(axis="x", visible=False)
ax.legend(handles=[Line2D([], [], color=FAM_C[f], lw=1.2, label=FAM_N[f]) for f in FAM_C],
          loc="upper left", bbox_to_anchor=(1.0, 0.13), fontsize=6.5)
save(fig, "fig5_ranks")

# ============================================================ background control
d3 = intask[(intask.task == "T3A")]
a = d3[d3.source == "SenMango"].set_index(["model", "seed", "target"]).f1
b = d3[d3.source == "SenMango_bg"].set_index(["model", "seed", "target"]).f1
j = pd.concat([a, b], axis=1, keys=["orig", "bg"]).dropna()
bgres = {}
for t, g in j.groupby(level=2):
    w = stats.wilcoxon(g.bg, g.orig)
    bgres[t] = {"orig": round(g.orig.mean() * 100, 1), "bg": round(g.bg.mean() * 100, 1),
                "diff": round((g.bg - g.orig).mean() * 100, 1), "p": round(w.pvalue, 3),
                "per_model": (g.groupby(level=0).mean() * 100).round(1).assign(diff=lambda x: x.bg - x.orig).to_dict("index")}
facts["background_source"] = bgres
x = intask[intask.target.isin(["SenMango", "SenMango_bg"])].pivot_table(index=["task", "source", "model", "seed"], columns="target", values="f1")
w = stats.wilcoxon(x.SenMango, x.SenMango_bg)
facts["background_target"] = {"orig": round(x.SenMango.mean() * 100, 1), "bg": round(x.SenMango_bg.mean() * 100, 1),
                              "p": round(w.pvalue, 2), "n": len(x)}
fig, axs = plt.subplots(1, 2, figsize=(WIDE, 62 * MM), sharey=True); fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.2, wspace=0.08)
mo = list(MODELS)
for n, (ax, t) in enumerate(zip(axs, ["Amrapali", "MangoDHDS"])):
    pm = bgres[t]["per_model"]
    for i, m in enumerate(mo):
        o, bb = pm[m]["orig"], pm[m]["bg"]
        ax.plot([o, bb], [i, i], color=GRID, lw=1.6, zorder=1)
        ax.plot(o, i, "o", color=C1, ms=4.5, zorder=2); ax.plot(bb, i, "o", color=C2, ms=4.5, zorder=3)
    ax.set_yticks(range(8), [MODELS[m][0] for m in mo]); ax.invert_yaxis(); ax.set_xlim(10, 100)
    ax.set_xlabel(f"Macro F1-score on {t} (%)\n({'ab'[n]}) Δ = {bgres[t]['diff']:+.1f} points, Wilcoxon p = {bgres[t]['p']:.3f}", fontsize=8)
    ax.tick_params(axis="y", length=0)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C1, ms=4.5, label="Trained on SenMango (original background)"),
                    Line2D([], [], marker="o", ls="", color=C2, ms=4.5, label="Trained on SenMango-NB (background removed)")],
           loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0))
save(fig, "fig6_background")

# ============================================================ ablation
ab = pd.read_csv(DATA / "ablation_pairs.csv")
abl = {}
for col in ["test", "Amrapali", "MangoFruitBD", "SenMango", "SenMango_bg"]:
    x1, y1 = ab[f"{col}15"], ab[f"{col}30"]; ww = stats.wilcoxon(y1, x1)
    abl[col] = {"e15": round(x1.mean() * 100, 1), "e30": round(y1.mean() * 100, 1), "diff": round((y1 - x1).mean() * 100, 1),
                "better": int((y1 > x1).sum()), "n": len(ab), "p": round(ww.pvalue, 2)}
facts["ablation"] = abl; facts["ablation_best_epoch_30"] = {"median": float(ab.best30.median()), "q": ab.best30.quantile([.25, .75]).tolist(), "at30": int((ab.best30 == 30).sum())}
# training-length diagnostics on all main runs
rows = []
for f in D.glob("*/*/training/*/seed_*/metrics.json"):
    mt = json.load(open(f)); h = pd.read_csv(f.parent / "history.csv")
    rows.append({"best": mt["best_epoch"], "trained": mt["epochs_trained"], "tr_acc": h.loc[h.epoch == mt["best_epoch"], "train_acc"].iloc[0]})
tl = pd.DataFrame(rows)
facts["training_length"] = {"n": len(tl), "early_stop_pct": round((tl.trained < 15).mean() * 100), "best15": int((tl.best == 15).sum()),
                            "best_median": float(tl.best.median()), "best_iqr": tl.best.quantile([.25, .75]).tolist(),
                            "train_acc_median": round(tl.tr_acc.median() * 100, 1)}

# ============================================================ label consistency (DINOv2)
E = np.load(DATA / "embeddings_dinov2.npz")["E"].astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
m = pd.read_csv(DATA / "manifiesto_limpio_v2.csv"); kk = m[(m.mantener == 1) & m.clase.isin(O)]
X = E[kk.id.values]
def protos(ds, center=True):
    sel = (kk.dataset == ds).values; mu = X[sel].mean(0) if center else 0
    cl = [c for c in O if ((kk.dataset == ds) & (kk.clase == c)).any()]
    P = np.stack([X[sel & (kk.clase == c).values].mean(0) - mu for c in cl]); P /= np.linalg.norm(P, axis=1, keepdims=True)
    return cl, P, mu
proto_tab = {}
for s, t in [("Amrapali", "MangoDHDS"), ("MangoDHDS", "Amrapali"), ("SenMango", "MangoDHDS"), ("MangoDHDS", "SenMango"),
             ("MangoFruitBD", "MangoDHDS"), ("MangoDHDS", "MangoFruitBD"), ("Amrapali", "SenMango"), ("SenMango", "Amrapali")]:
    cs, P, _ = protos(s); ct, _, mut = protos(t); sh = [c for c in cs if c in ct]
    P = P[[cs.index(c) for c in sh]]
    sel = ((kk.dataset == t) & kk.clase.isin(sh)).values
    pred = np.array(sh)[((X[sel] - mut) @ P.T).argmax(1)]
    cm = pd.crosstab(kk[sel].clase.values, pred, normalize="index").reindex(index=sh, columns=sh, fill_value=0) * 100
    proto_tab[f"{s}->{t}"] = {c: round(cm.loc[c, c]) for c in sh}
facts["prototype_matching"] = proto_tab
# reference anchoring
R = np.load(DATA / "emb_referencias.npz")["E"].astype(np.float32); ref = pd.read_csv(DATA / "recortes_referencias.csv")
keep = (ref.archivo != "tnau_stem_end_rot_04.JPG").values; R = R[keep]; ref = ref[keep].reset_index(drop=True)
R /= np.linalg.norm(R, axis=1, keepdims=True)
anch = []
for ds in ["Amrapali", "MangoDHDS", "SenMango", "MangoFruitBD"]:
    kd = kk[kk.dataset == ds]; cl = [c for c in O if c in set(kd.clase)]; Xd = E[kd.id.values]; yd = kd.clase.values
    P = np.stack([Xd[yd == c].mean(0) for c in cl]); P /= np.linalg.norm(P, axis=1, keepdims=True)
    S = R @ P.T; sims = R @ Xd.T
    for i, r in ref.iterrows():
        if r.clase not in cl or r.clase in ("healthy", "scab"): continue
        top = np.argsort(-sims[i])[:10]
        anch.append({"dataset": ds, "ref": r.clase, "proto_ok": cl[int(S[i].argmax())] == r.clase,
                     "knn_ok": pd.Series(yd[top]).value_counts().index[0] == r.clase, "proto": cl[int(S[i].argmax())]})
an = pd.DataFrame(anch)
tab = an.groupby(["ref", "dataset"]).agg(n=("proto_ok", "size"), proto=("proto_ok", "mean"), knn=("knn_ok", "mean")).reset_index()
tab[["proto", "knn"]] = (tab[["proto", "knn"]] * 100).round(0)
tab.to_csv(OUT / "reference_anchoring.csv", index=False)
facts["reference_anchoring"] = tab.to_dict("records")
facts["reference_counts"] = ref[~ref.clase.isin(["healthy", "scab"])].clase.value_counts().to_dict()
facts["ser_refs_to_amrapali"] = an[(an.dataset == "Amrapali") & (an.ref == "stem_end_rot")].proto.value_counts().to_dict()
facts["canker_refs_to_amrapali"] = an[(an.dataset == "Amrapali") & (an.ref == "bacterial_canker")].proto.value_counts().to_dict()

# ============================================================ effect of removing inconsistent classes
eff = {}
for t in ["T5", "T3A", "T3B"]:
    r = pair[(pair.task == t) & (pair.source == "Amrapali") & (pair.target == "MangoDHDS")]
    eff[t] = round(r.f1.iloc[0] * 100, 1)
facts["amrapali_to_dhds_by_task"] = eff
json.dump(facts, open(OUT / "facts.json", "w"), indent=1, default=str)
print(json.dumps(facts, indent=1, default=str)[:6000])

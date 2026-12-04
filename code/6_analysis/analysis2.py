# -*- coding: utf-8 -*-
"""Additional analyses: temperature scaling and reliability, critical-difference diagrams, efficiency table,
supplementary figures (HPO search, training curves) and supplementary tables."""
import json, glob
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
D = Path(os.environ.get("MANGO_RUNS", REPO / "work" / "runs"))        # unzipped archives/runs_*.zip
DATA = REPO / "data"                                                   # tables shipped with the repository
OUT = Path(os.environ.get("MANGO_OUT", REPO / "work" / "out")); FIG = OUT / "figures"
MM = 1 / 25.4; WIDE = 170 * MM; COL = 125 * MM
C1, C2, C3, TXT, TXT2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#000000", "#404040", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "legend.frameon": False, "axes.linewidth": 0.6, "axes.edgecolor": TXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.pad_inches": 0.02})
MODELS = {"resnet50": ("ResNet-50", "cnn"), "densenet121": ("DenseNet-121", "cnn"), "xception": ("Xception", "cnn"),
          "efficientnet_b0": ("EfficientNet-B0", "cnn"), "convnext_tiny": ("ConvNeXt-T", "cnn"),
          "maxvit_tiny": ("MaxViT-T", "hybrid"), "swin_tiny": ("Swin-T", "transformer"), "vit_base": ("ViT-B/16", "transformer")}
FAM_C = {"cnn": C1, "hybrid": C2, "transformer": C3}
NAMES = {"SenMango_bg": "SenMango-NB"}
facts = json.load(open(OUT / "facts.json"))
new = {}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=600)
    plt.close(fig)


def ece(p, y, bins=15):
    c, ok = p.max(1), (p.argmax(1) == y)
    e = 0.0
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (c > a) & (c <= b)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - c[m].mean())
    return e


def load(f):
    t = pd.read_csv(f)
    pc = [c for c in t.columns if c.startswith("prob_")]
    cl = [c[5:] for c in pc]
    return np.clip(t[pc].to_numpy(float), 1e-12, 1), t.true.map({c: i for i, c in enumerate(cl)}).to_numpy()


def scale(p, T):
    z = np.log(p) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def cc(p, y):
    return np.stack([p.max(1), p.argmax(1) == y], 1)


def ece_cc(a, bins=15):
    c, ok = a[:, 0], a[:, 1]
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - c[m].mean())
    return e


def fit_T(p, y):
    nll = lambda lt: -np.log(scale(p, np.exp(lt))[np.arange(len(y)), y] + 1e-12).mean()
    r = optimize.minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(r.x))


# ============================================================ temperature scaling
runs = pd.read_csv(D / "all_runs_targets.csv")
intask = runs[runs.in_task]
rows, pooled = [], {"in": [[], [], []], "cross": [[], [], []]}
for (task, src, model, seed), g in intask.groupby(["task", "source", "model", "seed"]):
    d = D / task / src / "training" / model / f"seed_{seed}"
    pv, yv = load(d / "validation_predictions.csv")
    T = fit_T(pv, yv)
    pt, yt = load(d / "test_predictions.csv")
    rows.append(dict(task=task, source=src, target=src, model=model, seed=seed, T=T, kind="in",
                     ece=ece(pt, yt), ece_ts=ece(scale(pt, T), yt), val_acc=(pv.argmax(1) == yv).mean()))
    pooled["in"][0].append(cc(pt, yt)); pooled["in"][1].append(cc(scale(pt, T), yt))
    for tgt in g.target:
        pp, yy = load(d / f"target_{tgt}_predictions.csv")
        rows.append(dict(task=task, source=src, target=tgt, model=model, seed=seed, T=T, kind="cross",
                         ece=ece(pp, yy), ece_ts=ece(scale(pp, T), yy), val_acc=(pv.argmax(1) == yv).mean()))
        pooled["cross"][0].append(cc(pp, yy)); pooled["cross"][1].append(cc(scale(pp, T), yy))
ts = pd.DataFrame(rows)
ts.to_csv(OUT / "temperature_scaling_runs.csv", index=False)
per_run = ts[ts.kind == "in"]
pairs = ts[ts.kind == "cross"].groupby(["task", "source", "target"])[["ece", "ece_ts"]].mean()
w = stats.wilcoxon(pairs.ece, pairs.ece_ts)
new["temperature"] = {
    "T_median": round(per_run["T"].median(), 2), "T_iqr": [round(per_run["T"].quantile(.25), 2), round(per_run["T"].quantile(.75), 2)],
    "T_below_1_pct": round((per_run["T"] < 1).mean() * 100, 1), "T_at_lower_bound_pct": round((per_run["T"] < 0.051).mean() * 100, 1),
    "val_perfect_pct": round((per_run.val_acc == 1).mean() * 100, 1),
    "in_ece": [round(per_run.ece.mean(), 3), round(per_run.ece_ts.mean(), 3)],
    "cross_ece_mean": [round(pairs.ece.mean(), 3), round(pairs.ece_ts.mean(), 3)],
    "cross_pairs_improved": int((pairs.ece_ts < pairs.ece).sum()), "cross_pairs": len(pairs),
    "cross_wilcoxon_p": float(w.pvalue),
    "cross_range_ts": [round(pairs.ece_ts.min(), 3), round(pairs.ece_ts.max(), 3)]}

# reliability diagram: pooled predictions
fig, axs = plt.subplots(1, 2, figsize=(WIDE, 70 * MM))
fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.17, wspace=0.28)
edges = np.linspace(0, 1, 16)
for ax, k, title in zip(axs, ["in", "cross"], ["(a) In-source test splits", "(b) Cross-source targets"]):
    for i, (lab, col) in enumerate([("Uncalibrated", C1), ("Temperature scaling", C2)]):
        a_ = np.concatenate(pooled[k][i])
        c, ok = a_[:, 0], a_[:, 1]
        xs, ys, ns = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (c > a) & (c <= b)
            if m.sum() >= 20:
                xs.append(c[m].mean()); ys.append(ok[m].mean()); ns.append(m.sum())
        ax.plot(xs, ys, "-o", color=col, ms=2.5, lw=1, label=f"{lab} (ECE {ece_cc(a_):.3f})")
    ax.plot([0, 1], [0, 1], color=TXT2, lw=0.6, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("Confidence (maximum predicted probability)"); ax.set_ylabel("Accuracy")
    ax.set_title(title, fontsize=8); ax.legend(loc="lower right")
save(fig, "fig_reliability")

# ============================================================ critical-difference diagrams
BYNAME = {v[0]: v for v in MODELS.values()}
Q05 = 3.031  # Nemenyi q_0.05 for k = 8


def cd_panel(ax, ranks, n, title):
    k = len(ranks); cd = Q05 * np.sqrt(k * (k + 1) / (6 * n))
    items = sorted(ranks.items(), key=lambda x: x[1])
    ax.set_xlim(-1.3, 10.3); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    ax.plot([1, 8], [0.82, 0.82], color=TXT, lw=0.8)
    for r in range(1, 9):
        ax.plot([r, r], [0.82, 0.86], color=TXT, lw=0.8)
        ax.text(r, 0.89, str(r), ha="center", va="bottom", fontsize=7)
    ax.plot([1, 1 + cd], [0.98, 0.98], color=TXT, lw=1.2)
    ax.text(1 + cd / 2, 1.0, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7)
    half = (len(items) + 1) // 2
    for i, (m, r) in enumerate(items):
        nm, fam = BYNAME[m]
        left = i < half
        yy = 0.62 - (i if left else len(items) - 1 - i) * 0.12
        xx = 0.85 if left else 8.15
        ax.plot([r, r, xx], [0.82, yy, yy], color=FAM_C[fam], lw=0.8)
        ax.text(xx + (-0.05 if left else 0.05), yy, f"{nm} ({r:.2f})", ha="right" if left else "left",
                va="center", fontsize=7, color=TXT)
    # cliques: maximal groups with rank range < CD
    vals = [r for _, r in items]
    groups = []
    for i in range(len(vals)):
        j = i
        while j + 1 < len(vals) and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        yy = 0.78 - g * 0.035
        ax.plot([vals[i] - 0.03, vals[j] + 0.03], [yy, yy], color=TXT, lw=2.2, solid_capstyle="round")
    ax.set_title(title, fontsize=8, loc="left", y=1.05)
    return cd


fig, axs = plt.subplots(2, 1, figsize=(WIDE, 95 * MM))
fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, hspace=0.55)
cd_in = cd_panel(axs[0], facts["ranks_in"], 9, "(a) In-source test splits (9 task–source combinations)")
cd_cr = cd_panel(axs[1], facts["ranks_cross"], 18, "(b) Cross-source targets (18 source–target pairs)")
save(fig, "fig_cd")
new["cd"] = {"in": round(cd_in, 2), "cross": round(cd_cr, 2)}

# ============================================================ efficiency table
eff = pd.concat([pd.read_csv(f) for f in glob.glob(str(D / "*/*/efficiency.csv"))])
e = eff.groupby("model").median(numeric_only=True)
cfg = json.load(open(D / "T5/MangoDHDS/model_configs.json"))
cross = facts["mean_cross_f1_model"]
tab = []
for m, (nm, fam) in MODELS.items():
    tab.append({"model": nm, "family": {"cnn": "CNN", "hybrid": "Hybrid", "transformer": "Transformer"}[fam],
                "input": cfg[m]["input_size"][1], "params_M": e.loc[m, "parameters"] / 1e6, "gflops": e.loc[m, "gflops"],
                "cpu_ms": e.loc[m, "cpu_latency_ms"], "gpu_ms": e.loc[m, "gpu_fp32_latency_ms"],
                "cross_f1": cross[nm] if nm in cross else cross[m]})
tab = pd.DataFrame(tab)
tab.to_csv(OUT / "table_architectures.csv", index=False)
new["efficiency"] = tab.round(2).to_dict("records")

# ============================================================ supplementary: HPO and curves
hp = []
for f in glob.glob(str(D / "*/*/hyperparameter_search/*/trials_summary.csv")):
    p = Path(f); t = pd.read_csv(f)
    t["task"], t["source"], t["model"] = p.parts[-5], p.parts[-4], p.parts[-2]
    hp.append(t)
hp = pd.concat(hp)
hp.to_csv(OUT / "hpo_trials_all.csv", index=False)
hp_rows = []
for f in glob.glob(str(D / "*/*/hyperparameter_search/best_hyperparameters_all.json")):
    p = Path(f)
    for m_, v in json.load(open(f)).items():
        hp_rows.append(dict(task=p.parts[-4], source=p.parts[-3], model=m_, lr=v["lr"], wd=v["weight_decay"],
                            ls=v["label_smoothing"], val=v["val_f1_last_epochs"]))
pd.DataFrame(hp_rows).to_csv(OUT / "hyperparameters.csv", index=False)   # Table A1 (selected hyperparameters)
sel = pd.read_csv(OUT / "hyperparameters.csv")
fig, axs = plt.subplots(2, 4, figsize=(WIDE, 85 * MM), sharex=True, sharey=True)
fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.13, wspace=0.12, hspace=0.32)
for ax, (m, (nm, fam)) in zip(axs.flat, MODELS.items()):
    g = hp[hp.model == m]
    for ls_, col in [(0.0, C1), (0.1, C2)]:
        a = g[(g.label_smoothing == ls_) & (g.status == "complete")]
        b = g[(g.label_smoothing == ls_) & (g.status != "complete")]
        ax.scatter(a.lr, a.val_f1_last_epochs * 100, s=4, color=col, alpha=0.7, lw=0)
        ax.scatter(b.lr, b.val_f1_last_epochs * 100, s=4, facecolor="none", edgecolor=col, alpha=0.6, lw=0.5)
    ax.set_xscale("log"); ax.set_title(nm, fontsize=7.5); ax.set_ylim(0, 102)
for ax in axs[1]:
    ax.set_xlabel("Learning rate")
for ax in axs[:, 0]:
    ax.set_ylabel("Validation macro F1 (%)")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C1, ms=3, label="Label smoothing 0"),
                    Line2D([], [], marker="o", ls="", color=C2, ms=3, label="Label smoothing 0.1"),
                    Line2D([], [], marker="o", ls="", mfc="none", mec=TXT2, ms=3, label="Pruned trial")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))
save(fig, "figS1_hpo")

hist = []
for f in glob.glob(str(D / "*/*/training/*/seed_*/history.csv")):
    p = Path(f)
    if "ablation" in f:
        continue
    h = pd.read_csv(f); h["task"], h["source"], h["model"], h["seed"] = p.parts[-6], p.parts[-5], p.parts[-3], p.parts[-2]
    hist.append(h)
hist = pd.concat(hist)
print(hist.columns.tolist())
lc = [c for c in hist.columns if "loss" in c]
fig, axs = plt.subplots(2, 4, figsize=(WIDE, 85 * MM), sharex=True, sharey=True)
fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.13, wspace=0.12, hspace=0.32)
for ax, (m, (nm, fam)) in zip(axs.flat, MODELS.items()):
    g = hist[hist.model == m]
    for (key), gg in g.groupby(["task", "source", "seed"]):
        ax.plot(gg.epoch, gg.train_loss, color=C1, lw=0.3, alpha=0.25)
        ax.plot(gg.epoch, gg.val_loss, color=C2, lw=0.3, alpha=0.25)
    cnt = g.groupby("epoch").size()
    mt = g.groupby("epoch")[["train_loss", "val_loss"]].median()[cnt >= cnt.max() / 2]
    ax.plot(mt.index, mt.train_loss, color=C1, lw=1.2); ax.plot(mt.index, mt.val_loss, color=C2, lw=1.2)
    ax.set_title(nm, fontsize=7.5); ax.set_ylim(0, 2)
for ax in axs[1]:
    ax.set_xlabel("Epoch")
for ax in axs[:, 0]:
    ax.set_ylabel("Loss")
fig.legend(handles=[Line2D([], [], color=C1, lw=1.2, label="Training loss"), Line2D([], [], color=C2, lw=1.2, label="Validation loss")],
           loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995))
save(fig, "figS2_curves")

json.dump(new, open(OUT / "facts2.json", "w"), indent=1)
print(json.dumps(new, indent=1)[:3000])

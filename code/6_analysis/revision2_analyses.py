# -*- coding: utf-8 -*-
"""Second-round revision analyses (AgriEngineering, agriengineering-4751314).

Descriptive statistics with a crossed bootstrap over seeds and image groups (and architectures
for averaged differences), recomputed from the released per-image predictions:

  1  Validation as a predictor of target F1 (Kendall tau-b, within-architecture Spearman rho)
     and tie-aware cost of validation-based selection          -> validation_predictiveness_v2.csv, Figure 6
  2  Mean ranks of the architectures, Kendall's W               -> architecture_ranks_v2.csv, Figure 8
  3  Training-length ablation (Table 7)                         -> table7_training_length_v2.csv
  4  Matched background control and background-free test images -> background_matched_v2.csv, Figure 10

Usage (from the repository root, after unzipping archives/runs_*.zip):
    MANGO_RUNS=work/runs MANGO_RUNS_BG=work/runs_background_control python code/6_analysis/revision2_analyses.py
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
R = Path(os.environ.get("MANGO_RUNS", REPO / "work" / "runs"))
RB = Path(os.environ.get("MANGO_RUNS_BG", REPO / "work" / "runs_background_control"))
DATA = REPO / "data"
OUT = Path(os.environ.get("MANGO_OUT", REPO / "work" / "out")) / "revision2"; OUT.mkdir(parents=True, exist_ok=True)
B = 2000; rng = np.random.default_rng(20261215)
CL = {"T5": ["healthy", "anthracnose", "stem_end_rot", "scab", "bacterial_canker"],
      "T3A": ["healthy", "anthracnose", "stem_end_rot"], "T3B": ["healthy", "anthracnose", "scab"]}
TASK_SRC = {"T5": ["Amrapali", "MangoDHDS"], "T3A": ["Amrapali", "MangoDHDS", "SenMango", "SenMango_bg"],
            "T3B": ["Amrapali", "MangoDHDS", "MangoFruitBD"]}
ARCH = ["resnet50", "densenet121", "xception", "efficientnet_b0", "convnext_tiny", "maxvit_tiny", "swin_tiny", "vit_base"]
NAME = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "xception": "Xception", "efficientnet_b0": "EfficientNet-B0",
        "convnext_tiny": "ConvNeXt-T", "maxvit_tiny": "MaxViT-T", "swin_tiny": "Swin-T", "vit_base": "ViT-B/16"}
SEEDS = [42, 1234, 2025, 7, 31415]

# ---------------------------------------------------------------- image groups and bootstrap weights
P = pd.read_csv(DATA / "particiones_v2.csv"); f2g = dict(zip(P.archivo_512, P.grupo_fruto))
UNIV = {"Amrapali": "AM", "MangoDHDS": "DH", "MangoFruitBD": "FB", "SenMango": "SM", "SenMango_bg": "NB"}
GU = {u: sorted(set(P[P.dataset.map(UNIV) == u].grupo_fruto)) for u in set(UNIV.values())}
GIX = {u: {g: i for i, g in enumerate(v)} for u, v in GU.items()}


def draw_counts(G):
    idx = rng.integers(0, G, (B, G)); C = np.zeros((B, G), np.float32)
    for b in range(B): C[b] = np.bincount(idx[b], minlength=G)
    return C


GW = {u: draw_counts(len(v)) for u, v in GU.items()}


def img_w(ds, files):
    u = UNIV[ds]; ix = np.array([GIX[u][f2g[f]] for f in files]); return GW[u][:, ix]


def wf1(Wt, y, p, K):
    """Macro F1 over the classes present, with image weights (rows of Wt)."""
    Y = np.eye(K, dtype=np.float32)[y]; Pm = np.eye(K, dtype=np.float32)[p]
    TP = Wt @ (Y * Pm); T = Wt @ Y; Pc = Wt @ Pm
    prec = np.divide(TP, Pc, out=np.zeros_like(TP), where=Pc > 0); rec = np.divide(TP, T, out=np.zeros_like(TP), where=T > 0)
    s = prec + rec; f = np.divide(2 * prec * rec, s, out=np.zeros_like(TP), where=s > 0); pres = T > 0
    return (f * pres).sum(1) / pres.sum(1)


def run_f1(csvp, ds, task):
    d = pd.read_csv(csvp); L = CL[task]; y = d.true.map(L.index).values; p = d.predicted.map(L.index).values
    one = np.ones((1, len(d)), np.float32)
    return wf1(one, y, p, len(L))[0], wf1(img_w(ds, d.file), y, p, len(L))


SD = {(t, s): rng.integers(0, 5, (B, 8, 5)) for t in TASK_SRC for s in TASK_SRC[t]}  # seed draws per source
val, Ft, Fs = {}, {}, {}
for t in TASK_SRC:
    for s in TASK_SRC[t]:
        v = np.zeros(40); te = np.zeros(40); teb = np.zeros((B, 40)); tg, tgb = {}, {}
        for ai, a in enumerate(ARCH):
            for si, sd in enumerate(SEEDS):
                r = ai * 5 + si; base = R / t / s / "training" / a / f"seed_{sd}"
                v[r] = json.load(open(base / "metrics.json"))["validation_metrics"]["f1_macro"]
                te[r], teb[:, r] = run_f1(base / "test_predictions.csv", s, t)
                for g in TASK_SRC[t]:
                    fp = base / f"target_{g}_predictions.csv"
                    if g == s or not fp.exists(): continue
                    x, xb = run_f1(fp, g, t); tg.setdefault(g, np.zeros(40))[r] = x; tgb.setdefault(g, np.zeros((B, 40)))[:, r] = xb
        val[(t, s)] = v; Fs[(t, s)] = (te, teb)
        for g in tg: Ft[(t, s, g)] = (tg[g], tgb[g])
q = lambda a: np.nanpercentile(a, [2.5, 97.5])


def sel_cost(vm, am):
    best = vm >= vm.max() - 1e-9
    return am.max() - am[best].mean(), am.max() - am[best].min(), am.max() - am[best].max(), best


# ---------------------------------------------------------------- 1 validation as a predictor
rows = []
for (t, s, g), (fpt, fb) in Ft.items():
    v = val[(t, s)]; vm = v.reshape(8, 5).mean(1); am = fpt.reshape(8, 5).mean(1)
    c, cw, cb, best = sel_cost(vm, am); tb, rb, cbb = [], [], []
    for b in range(B):
        idx = (np.arange(8)[:, None] * 5 + SD[(t, s)][b]).ravel()
        vmb = v[idx].reshape(8, 5).mean(1); amb = fb[b, idx].reshape(8, 5).mean(1)
        tb.append(stats.kendalltau(vmb, amb).statistic)
        rb.append(stats.spearmanr(v[idx] - np.repeat(vmb, 5), fb[b, idx] - np.repeat(amb, 5)).statistic)
        cbb.append(sel_cost(vmb, amb)[0])
    rows.append(dict(task=t, source=s, target=g, tau=stats.kendalltau(vm, am).statistic, tau_lo=q(tb)[0], tau_hi=q(tb)[1],
                     rho=stats.spearmanr(v - np.repeat(vm, 5), fpt - np.repeat(am, 5)).statistic, rho_lo=q(rb)[0], rho_hi=q(rb)[1],
                     n_tied_best_val=int(best.sum()), tied=";".join(NAME[ARCH[i]] for i in np.where(best)[0]),
                     best_target=NAME[ARCH[int(am.argmax())]], f1_best_target=am.max() * 100, cost_expected=c * 100,
                     cost_best=cb * 100, cost_worst=cw * 100, cost_lo=q(cbb)[0] * 100, cost_hi=q(cbb)[1] * 100,
                     val_sat=(v >= 0.999).mean()))
vp = pd.DataFrame(rows); vp.to_csv(OUT / "validation_predictiveness_v2.csv", index=False)

# ---------------------------------------------------------------- 2 ranks and Kendall's W
def kendall_w(M):
    n, k = M.shape; return stats.friedmanchisquare(*M.T).statistic / (n * (k - 1))


def ranks(M): return np.vstack([stats.rankdata(-r) for r in M])


pairs, combos = list(Ft), list(Fs)
Mc = np.array([Ft[p][0].reshape(8, 5).mean(1) for p in pairs]); Mi = np.array([Fs[c][0].reshape(8, 5).mean(1) for c in combos])
bc = np.zeros((B, 8)); bi = np.zeros((B, 8)); Wcb = np.zeros(B); Wib = np.zeros(B); taub = np.zeros(B)
for b in range(B):
    Mcb = np.array([Ft[p][1][b, (np.arange(8)[:, None] * 5 + SD[p[:2]][b]).ravel()].reshape(8, 5).mean(1) for p in pairs])
    Mib = np.array([Fs[c][1][b, (np.arange(8)[:, None] * 5 + SD[c][b]).ravel()].reshape(8, 5).mean(1) for c in combos])
    bc[b] = ranks(Mcb).mean(0); bi[b] = ranks(Mib).mean(0); Wcb[b] = kendall_w(Mcb); Wib[b] = kendall_w(Mib)
    taub[b] = stats.kendalltau(bi[b], bc[b]).statistic
rk = pd.DataFrame({"arch": [NAME[a] for a in ARCH], "rank_in": ranks(Mi).mean(0), "in_lo": np.percentile(bi, 2.5, 0),
                   "in_hi": np.percentile(bi, 97.5, 0), "rank_cross": ranks(Mc).mean(0), "cross_lo": np.percentile(bc, 2.5, 0),
                   "cross_hi": np.percentile(bc, 97.5, 0), "p_worst_cross": (bc == bc.max(1, keepdims=True)).mean(0)})
rk.to_csv(OUT / "architecture_ranks_v2.csv", index=False)
summary = {"W_cross": [kendall_w(Mc), *q(Wcb)], "W_in": [kendall_w(Mi), *q(Wib)],
           "tau_in_vs_cross": [stats.kendalltau(rk.rank_in, rk.rank_cross).statistic, *q(taub)]}
json.dump(summary, open(OUT / "ranks_summary_v2.json", "w"), indent=1)


# ---------------------------------------------------------------- 3, 4 paired differences
def boot_diff(Dp, Db):
    nb = Dp.size // 5; out = np.zeros(B)
    for b in range(B):
        ab = rng.integers(0, nb, nb); sb = rng.integers(0, 5, (nb, 5)); out[b] = Db[b, (ab[:, None] * 5 + sb).ravel()].mean()
    return Dp.mean(), *np.percentile(out, [2.5, 97.5])


rows = []
for lab, kind, ds in [("MangoDHDS (in-source test)", "test", "MangoDHDS")] + [(g, "target", g) for g in ["Amrapali", "MangoFruitBD", "SenMango", "SenMango_bg"]]:
    a15 = np.zeros(40); a30 = np.zeros(40); b15 = np.zeros((B, 40)); b30 = np.zeros((B, 40))
    for ai, a in enumerate(ARCH):
        for si, sd in enumerate(SEEDS):
            r = ai * 5 + si; fn = "test_predictions.csv" if kind == "test" else f"target_{ds}_predictions.csv"
            a15[r], b15[:, r] = run_f1(R / "T5/MangoDHDS/training" / a / f"seed_{sd}" / fn, ds, "T5")
            a30[r], b30[:, r] = run_f1(R / "T5/MangoDHDS/ablation_30_epochs" / a / f"seed_{sd}" / fn, ds, "T5")
    d, lo, hi = boot_diff(a30 - a15, b30 - b15)
    rows.append(dict(set=lab, f1_15=a15.mean() * 100, f1_30=a30.mean() * 100, delta=d * 100, ci_lo=lo * 100, ci_hi=hi * 100,
                     runs_improved=int((a30 > a15).sum())))
pd.DataFrame(rows).to_csv(OUT / "table7_training_length_v2.csv", index=False)

rows, PM = [], {}
for g in ["Amrapali", "MangoDHDS"]:
    o = np.zeros(40); n = np.zeros(40); ob = np.zeros((B, 40)); nb_ = np.zeros((B, 40))
    for ai, a in enumerate(ARCH):
        for si, sd in enumerate(SEEDS):
            r = ai * 5 + si
            o[r], ob[:, r] = run_f1(RB / "T3A/SenMango/training" / a / f"seed_{sd}" / f"target_{g}_predictions.csv", g, "T3A")
            n[r], nb_[:, r] = run_f1(RB / "T3A/SenMango_bg/training" / a / f"seed_{sd}" / f"target_{g}_predictions.csv", g, "T3A")
    d, lo, hi = boot_diff(n - o, nb_ - ob); PM[g] = (o.reshape(8, 5).mean(1) * 100, n.reshape(8, 5).mean(1) * 100)
    rows.append(dict(comparison=f"training background, target {g}", with_bg=o.mean() * 100, without_bg=n.mean() * 100,
                     delta=d * 100, ci_lo=lo * 100, ci_hi=hi * 100))
Dp = np.concatenate([Ft[("T3A", s, "SenMango")][0] - Ft[("T3A", s, "SenMango_bg")][0] for s in ["Amrapali", "MangoDHDS"]])
Db = np.concatenate([Ft[("T3A", s, "SenMango")][1] - Ft[("T3A", s, "SenMango_bg")][1] for s in ["Amrapali", "MangoDHDS"]], 1)
d, lo, hi = boot_diff(Dp, Db)
rows.append(dict(comparison="test images with vs without background (80 evaluations)", delta=d * 100, ci_lo=lo * 100, ci_hi=hi * 100))
BG = pd.DataFrame(rows); BG.to_csv(OUT / "background_matched_v2.csv", index=False)

# ---------------------------------------------------------------- figures 6, 8 and 10
MM = 1 / 25.4; W_ = 170 * MM; C1, C2, C3, TXT2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#404040", "#d9d9d9"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
AB = {"Amrapali": "AM", "MangoDHDS": "DH", "MangoFruitBD": "FB", "SenMango": "SM", "SenMango_bg": "SM-NB"}
order = np.argsort(vp.tau.values, kind="stable"); y = np.arange(len(vp)); lab = [f"{t} {AB[s]}→{AB[g]}" for t, s, g in zip(vp.task, vp.source, vp.target)]
fig, axs = plt.subplots(1, 2, figsize=(W_, 96 * MM), sharey=True); fig.subplots_adjust(wspace=0.08)
ax = axs[0]; ax.axvline(0, color=TXT2, lw=0.6)
for k, i in enumerate(order):
    r = vp.iloc[i]
    ax.errorbar(r.tau, k + 0.17, xerr=[[r.tau - r.tau_lo], [r.tau_hi - r.tau]], fmt="o", ms=3.5, color=C1, elinewidth=0.8)
    ax.errorbar(r.rho, k - 0.17, xerr=[[r.rho - r.rho_lo], [r.rho_hi - r.rho]], fmt="s", ms=3, color=C2, elinewidth=0.8)
ax.set_yticks(y, [lab[i] for i in order]); ax.set_xlim(-1, 1); ax.set_xlabel("Correlation of validation F1 with target F1")
ax = axs[1]; ax.barh(y, vp.cost_expected.values[order], color=C1, height=0.55)
for k, i in enumerate(order):
    r = vp.iloc[i]
    if r.cost_expected < 1e-9: ax.plot(0.25, k, "o", ms=3, color=C1); ax.text(1.0, k, "same architecture", va="center", fontsize=7, color=TXT2)
    if r.n_tied_best_val > 1:
        ax.plot([r.cost_best, r.cost_worst], [k, k], color=TXT2, lw=0.9)
        ax.text(max(r.cost_worst, r.cost_expected) + 0.8, k, f"{int(r.n_tied_best_val)} tied", va="center", fontsize=7, color=TXT2)
ax.set_xlim(0, 38); ax.set_xlabel("Target F1 lost by validation-based selection (points)")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=C1, label="Between architectures (Kendall τ)"),
                    Line2D([], [], marker="s", ls="", color=C2, label="Within architectures (Spearman ρ)")], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
fig.savefig(OUT / "fig6_validation_v2.png", dpi=600, bbox_inches="tight"); plt.close(fig)
FAM = {"ResNet-50": C1, "DenseNet-121": C1, "Xception": C1, "EfficientNet-B0": C1, "ConvNeXt-T": C1, "MaxViT-T": C2, "Swin-T": C3, "ViT-B/16": C3}
rk = rk.sort_values("rank_cross").reset_index(drop=True)
fig, axs = plt.subplots(1, 2, figsize=(W_, 62 * MM), sharey=True); fig.subplots_adjust(wspace=0.08)
for ax, (col, lo, hi, title) in zip(axs, [("rank_in", "in_lo", "in_hi", "In-source test splits (9 combinations)"), ("rank_cross", "cross_lo", "cross_hi", "Other datasets (18 pairs)")]):
    for k, r in rk.iterrows():
        ax.errorbar(r[col], k, xerr=[[r[col] - r[lo]], [r[hi] - r[col]]], fmt="o", ms=4, color=FAM[r.arch], elinewidth=1)
        ax.text(r[hi] + 0.12, k, f"{r[col]:.2f}", va="center", fontsize=7, color=TXT2)
    ax.set_xlim(1, 8.6); ax.set_xticks(range(1, 9)); ax.set_xlabel("Mean rank (1 = best)"); ax.set_title(title, fontsize=8, loc="left")
axs[0].set_yticks(range(len(rk)), rk.arch); axs[0].invert_yaxis()
fig.savefig(OUT / "fig8_ranks_v2.png", dpi=600, bbox_inches="tight"); plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(W_, 62 * MM), sharey=True); fig.subplots_adjust(left=0.13, right=0.98, top=0.88, bottom=0.2, wspace=0.08)
for k, (ax, g) in enumerate(zip(axs, ["Amrapali", "MangoDHDS"])):
    o, n = PM[g]; r = BG.iloc[k]
    for i in range(8):
        ax.plot([o[i], n[i]], [i, i], color=GRID, lw=1.6); ax.plot(o[i], i, "o", color=C1, ms=4.5); ax.plot(n[i], i, "o", color=C2, ms=4.5)
    ax.set_yticks(range(8), [NAME[a] for a in ARCH]); ax.set_xlim(0, 80)
    ax.set_xlabel(f"Macro F1-score on {g} (%)\n({'ab'[k]}) Δ = {r.delta:+.1f} points (95% CI {r.ci_lo:.1f} to {r.ci_hi:.1f})")
axs[0].invert_yaxis()
fig.savefig(OUT / "fig10_background_matched_v2.png", dpi=600); plt.close(fig)
print("written to", OUT)

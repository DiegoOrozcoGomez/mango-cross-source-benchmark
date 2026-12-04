import pandas as pd, numpy as np, json, sys, os
from scipy import stats
G = sys.argv[1]
d = pd.read_csv(G + "/foco_por_imagen.csv"); q = pd.read_csv(G + "/mascaras_calidad.csv")
d = d[d.file.isin(set(q[q.ok].file))].copy(); d["lift"] = d.cam_in_fruit - d.mask_area
runs = pd.read_csv(os.path.join(os.environ.get("MANGO_RUNS", "work/runs"), "all_runs_targets.csv"))
F = {}
F["files"] = int(d.file.nunique())
k = d.groupby("kind")[["mask_area", "cam_in_fruit", "peak_in_fruit"]].mean().round(3); F["by_kind"] = k.to_dict()
t = d.groupby(["model", "kind"]).agg(area=("mask_area", "mean"), phi=("cam_in_fruit", "mean"), lift=("lift", "mean"),
                                     peak=("peak_in_fruit", "mean")).unstack("kind")
t.to_csv(os.path.join(os.environ.get("MANGO_OUT", "work/out"), "table_gradcam.csv")); print(t.round(3))
i = d[d.kind == "in"]
F["amrapali_in_peak"] = i.groupby(i.source == "Amrapali").peak_in_fruit.mean().round(3).to_dict()
# relation with transfer: per run (pair, model, seed)
c = d[d.kind == "cross"].groupby(["task", "source", "target", "model", "seed"])[["lift", "peak_in_fruit"]].mean().reset_index()
c = c.merge(runs[["task", "source", "target", "model", "seed", "f1"]], on=["task", "source", "target", "model", "seed"])
F["n_cross_runs"] = len(c)
r = stats.spearmanr(c.lift, c.f1); F["rho_lift_f1"] = [round(r.correlation, 2), round(r.pvalue, 3)]
cc = c.copy(); g = ["task", "source", "target"]
cc["l"] = cc.lift - cc.groupby(g).lift.transform("mean"); cc["f"] = cc.f1 - cc.groupby(g).f1.transform("mean")
r = stats.spearmanr(cc.l, cc.f); F["rho_lift_f1_within_pair"] = [round(r.correlation, 2), round(r.pvalue, 3)]
il = i.groupby(["task", "source", "model", "seed"]).lift.mean().reset_index()
cf = runs[runs.in_task].groupby(["task", "source", "model", "seed"]).f1.mean().reset_index()
m = il.merge(cf, on=["task", "source", "model", "seed"])
m["l"] = m.lift - m.groupby(["task", "source"]).lift.transform("mean"); m["f"] = m.f1 - m.groupby(["task", "source"]).f1.transform("mean")
r = stats.spearmanr(m.l, m.f); F["rho_inlift_crossf1_within"] = [round(r.correlation, 2), round(r.pvalue, 3), len(m)]
cr = d[d.kind == "cross"]
F["cross_peak_by_correct"] = cr.groupby("correct").peak_in_fruit.mean().round(3).to_dict()
# key failure
x = d[(d.task == "T5") & (d.source == "MangoDHDS") & (d.target == "Amrapali") & (d.true == "anthracnose")]
F["canker_share"] = round((x.pred == "bacterial_canker").mean(), 3)
F["canker_peak"] = round(x[x.pred == "bacterial_canker"].peak_in_fruit.mean(), 3)
F["canker_lift_vs_correct"] = [round(x[x.pred == "bacterial_canker"].lift.mean(), 3), round(x[x.pred == "anthracnose"].lift.mean(), 3)]
# background
b = d[(d.task == "T3A") & d.source.isin(["SenMango", "SenMango_bg"]) & d.target.isin(["Amrapali", "MangoDHDS"])]
F["bg_lift"] = b.groupby(["target", "source"]).lift.mean().round(3).unstack().to_dict("index")
p = b.pivot_table(index=["target", "model", "seed", "file"], columns="source", values="lift").dropna()
F["bg_p"] = {tg: float(stats.wilcoxon(p.loc[tg].SenMango_bg, p.loc[tg].SenMango).pvalue) for tg in ["Amrapali", "MangoDHDS"]}
gm = b.groupby(["target", "model", "source"]).lift.mean().unstack(); gm["d"] = gm.SenMango_bg - gm.SenMango
F["bg_dlift_AM"] = gm.loc["Amrapali"].d.round(3).to_dict()
rr = runs[(runs.task == "T3A") & runs.source.isin(["SenMango", "SenMango_bg"]) & runs.target.isin(["Amrapali", "MangoDHDS"])]
f = rr.groupby(["target", "model", "source"]).f1.mean().unstack(); f["df1"] = f.SenMango_bg - f.SenMango
r = stats.spearmanr(f.df1, gm.d.loc[f.index]); F["bg_rho"] = [round(r.correlation, 2), round(r.pvalue, 2)]
print(json.dumps(F, indent=1))
json.dump(F, open(os.path.join(os.environ.get("MANGO_OUT", "work/out"), "facts_gradcam.json"), "w"), indent=1)

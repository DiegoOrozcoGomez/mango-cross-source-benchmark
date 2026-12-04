import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(sys.argv[1])
N = {"resnet50":"ResNet-50","densenet121":"DenseNet-121","xception":"Xception","efficientnet_b0":"EffNet-B0",
     "convnext_tiny":"ConvNeXt-T","maxvit_tiny":"MaxViT-T","swin_tiny":"Swin-T","vit_base":"ViT-B/16"}
TASK_SRC = {"T5":["Amrapali","MangoDHDS"],"T3A":["Amrapali","MangoDHDS","SenMango","SenMango_bg"],"T3B":["Amrapali","MangoDHDS","MangoFruitBD"]}
rows=[]
for f in sorted(R.glob("*/*/training/*/seed_*/cross_source_metrics.json")):
    task, src = f.parts[-6], f.parts[-5]
    c=json.load(open(f)); m=json.load(open(f.parent/"metrics.json"))
    for t,v in c["targets"].items():
        rows.append({"task":task,"source":src,"target":t,"model":c["model"],"seed":c["seed"],
                     "val":m["validation_metrics"]["f1_macro"],"test":m["test_metrics"]["f1_macro"],
                     "f1":v["f1_macro_present_classes"],"ece":v["ece"],"in_task":t in TASK_SRC[task],
                     "test_ece":m["test_metrics"]["ece"]})
df=pd.DataFrame(rows); df.to_csv(R/"all_runs_targets.csv",index=False)
# 1. pair table: mean over models & seeds
print("=== Mean macro F1 (%) over 8 models x 5 seeds: in-source test vs each in-task target")
pt=df[df.in_task].groupby(["task","source","target"]).agg(test=("test","mean"),f1=("f1","mean"),f1_min=("f1","min"),f1_max=("f1","max"),
      ece_src=("test_ece","mean"),ece_tgt=("ece","mean")).mul(100).round(1)
pt[["ece_src","ece_tgt"]]=pt[["ece_src","ece_tgt"]]/100
print(pt.to_string())
# 2. validation predictiveness per pair
print("\n=== Does in-source validation predict target F1?  (per task/source/target; 40 runs)")
out=[]
for (t,s,g),d in df[df.in_task].groupby(["task","source","target"]):
    mm=d.groupby("model")[["val","test","f1"]].mean()
    kt=stats.kendalltau(mm.val,mm.f1); kt2=stats.kendalltau(mm.test,mm.f1)
    dc=d.assign(v=d.val-d.groupby("model").val.transform("mean"),y=d.f1-d.groupby("model").f1.transform("mean"))
    rw=stats.spearmanr(dc.v,dc.y)
    piv=d.pivot(index="seed",columns="model",values="f1"); fr=stats.friedmanchisquare(*[piv[c] for c in piv])
    best_val=mm.val.idxmax(); best_tgt=mm.f1.idxmax()
    out.append({"task":t,"source":s,"target":g,"val_sat":round((d.val>=0.999).mean(),2),
                "tau_val":round(kt.statistic,2),"p_tau":round(kt.pvalue,3),"tau_test":round(kt2.statistic,2),
                "rho_within":round(rw.statistic,2),"p_within":round(rw.pvalue,3),"friedman_p":round(fr.pvalue,4),
                "best_by_val":N[best_val],"f1_best_by_val":round(mm.f1[best_val]*100,1),
                "best_on_target":N[best_tgt],"f1_best_target":round(mm.f1[best_tgt]*100,1),
                "spread_models":round((mm.f1.max()-mm.f1.min())*100,1)})
o=pd.DataFrame(out); print(o.to_string(index=False)); o.to_csv(R/"validation_predictiveness.csv",index=False)
print("\nPooled: tau_val median",o.tau_val.median(),"| significant (p<.05):",(o.p_tau<.05).sum(),"of",len(o),
      "| within-model rho median",o.rho_within.median(),"sig:",(o.p_within<.05).sum())
# 3. per model mean target F1 across all in-task pairs (rank)
print("\n=== Mean rank of each architecture on target F1 across all in-task pairs (1 = best)")
r=(df[df.in_task].groupby(["task","source","target","model"]).f1.mean().groupby(level=[0,1,2]).rank(ascending=False)
   .groupby(level=3).mean().sort_values())
print(r.rename(index=N).round(2).to_string())

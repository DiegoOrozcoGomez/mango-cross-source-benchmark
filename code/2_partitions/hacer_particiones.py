# Genera particiones 60/20/20 agrupadas por fruto y estratificadas por clase, por fuente.
import pandas as pd, numpy as np, sys
from sklearn.model_selection import StratifiedGroupKFold
man, pares, salida = sys.argv[1], sys.argv[2], sys.argv[3]
SEM, TH_GRUPO, TH_PURGA = 42, 0.95, 0.92
m = pd.read_csv(man); p = pd.read_csv(pares)
n = len(m); ds = m.dataset.values; keep = m.mantener.values == 1

# 1. grupos de "mismo fruto": DINOv2 >= 0.95 dentro de la misma fuente (enlace simple)
par = list(range(n))
def r(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
for a, b, ph, di in p[["id_a", "id_b", "phash", "dino"]].itertuples(index=False):
    if ds[a] == ds[b] and keep[a] and keep[b] and di >= TH_GRUPO:
        ra, rb = r(a), r(b)
        if ra != rb: par[ra] = rb
m["grupo_fruto"] = [r(k) for k in range(n)]
k = m[keep].copy()

# 2. 5 pliegues agrupados y estratificados por fuente: 0 = test, 1 = val, resto = train
k["split"] = ""
for d, sub in k.groupby("dataset"):
    maj = sub.groupby("grupo_fruto").clase.agg(lambda s: s.mode()[0])
    y = sub.grupo_fruto.map(maj)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEM)
    for f, (_, te) in enumerate(sgkf.split(sub, y, sub.grupo_fruto)):
        k.loc[sub.index[te], "split"] = "test" if f == 0 else ("val" if f == 1 else "train")

# 3. purga: val/test con un vecino DINOv2 >= 0.92 en train (o test con vecino en val) de la misma fuente
sp = dict(zip(k.id, k.split)); purg = set()
for a, b, ph, di in p[["id_a", "id_b", "phash", "dino"]].itertuples(index=False):
    if di < TH_PURGA or a not in sp or b not in sp or ds[a] != ds[b]: continue
    for x, y_ in ((a, b), (b, a)):
        if (sp[x] in ("val", "test") and sp[y_] == "train") or (sp[x] == "test" and sp[y_] == "val"):
            purg.add(x)
k["purgado"] = k.id.isin(purg).astype(int)

# 4. tareas
TAREAS = {
    "T3A": (["healthy", "anthracnose", "stem_end_rot"], ["Amrapali", "MangoDHDS", "SenMango", "SenMango_bg"]),
    "T3B": (["healthy", "anthracnose", "scab"], ["Amrapali", "MangoDHDS", "MangoFruitBD"]),
    "T5":  (["healthy", "anthracnose", "stem_end_rot", "scab", "bacterial_canker"], ["Amrapali", "MangoDHDS"]),
}
for t, (cls, srcs) in TAREAS.items():
    k[t] = (k.clase.isin(cls) & k.dataset.isin(srcs)).astype(int)
cols = ["id", "archivo_512", "dataset", "clase", "split", "purgado", "grupo_fruto", "T3A", "T3B", "T5", "split_oficial"]
k[cols].to_csv(salida, index=False)

ev = k[k.purgado == 0]
for t, (cls, srcs) in TAREAS.items():
    s = ev[ev[t] == 1]
    print(f"\n=== {t}: {cls}")
    print(s.pivot_table(index=["dataset", "clase"], columns="split", values="id", aggfunc="size", fill_value=0)[["train", "val", "test"]].to_string())
print("\npurgados por fuente/split:"); print(k[k.purgado == 1].groupby(["dataset", "split"]).size().to_string())
print("\nfrutos (grupos) por fuente:", k.groupby("dataset").grupo_fruto.nunique().to_dict())

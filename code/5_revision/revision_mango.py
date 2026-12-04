# -*- coding: utf-8 -*-
"""
Mango cross-source benchmark - experiments requested in the review
(AgriEngineering, agriengineering-4751314).

Stages (run in this order by "all"; each one resumes if interrupted):

  sample     Blind check of the near-duplicate thresholds (Reviewers 2 and 3):
             120 image pairs sampled in six similarity bands around the
             thresholds, shown side by side without their scores.
             -> revision\\pares_umbral\\hoja_XX.png  and  revision\\pares_umbral\\pares_umbral.xlsx
             (fill in the column "misma_foto" with S / N; the scores are kept
             in a separate file, pares_umbral_clave.csv, so the labelling is blind)

  match      Pairs every SenMango-NB image with its original SenMango photograph
             by comparing pixels inside the fruit (the file numbers of the two
             versions differ).                                    -> datos\\pares_senmango_pixeles.csv

  partitions particiones_v2.csv: MangoFruitBD regrouped so that all crops of one
             photograph fall in the same subset (Reviewer 3); every other dataset
             keeps exactly its v1 partition.
             particiones_fondo_pareado.csv: SenMango and SenMango-NB restricted to
             the photographs retained in both versions, with identical groups and
             splits (background control, Reviewer 3).

  train      T3B with MangoFruitBD as source on particiones_v2.csv
             (new search of 12 trials per model + 5 seeds)    -> resultados_rev\\T3B\\MangoFruitBD
             T3A with matched SenMango and SenMango-NB as sources
             (new search per model and source + 5 seeds)      -> resultados_fondo_pareado\\T3A\\...

  gradcam    Grad-CAM focus on the fruit for the new models (all seeds) and the
             qualitative background figure with the matched models.

  pack       revision_resultados.zip with everything needed for the article
             (no weights).

  all        match, partitions, train, gradcam, pack   (the "sample" stage is separate)
  status     progress of each stage

Place this file in codigo\\ next to train.py, train_mango.py and gradcam_mango.py.

Usage (Anaconda Prompt):
    conda activate cnn_transformer
    cd C:\\proyectos\\fruit_classifier
    python codigo\\revision_mango.py sample
    python codigo\\revision_mango.py all
    python codigo\\revision_mango.py status
If it stops, run the same command again: finished parts are not repeated.
"""
import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent                 # C:\proyectos\fruit_classifier
DATA = REPO / "datos"
IMAGES = DATA / "mango_512"
SPLITS_V1 = DATA / "particiones_v1.csv"
SPLITS_V2 = DATA / "particiones_v2.csv"
SPLITS_BG = DATA / "particiones_fondo_pareado.csv"
PAIRS_PIX = DATA / "pares_senmango_pixeles.csv"
RES_ORIG = REPO / "resultados"
RES_REV = REPO / "resultados_rev"
RES_BG = REPO / "resultados_fondo_pareado"
REV = REPO / "revision"

SEED, TH_GROUP, TH_PURGE = 42, 0.95, 0.92          # same values as particiones_v1
MATCH_MIN, MATCH_MARGIN = 0.90, 0.05               # pixel correlation of a valid SenMango pair


def find(name):
    for d in (DATA, REPO, REPO / "resultados_v4", REPO / "auditoria", Path(r"E:\fruit_dataset\resultados_v4")):
        if (d / name).exists():
            return d / name
    hits = list(REPO.rglob(name))
    if hits:
        return hits[0]
    raise SystemExit(f"ERROR: {name} not found under {REPO}. Copy it to {DATA} and run again.")


def log(msg):
    print(msg, flush=True)


# ============================================================================ sample
BANDS = [  # name, condition on (phash, dino), counted as copy by the audit rule?
    ("A1", lambda p: (p.phash <= 4) & (p.dino >= 0.95), True),
    ("A2", lambda p: (p.phash <= 4) & (p.dino >= 0.90) & (p.dino < 0.95), True),
    ("A3", lambda p: p.phash.between(5, 16) & (p.dino >= 0.95), True),
    ("R1", lambda p: (p.phash <= 4) & (p.dino < 0.90), False),
    ("R2", lambda p: p.phash.between(17, 24) & (p.dino >= 0.95), False),
    ("R3", lambda p: p.phash.between(5, 12) & (p.dino >= 0.92) & (p.dino < 0.95), False),
]


def stage_sample(n_per_band=20):
    out = REV / "pares_umbral"
    if (out / "pares_umbral.xlsx").exists():
        log(f"  already done: {out / 'pares_umbral.xlsx'}")
        return
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(find("pares_v4.csv"))
    sen = p.ds_a.str.startswith("SenMango") & p.ds_b.str.startswith("SenMango") & (p.ds_a != p.ds_b)
    p = p[~sen & (p.ds_a == p.ds_b)]
    rng = np.random.default_rng(SEED)
    rows = []
    for name, cond, copy in BANDS:
        sub = p[cond(p)]
        take = sub.iloc[rng.choice(len(sub), min(n_per_band, len(sub)), replace=False)] if len(sub) else sub
        for r in take.itertuples(index=False):
            rows.append(dict(band=name, rule_copy=copy, available=len(sub), id_a=r.id_a, id_b=r.id_b,
                             phash=r.phash, dino=r.dino, dataset=r.ds_a, class_a=r.clase_a, class_b=r.clase_b,
                             file_a=r.archivo_a, file_b=r.archivo_b))
    k = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    k.insert(0, "par", np.arange(1, len(k) + 1))
    k.to_csv(out / "pares_umbral_clave.csv", index=False)          # scores: NOT for the labeller
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    per = 10
    for s in range(0, len(k), per):
        part = k.iloc[s:s + per]
        fig, axs = plt.subplots(per, 2, figsize=(7, 3.3 * per))
        for i in range(per):
            for j in range(2):
                axs[i, j].axis("off")
            if i >= len(part):
                continue
            r = part.iloc[i]
            for j, f in enumerate((r.file_a, r.file_b)):
                axs[i, j].imshow(Image.open(IMAGES / f).convert("RGB"))
            axs[i, 0].set_title(f"Par {r.par}", loc="left", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out / f"hoja_{s // per + 1:02d}.png", dpi=70)
        plt.close(fig)
    sheet = k[["par"]].assign(misma_foto="", comentario="")
    with pd.ExcelWriter(out / "pares_umbral.xlsx") as w:
        sheet.to_excel(w, index=False, sheet_name="pares")
        pd.DataFrame({"Instrucciones": [
            "Abra las hojas hoja_01.png, hoja_02.png, ... Cada fila muestra un par numerado.",
            "En la columna misma_foto escriba S si las dos imágenes son la MISMA fotografía (aunque esté",
            "rotada, reflejada, recortada, reescalada o con otro brillo), N si son fotografías distintas",
            "(aunque sea el mismo fruto fotografiado otra vez) y ? si no puede decidir.",
            "No hace falta abrir el archivo pares_umbral_clave.csv."]}).to_excel(w, index=False,
                                                                                   sheet_name="instrucciones")
    log(f"  {len(k)} pairs in {(len(k) + per - 1) // per} sheets -> {out}")
    log("  Fill in pares_umbral.xlsx and send it together with the results.")


# ============================================================================ match
def fg_mask(a):
    """Foreground of a background-removed image: pixels far from the border colour."""
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).astype(np.float32)
    bg = np.median(border, axis=0)
    return np.linalg.norm(a.astype(np.float32) - bg, axis=2) > 30


def small(path, size=96):
    return np.asarray(Image.open(IMAGES / path).convert("RGB").resize((size, size), Image.BILINEAR))


def dihedral(a):
    out = []
    for flip in (False, True):
        b = a[:, ::-1] if flip else a
        for k in range(4):
            out.append(np.rot90(b, k))
    return out


def stage_match():
    if PAIRS_PIX.exists():
        log(f"  already done: {PAIRS_PIX}")
        return
    m = pd.read_csv(find("manifiesto_limpio_v2.csv"))
    rows = []
    t0 = time.time()
    for cls in sorted(m[m.dataset == "SenMango_bg"].clase.unique()):
        orig = m[(m.dataset == "SenMango") & (m.clase == cls)]
        bg = m[(m.dataset == "SenMango_bg") & (m.clase == cls)]
        O = []                                                      # (n_orig * 8, 96*96) grey
        for f in orig.archivo_512:
            g = small(f).mean(2)
            O += [x.ravel() for x in dihedral(g)]
        O = np.asarray(O, np.float32)
        for r in bg.itertuples(index=False):
            a = small(r.archivo_512)
            msk = fg_mask(a).ravel()
            if msk.sum() < 200:
                rows.append(dict(id_bg=r.id, id_orig=-1, corr=np.nan, second=np.nan, clase=cls, note="empty_mask"))
                continue
            g = a.mean(2).ravel()[msk]
            g = (g - g.mean()) / (g.std() + 1e-6)
            X = O[:, msk]
            X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)
            c = (X @ g) / len(g)
            c = c.reshape(len(orig), 8).max(1)
            order = np.argsort(-c)
            best, sec = c[order[0]], (c[order[1]] if len(c) > 1 else np.nan)
            rows.append(dict(id_bg=r.id, id_orig=int(orig.id.iloc[order[0]]), corr=round(float(best), 4),
                             second=round(float(sec), 4), clase=cls, note=""))
        log(f"  {cls:<18} {len(bg)} images  ({time.time() - t0:.0f} s)")
    d = pd.DataFrame(rows)
    d["valid"] = (d["corr"] >= MATCH_MIN) & ((d["corr"] - d["second"]) >= MATCH_MARGIN)
    # one-to-one: if two NB images claim the same original, keep the better one
    d = d.sort_values("corr", ascending=False)
    d.loc[d.duplicated("id_orig") & (d.id_orig >= 0), "valid"] = False
    d.sort_values("id_bg").to_csv(PAIRS_PIX, index=False)
    log(f"  valid pairs: {int(d.valid.sum())} of {len(d)} SenMango-NB images  -> {PAIRS_PIX}")
    log(f"  correlation of the best match: median {d['corr'].median():.3f}, "
        f"below {MATCH_MIN}: {int((d['corr'] < MATCH_MIN).sum())}")


# ============================================================================ partitions
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def split_groups(sub, group_col, seed=SEED):
    from sklearn.model_selection import StratifiedGroupKFold
    maj = sub.groupby(group_col).clase.agg(lambda s: s.mode()[0])
    y = sub[group_col].map(maj)
    out = pd.Series("", index=sub.index)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgkf.split(sub, y, sub[group_col])):
        out.iloc[te] = "test" if f == 0 else ("val" if f == 1 else "train")
    return out


def purge(split, ds, pairs):
    """Validation/test images with a DINOv2 neighbour >= TH_PURGE in train (or test with one in validation)
    of the same dataset; split: {id: split}."""
    out = set()
    for a, b, di in pairs[["id_a", "id_b", "dino"]].itertuples(index=False):
        if di < TH_PURGE or a not in split or b not in split or ds[a] != ds[b]:
            continue
        for x, y in ((a, b), (b, a)):
            if (split[x] in ("val", "test") and split[y] == "train") or (split[x] == "test" and split[y] == "val"):
                out.add(x)
    return out


def counts(df, task):
    ev = df[(df[task] == 1) & (df.purgado == 0)]
    return ev.pivot_table(index=["dataset", "clase"], columns="split", values="id", aggfunc="size",
                          fill_value=0).reindex(columns=["train", "val", "test"])


def stage_partitions():
    if SPLITS_V2.exists() and SPLITS_BG.exists():
        log("  already done")
        return
    m = pd.read_csv(find("manifiesto_limpio_v2.csv"))
    pairs = pd.read_csv(find("pares_v4.csv"))
    v1 = pd.read_csv(SPLITS_V1)
    ds = m.dataset.values
    keep = m.mantener.values == 1
    # ---------------- v2: MangoFruitBD grouped by photograph AND by similarity
    fb = v1[v1.dataset == "MangoFruitBD"].copy()
    fb_ids = set(fb.id)
    uf = UF(len(m))
    for a, b, di in pairs[["id_a", "id_b", "dino"]].itertuples(index=False):
        if a in fb_ids and b in fb_ids and di >= TH_GROUP:
            uf.union(a, b)
    photo = m.set_index("id").ruta_origen.str.split("#").str[0]
    first = {}
    for i in fb.id:
        ph = photo[i]
        if ph in first:
            uf.union(i, first[ph])
        else:
            first[ph] = i
    fb["grupo_fruto"] = [uf.find(i) for i in fb.id]
    fb["split"] = split_groups(fb, "grupo_fruto").values
    sp = dict(zip(fb.id, fb.split))
    pur = purge(sp, ds, pairs)
    fb["purgado"] = fb.id.isin(pur).astype(int)
    v2 = pd.concat([v1[v1.dataset != "MangoFruitBD"], fb]).sort_values("id")
    v2.to_csv(SPLITS_V2, index=False)
    t = fb[(fb.T3B == 1) & (fb.purgado == 0)].assign(photo=lambda x: x.id.map(photo))
    leak = t.groupby("photo").split.nunique().gt(1).sum()
    log(f"  particiones_v2.csv: MangoFruitBD photographs in more than one subset (T3B, after purge): {leak}")
    log(counts(v2[v2.dataset == "MangoFruitBD"], "T3B").to_string())
    # ---------------- matched SenMango / SenMango-NB
    pp = pd.read_csv(PAIRS_PIX)
    pp = pp[pp.valid]
    pp = pp[pp.id_bg.isin(m.id[keep]) & pp.id_orig.isin(m.id[keep])]
    v1s = v1.set_index("id")
    pp = pp[pp.id_bg.isin(v1s.index) & pp.id_orig.isin(v1s.index)]
    ids = set(pp.id_bg) | set(pp.id_orig)
    uf = UF(len(m))
    for a, b, di in pairs[["id_a", "id_b", "dino"]].itertuples(index=False):
        if a in ids and b in ids and ds[a] == ds[b] and di >= TH_GROUP:
            uf.union(a, b)
    for o, b in zip(pp.id_orig, pp.id_bg):
        uf.union(int(o), int(b))
    orig = v1s.loc[pp.id_orig].reset_index()
    orig["grupo_fruto"] = [uf.find(i) for i in orig.id]
    orig["split"] = split_groups(orig, "grupo_fruto").values
    bgr = v1s.loc[pp.id_bg].reset_index()
    pair_of = dict(zip(pp.id_bg, pp.id_orig))
    sp_o = dict(zip(orig.id, orig.split))
    bgr["split"] = bgr.id.map(lambda i: sp_o[pair_of[i]])
    bgr["grupo_fruto"] = bgr.id.map(lambda i: uf.find(i))
    sp_all = {**sp_o, **dict(zip(bgr.id, bgr.split))}
    pur = purge(sp_all, ds, pairs)
    both = pur | {pair_of[i] for i in pur if i in pair_of} | {b for b, o in pair_of.items() if o in pur}
    for d_ in (orig, bgr):
        d_["purgado"] = d_.id.isin(both).astype(int)
    other = v1[v1.dataset.isin(["Amrapali", "MangoDHDS"])]
    bgm = pd.concat([other, orig, bgr]).sort_values("id")
    bgm.to_csv(SPLITS_BG, index=False)
    log(f"  particiones_fondo_pareado.csv: {len(pp)} matched photographs")
    log(counts(bgm[bgm.dataset.str.startswith("SenMango")], "T3A").to_string())


# ============================================================================ train
def run_experiments(splits, results, exps):
    import train_mango as tm
    T = tm.T
    tm.SPLITS_CSV = splits
    tm.RESULTS_DIR = results
    for task, source in exps:
        done = sum((results / task / source / "training" / m / f"seed_{s}" / "cross_source_metrics.json").exists()
                   for m in T.MODELS for s in T.SEEDS)
        if done == len(T.MODELS) * len(T.SEEDS):
            log(f"  {task} | {source}: already done ({done} runs)")
            continue
        log(f"\n######## {task} | source: {source}  ({splits.name} -> {results.name})")
        data, classes, summary = tm.configure(task, source)
        log(summary.to_string(index=False))
        missing = [f for s in data.values() for f in s[0] if not (tm.IMAGES_DIR / f).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} images not found in {tm.IMAGES_DIR}, e.g. {missing[0]}")
        try:
            T.main()
        finally:
            T.block_sleep(False)


def stage_train():
    import train_mango as tm
    tm.T.ABLATION_MODELS = []
    run_experiments(SPLITS_V2, RES_REV, [("T3B", "MangoFruitBD")])
    run_experiments(SPLITS_BG, RES_BG, [("T3A", "SenMango"), ("T3A", "SenMango_bg")])


# ============================================================================ gradcam
def stage_gradcam():
    import gradcam_mango as gm
    q = RES_ORIG / "gradcam" / "mascaras_calidad.csv"
    if not q.exists():
        raise SystemExit(f"ERROR: {q} not found (it was produced by gradcam_mango.py, part A).")
    for root, splits, task_src in ((RES_REV, SPLITS_V2, {"T3B": ["Amrapali", "MangoDHDS", "MangoFruitBD"]}),
                                   (RES_BG, SPLITS_BG, {"T3A": ["Amrapali", "MangoDHDS", "SenMango",
                                                                "SenMango_bg"]})):
        gm.RESULTS, gm.SPLITS, gm.TASK_SRC = root, splits, task_src
        gm.OUT = root / "gradcam"
        gm.OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy(q, gm.OUT / "mascaras_calidad.csv")
        log(f"\nGrad-CAM focus on the fruit: {root.name}")
        gm.part_b(gm.SEEDS)
    log("\nGrad-CAM background figure with the matched models")
    if not any((RES_BG / "gradcam").glob("gradcam_T3A_fondo_en_AM.png")):
        gm.background_panel(*gm.BACKGROUND_PANEL)


# ============================================================================ pack
def stage_pack():
    dest = REPO / "revision_resultados.zip"
    files = []
    for root in (RES_REV, RES_BG):
        files += [f for f in root.rglob("*") if f.is_file() and f.suffix != ".pt"
                  and "epochs" not in f.parts]
    for f in (SPLITS_V2, SPLITS_BG, PAIRS_PIX):
        if f.exists():
            files.append(f)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(REPO))
        for f in (REV / "pares_umbral").glob("*") if (REV / "pares_umbral").exists() else []:
            z.write(f, f.relative_to(REPO))
    log(f"  {dest}  ({dest.stat().st_size / 1e6:.0f} MB, {len(files)} files): send this file.")


def stage_status():
    print(f"sample     : {'done' if (REV / 'pares_umbral' / 'pares_umbral.xlsx').exists() else 'pending'}")
    print(f"match      : {'done' if PAIRS_PIX.exists() else 'pending'}")
    print(f"partitions : {'done' if SPLITS_V2.exists() and SPLITS_BG.exists() else 'pending'}")
    for root, exps in ((RES_REV, [("T3B", "MangoFruitBD")]), (RES_BG, [("T3A", "SenMango"), ("T3A", "SenMango_bg")])):
        for t, s in exps:
            n = len(list((root / t / s / "training").glob("*/seed_*/cross_source_metrics.json")))
            print(f"train      : {root.name}/{t}/{s}: {n}/40 runs")
    for root in (RES_REV, RES_BG):
        f = root / "gradcam" / "foco_por_imagen.csv"
        n = len(pd.read_csv(f, usecols=["model", "seed", "source"]).drop_duplicates()) if f.exists() else 0
        print(f"gradcam    : {root.name}: {n} models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "match", "partitions", "train", "gradcam", "pack", "all", "status"])
    a = ap.parse_args()
    if a.stage == "status":
        return stage_status()
    stages = {"sample": [stage_sample], "match": [stage_match], "partitions": [stage_partitions],
              "train": [stage_train], "gradcam": [stage_gradcam], "pack": [stage_pack],
              "all": [stage_match, stage_partitions, stage_train, stage_gradcam, stage_pack]}[a.stage]
    t0 = time.time()
    for fn in stages:
        log(f"\n==== {fn.__name__[6:]} ====")
        fn()
        log(f"==== {fn.__name__[6:]} finished | elapsed {time.time() - t0:.0f} s")
    if a.stage == "all":
        log("\nALL STAGES FINISHED - send revision_resultados.zip")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to continue.")

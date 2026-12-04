# -*- coding: utf-8 -*-
"""
Grad-CAM y análisis de errores con imágenes para el artículo de Horticulturae.
No entrena nada: usa los best.pt ya guardados.

Partes
  A  Máscaras del fruto (rembg, U2-Net) para todas las imágenes evaluadas      -> datos/mascaras/
  B  Medida de atención al fruto: fracción del Grad-CAM dentro de la máscara,
     en el split de prueba propio (in-source) y en cada destino (cross-source) -> resultados/gradcam/foco_por_imagen.csv
  C  Figuras cualitativas de Grad-CAM (modelos de semilla 42) en los fallos clave
  D  Mosaicos de las imágenes de destino más falladas junto a imágenes de
     entrenamiento de la clase con la que se confunden

Instalación (una sola vez, en el entorno de siempre):
    pip install rembg onnxruntime-gpu        (o onnxruntime si no hay GPU para rembg)
    La primera vez rembg descarga el modelo u2net (176 MB).

Uso (desde C:\\proyectos\\fruit_classifier):
    python codigo\\gradcam_mango.py                    # todo, semilla 42 (≈ 30–60 min con GPU)
    python codigo\\gradcam_mango.py --semillas todas   # B con las 5 semillas (≈ 5 veces más)
    python codigo\\gradcam_mango.py --partes A         # solo máscaras (revise mascaras_control.png)
    python codigo\\gradcam_mango.py --partes Q         # solo control de calidad de máscaras ya hechas
    python codigo\\gradcam_mango.py --partes CD        # solo figuras

Al final, comprima y envíe la carpeta resultados\\gradcam.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import train as T                          # train.py de AddSubLab-8, sin cambios

REPO = Path(__file__).resolve().parent.parent
IMAGES = REPO / "datos" / "mango_512"
MASKS = REPO / "datos" / "mascaras"
SPLITS = REPO / "datos" / "particiones_v1.csv"
RESULTS = REPO / "resultados"
OUT = RESULTS / "gradcam"

TASK_SRC = {"T5": ["Amrapali", "MangoDHDS"],
            "T3A": ["Amrapali", "MangoDHDS", "SenMango", "SenMango_bg"],
            "T3B": ["Amrapali", "MangoDHDS", "MangoFruitBD"]}
SEEDS = [42, 1234, 2025, 7, 31415]
NAMES = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "xception": "Xception",
         "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-T", "maxvit_tiny": "MaxViT-T",
         "swin_tiny": "Swin-T", "vit_base": "ViT-B/16"}
# Capa objetivo del Grad-CAM (la misma de AddSubLab-8). En ViT se usa la entrada de la
# atención del último bloque (norm1), donde los tokens de parche aún influyen en la salida.
LAYERS = {"resnet50": "layer4", "densenet121": "features", "xception": "act4", "efficientnet_b0": "bn2",
          "convnext_tiny": "stages.3", "maxvit_tiny": "stages.3", "swin_tiny": "layers.3",
          "vit_base": "blocks.11.norm1"}
DS = {"Amrapali": "Amrapali", "MangoDHDS": "MangoDHDS", "MangoFruitBD": "MangoFruitBD", "SenMango": "SenMango",
      "SenMango_bg": "SenMango-NB"}
CLS = {"healthy": "Healthy", "anthracnose": "Anthracnose", "stem_end_rot": "Stem-end rot", "scab": "Scab",
       "bacterial_canker": "Bact. canker"}
BATCH = 16
C_OK, C_ERR = "#1f5fbf", "#c0282d"

# Figuras cualitativas: (nombre, tarea, fuente, destino, clase verdadera, clase confundida o None)
PANELS = [
    ("gradcam_T5_DH_a_AM_antracnosis", "T5", "MangoDHDS", "Amrapali", "anthracnose", "bacterial_canker"),
    ("gradcam_T3A_AM_a_DH_pudricion", "T3A", "Amrapali", "MangoDHDS", "stem_end_rot", None),
    ("gradcam_T3A_DH_a_AM_pudricion", "T3A", "MangoDHDS", "Amrapali", "stem_end_rot", None),
    ("gradcam_T3B_AM_a_FB_antracnosis", "T3B", "Amrapali", "MangoFruitBD", "anthracnose", None),
]
# Fondo: ConvNeXt-T y Swin-T entrenados con y sin fondo (SenMango vs SenMango-NB), evaluados en Amrapali
BACKGROUND_PANEL = ("gradcam_T3A_fondo_en_AM", "T3A", "Amrapali", ["convnext_tiny", "swin_tiny"])
# Mosaicos de errores: (nombre, tarea, fuente, destino, clase verdadera, clase confundida)
MOSAICS = [
    ("errores_T5_DH_a_AM_antracnosis_como_chancro", "T5", "MangoDHDS", "Amrapali", "anthracnose", "bacterial_canker"),
    ("errores_T3A_AM_a_DH_pudricion", "T3A", "Amrapali", "MangoDHDS", "stem_end_rot", None),
    ("errores_T3A_DH_a_AM_pudricion", "T3A", "MangoDHDS", "Amrapali", "stem_end_rot", None),
]


# ============================================================================ utilidades
def dev():
    return T.torch.device("cuda" if T.torch.cuda.is_available() else "cpu")


def experiments():
    for t, srcs in TASK_SRC.items():
        for s in srcs:
            d = RESULTS / t / s
            if (d / "model_configs.json").exists():
                yield t, s, d


def targets_of(task, src):
    """Destinos con las mismas clases de la tarea (como en el artículo)."""
    pair = {"SenMango": "SenMango_bg", "SenMango_bg": "SenMango"}
    return [x for x in TASK_SRC[task] if x != src and pair.get(src) != x]


def classes_of(d):
    return pd.read_csv(d / "classes.csv").sort_values("class_id").class_folder.tolist()


def preds(d, model, seed, target=None):
    f = d / "training" / model / f"seed_{seed}" / ("test_predictions.csv" if target is None
                                                  else f"target_{target}_predictions.csv")
    return pd.read_csv(f) if f.exists() else None


def mask_path(rel):
    return MASKS / Path(rel).with_suffix(".png")


def clean_mask(m):
    """Apertura morfológica (quita pedúnculos y ramas delgadas, ≈2.5 % del lado menor) y se queda con el
    componente mayor, que es el fruto. Devuelve (máscara limpia, fracción del componente mayor)."""
    from scipy import ndimage
    r = max(1, int(round(0.025 * min(m.shape))))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    o = ndimage.binary_opening(m, structure=(xx ** 2 + yy ** 2) <= r * r)
    lab, n = ndimage.label(o)
    if n == 0:
        return o, 0.0
    sizes = ndimage.sum(o, lab, range(1, n + 1))
    return lab == (np.argmax(sizes) + 1), float(sizes.max() / o.sum())


def load_mask(rel, w, h, clean=True):
    p = mask_path(rel)
    if not p.exists():
        return None
    m = np.asarray(Image.open(p).convert("L").resize((w, h), Image.NEAREST)) > 127
    return clean_mask(m)[0] if clean else m


# ============================================================================ A: máscaras
def part_a():
    from rembg import new_session, remove
    files = set()
    for t, s, d in experiments():
        for m in NAMES:
            for tgt in [None] + targets_of(t, s):
                p = preds(d, m, 42, tgt)
                if p is not None:
                    files.update(p.file)
    files = sorted(files)
    todo = [f for f in files if not mask_path(f).exists()]
    print(f"Máscaras: {len(files)} imágenes, faltan {len(todo)}")
    session = new_session("u2net")
    t0 = time.time()
    for i, f in enumerate(todo, 1):
        with Image.open(IMAGES / f) as im:
            m = remove(im.convert("RGB"), session=session, only_mask=True)
        mask_path(f).parent.mkdir(parents=True, exist_ok=True)
        m.save(mask_path(f))
        if i % 200 == 0:
            print(f"  {i}/{len(todo)}  ({(time.time() - t0) / i:.2f} s/imagen)")
    # control visual: 6 imágenes al azar por conjunto de datos, con la máscara superpuesta
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    by = {}
    for f in files:
        by.setdefault(f.split("/")[0], []).append(f)
    fig, axs = plt.subplots(len(by), 6, figsize=(12, 2.1 * len(by)))
    for r, (ds, fs) in enumerate(sorted(by.items())):
        for c, f in enumerate(rng.choice(fs, min(6, len(fs)), replace=False)):
            im = Image.open(IMAGES / f).convert("RGB")
            m = load_mask(f, *im.size)
            ax = axs[r, c]
            ax.imshow(im)
            ax.imshow(np.ma.masked_where(m, np.ones_like(m)), cmap="gray", alpha=0.6, vmin=0, vmax=1)
            ax.axis("off")
            if c == 0:
                ax.set_title(DS.get(ds, ds), loc="left", fontsize=9)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "mascaras_control.png", dpi=150)
    plt.close(fig)
    quality_control(files)


def mask_quality(m):
    """Sobre la máscara original: área; tras la apertura: fracción del componente mayor y solidez
    (área / área de la envolvente convexa)."""
    from scipy.spatial import ConvexHull
    area = m.mean()
    if m.sum() < 20:
        return area, 0.0, 0.0
    big, largest = clean_mask(m)
    if big.sum() < 20:
        return area, largest, 0.0
    try:
        solidity = big.sum() / ConvexHull(np.argwhere(big)).volume
    except Exception:
        solidity = 0.0
    return area, largest, min(solidity, 1.0)


def quality_control(files=None):
    """Marca como no válidas las máscaras vacías, casi totales, fragmentadas o irregulares, y guarda un
    control visual de las aceptadas y rechazadas de cada conjunto de datos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if files is None:
        files = sorted(str(p.relative_to(MASKS).with_suffix(".jpg")).replace("\\", "/") for p in MASKS.rglob("*.png"))
    rows = []
    for f in files:
        m = load_mask(f, 128, 128, clean=False)
        if m is None:
            continue
        a, lg, so = mask_quality(m)
        rows.append(dict(file=f, dataset=f.split("/")[0], area=round(a, 4), largest=round(lg, 4), solidity=round(so, 4),
                         ok=bool(0.05 <= a <= 0.97 and lg >= 0.90 and so >= 0.85)))
    q = pd.DataFrame(rows)
    q.to_csv(OUT / "mascaras_calidad.csv", index=False)
    print(q.groupby("dataset").ok.agg(["mean", "size"]).rename(columns={"mean": "aceptadas", "size": "n"}).round(3))
    rng = np.random.default_rng(1)
    sets = [(ds, ok) for ds in sorted(q.dataset.unique()) for ok in (True, False)]
    fig, axs = plt.subplots(len(sets), 6, figsize=(12, 2.1 * len(sets)))
    for r, (ds, ok) in enumerate(sets):
        g = q[(q.dataset == ds) & (q.ok == ok)]
        pick = rng.choice(g.file.to_numpy(), min(6, len(g)), replace=False) if len(g) else []
        for c in range(6):
            ax = axs[r, c]; ax.axis("off")
            if c < len(pick):
                im = Image.open(IMAGES / pick[c]).convert("RGB")
                m = load_mask(pick[c], *im.size)
                ax.imshow(im)
                ax.imshow(np.ma.masked_where(m, np.ones_like(m)), cmap="gray", alpha=0.6, vmin=0, vmax=1)
        axs[r, 0].set_title(f"{DS.get(ds, ds)}: {'aceptadas' if ok else 'RECHAZADAS'} ({len(g)})", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "mascaras_aceptadas_rechazadas.png", dpi=120)
    plt.close(fig)
    print(f"Revise {OUT / 'mascaras_aceptadas_rechazadas.png'}")


# ============================================================================ Grad-CAM por lotes
class CAM:
    def __init__(self, d, key, seed, device):
        self.cfg = T.read_json(d / "model_configs.json")[key]
        self.classes = classes_of(d)
        T.NUM_CLASSES = len(self.classes)
        self.model = T.create_model(key, device, pretrained=False)
        ck = T.torch.load(d / "training" / key / f"seed_{seed}" / "best.pt", map_location=device,
                          weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.prefix = getattr(self.model, "num_prefix_tokens", 0)
        self.device = device
        self.store = {}

        def hook(_, __, out):
            out.register_hook(lambda g: self.store.__setitem__("g", g))
            self.store["a"] = out
        self.h = self.model.get_submodule(LAYERS[key]).register_forward_hook(hook)
        _, self.hgt, self.wid = self.cfg["input_size"]
        self.mean = T.torch.tensor(self.cfg["mean"], device=device).view(1, 3, 1, 1)
        self.std = T.torch.tensor(self.cfg["std"], device=device).view(1, 3, 1, 1)

    def load(self, files):
        return np.stack([T._load_and_resize((str(IMAGES / f), self.wid, self.hgt, self.cfg["interpolation"]))
                         for f in files])

    def __call__(self, vis):
        """vis: uint8 (N, H, W, 3). Devuelve (mapas normalizados (N, H, W), clase predicha, probabilidades)."""
        torch = T.torch
        x = torch.from_numpy(vis).to(self.device).permute(0, 3, 1, 2).float().div(255)
        x = ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x).float()
            pred = logits.argmax(1)
            logits.gather(1, pred[:, None]).sum().backward()
        A, G = self.store["a"].detach().float(), self.store["g"].detach().float()
        self.store.clear()
        if A.dim() == 3:                                            # ViT: (N, tokens, C)
            A, G = A[:, self.prefix:], G[:, self.prefix:]
            side = int(math.isqrt(A.shape[1]))
            A = A.reshape(len(A), side, side, -1).permute(0, 3, 1, 2)
            G = G.reshape(len(G), side, side, -1).permute(0, 3, 1, 2)
        elif A.shape[1] == A.shape[2] and A.shape[-1] != A.shape[-2]:   # Swin: NHWC
            A, G = A.permute(0, 3, 1, 2), G.permute(0, 3, 1, 2)
        cam = torch.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(self.hgt, self.wid), mode="bilinear", align_corners=False)
        cam = cam[:, 0]
        mx = cam.flatten(1).max(1).values.clamp_min(1e-12)[:, None, None]
        return (cam / mx).cpu().numpy(), pred.cpu().numpy(), torch.softmax(logits.detach(), 1).cpu().numpy()

    def close(self):
        import gc
        self.h.remove()
        self.store.clear()
        self.model.zero_grad(set_to_none=True)
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            T.torch.cuda.empty_cache()


# ============================================================================ B: atención al fruto
def part_b(seeds):
    device = dev()
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / "foco_por_imagen.csv"
    done = set()
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        done = set(zip(old.task, old.source, old.model, old.seed))
    for t, s, d in experiments():
        for key in NAMES:
            for seed in seeds:
                if (t, s, key, seed) in done or not (d / "training" / key / f"seed_{seed}" / "best.pt").exists():
                    continue
                t0 = time.time()
                cam = CAM(d, key, seed, device)
                rows = []
                for tgt in [None] + targets_of(t, s):
                    p = preds(d, key, seed, tgt)
                    if p is None:
                        continue
                    for i in range(0, len(p), BATCH):
                        b = p.iloc[i:i + BATCH]
                        maps, pr, _ = cam(cam.load(b.file))
                        for f, y, mp, k in zip(b.file, b.true, maps, pr):
                            m = load_mask(f, cam.wid, cam.hgt)
                            if m is None:
                                continue
                            r, c = np.unravel_index(mp.argmax(), mp.shape)
                            rows.append(dict(task=t, source=s, target=tgt or s, kind="in" if tgt is None else "cross",
                                             model=key, seed=seed, file=f, true=y, pred=cam.classes[k],
                                             correct=int(cam.classes[k] == y), mask_area=round(m.mean(), 4),
                                             cam_in_fruit=round(float((mp * m).sum() / max(mp.sum(), 1e-12)), 4),
                                             peak_in_fruit=int(m[r, c])))
                cam.close()
                df = pd.DataFrame(rows)
                df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
                print(f"  {t:<4} {s:<13} {key:<16} {seed:>5}  {len(df)} imágenes  "
                      f"foco {df.cam_in_fruit.mean():.2f} (área {df.mask_area.mean():.2f})  {time.time() - t0:.0f} s")
    df = pd.read_csv(out_csv)
    q = pd.read_csv(OUT / "mascaras_calidad.csv")
    ok = df[df.file.isin(q[q.ok].file)]
    print(f"Máscaras válidas: {ok.file.nunique()} de {df.file.nunique()} imágenes")
    ok = ok.assign(ratio=ok.cam_in_fruit / ok.mask_area)
    summ = ok.groupby(["kind", "task", "source", "target", "model"]).agg(
        n=("file", "size"), area=("mask_area", "mean"), cam_in_fruit=("cam_in_fruit", "mean"),
        ratio=("ratio", "mean"), peak_in_fruit=("peak_in_fruit", "mean"), acc=("correct", "mean")).round(4)
    summ.to_csv(OUT / "foco_resumen.csv")
    print(ok.groupby(["kind", "model"]).cam_in_fruit.mean().unstack(0).round(3))


# ============================================================================ C y D: figuras
def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 6, "pdf.fonttype": 42})
    return plt


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600)


def run_counts(d, target, true_cls, wrong_cls):
    """Por imagen del destino con clase true_cls: número de corridas (8 modelos × 5 semillas) que fallan
    (o que predicen wrong_cls, si se indica)."""
    cnt, n = None, 0
    for key in NAMES:
        for seed in SEEDS:
            p = preds(d, key, seed, target)
            if p is None:
                continue
            p = p[p.true == true_cls].set_index("file")
            hit = (p.predicted == wrong_cls) if wrong_cls else (p.predicted != p.true)
            cnt = hit.astype(int) if cnt is None else cnt.add(hit.astype(int), fill_value=0)
            n += 1
    return cnt.sort_values(ascending=False), n


def grid(plt, rows, cols, cell_mm=19.0, text_mm=6.0, head_mm=5.0):
    w = cols * cell_mm / 25.4
    h = (head_mm + rows * (cell_mm + text_mm)) / 25.4
    fig = plt.figure(figsize=(w, h))
    axs = []
    for i in range(rows):
        row = []
        for j in range(cols):
            y0 = 1 - (head_mm + i * (cell_mm + text_mm) + cell_mm) / (h * 25.4)
            ax = fig.add_axes([j / cols + 0.004, y0, 1 / cols - 0.008, cell_mm / (h * 25.4)])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            row.append(ax)
        axs.append(row)
    return fig, axs


def panel(name, task, src, tgt, true_cls, wrong_cls, models=None, sources=None, n_err=4, n_ok=1):
    """Filas: imágenes del destino (las más falladas y una bien clasificada); columnas: entrada + un mapa por
    modelo (semilla 42). sources permite comparar el mismo modelo entrenado en fuentes distintas."""
    plt = plt_setup()
    device = dev()
    d = RESULTS / task / src
    cnt, n = run_counts(d, tgt, true_cls, wrong_cls)
    imgs = list(cnt.index[:n_err]) + list(cnt[cnt == cnt.min()].index[:n_ok])
    cols = [(src, m) for m in (models or NAMES)] if sources is None else [(s, m) for m in models for s in sources]
    fig, axs = grid(plt, len(imgs), len(cols) + 1, text_mm=7.5)
    axs[0][0].set_title("Input", fontsize=6, fontweight="bold")
    listing = []
    for j, (s, m) in enumerate(cols, start=1):
        dd = RESULTS / task / s
        cam = CAM(dd, m, 42, device)
        vis = cam.load(imgs)
        maps, pr, prob = cam(vis)
        title = NAMES[m] if sources is None else f"{NAMES[m]}\n({DS[s]})"
        axs[0][j].set_title(title, fontsize=6, fontweight="bold")
        for i in range(len(imgs)):
            ax = axs[i][j]
            ax.imshow(vis[i]); ax.imshow(maps[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            lab = cam.classes[pr[i]]
            ok = lab == true_cls
            ax.text(0.5, -0.04, "Correct" if ok else CLS.get(lab, lab), transform=ax.transAxes, ha="center",
                    va="top", fontsize=5.5, color=C_OK if ok else C_ERR)
            listing.append(dict(row=i, file=imgs[i], model=m, source=s, pred=lab, prob=float(prob[i].max())))
        cam.close()
    for i, f in enumerate(imgs):
        ax = axs[i][0]
        ax.imshow(Image.open(IMAGES / f).convert("RGB"))
        what = f"{int(cnt[f])}/{n} runs" + (f"\nas {CLS.get(wrong_cls, wrong_cls)}" if wrong_cls else "\nwrong")
        ax.text(0.5, -0.04, f"({'abcdefgh'[i]}) {what}", transform=ax.transAxes, ha="center", va="top", fontsize=5)
    save(fig, name)
    plt.close(fig)
    pd.DataFrame(listing).to_csv(OUT / f"{name}.csv", index=False)
    print(f"  {name} listo")


def background_panel(name, task, tgt, models, n=5):
    """Imágenes del destino que los modelos entrenados sin fondo aciertan y los entrenados con fondo fallan."""
    sm, nb = RESULTS / task / "SenMango", RESULTS / task / "SenMango_bg"
    score = None
    for m in models:
        for seed in SEEDS:
            a, b = preds(sm, m, seed, tgt), preds(nb, m, seed, tgt)
            if a is None or b is None:
                continue
            s = (b.set_index("file").correct - a.set_index("file").correct)
            score = s if score is None else score.add(s, fill_value=0)
    files = list(score.sort_values(ascending=False).index[:n])
    # reutiliza panel() con columnas (modelo × fuente)
    d = RESULTS / task / "SenMango"
    plt = plt_setup()
    device = dev()
    cols = [(s, m) for m in models for s in ("SenMango", "SenMango_bg")]
    fig, axs = grid(plt, len(files), len(cols) + 1, cell_mm=24, head_mm=7)
    axs[0][0].set_title("Input", fontsize=6, fontweight="bold")
    true = preds(d, models[0], 42, tgt).set_index("file").true
    listing = []
    for j, (s, m) in enumerate(cols, start=1):
        cam = CAM(RESULTS / task / s, m, 42, device)
        vis = cam.load(files)
        maps, pr, prob = cam(vis)
        axs[0][j].set_title(f"{NAMES[m]}\n{DS[s]}", fontsize=5.5, fontweight="bold")
        for i in range(len(files)):
            ax = axs[i][j]
            ax.imshow(vis[i]); ax.imshow(maps[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            lab = cam.classes[pr[i]]
            ok = lab == true[files[i]]
            ax.text(0.5, -0.04, "Correct" if ok else CLS.get(lab, lab), transform=ax.transAxes, ha="center",
                    va="top", fontsize=5.5, color=C_OK if ok else C_ERR)
            listing.append(dict(row=i, file=files[i], model=m, source=s, pred=lab))
        cam.close()
    for i, f in enumerate(files):
        axs[i][0].imshow(Image.open(IMAGES / f).convert("RGB"))
        axs[i][0].text(0.5, -0.04, f"({'abcdefgh'[i]}) {CLS.get(true[f], true[f])}", transform=axs[i][0].transAxes,
                       ha="center", va="top", fontsize=5.5)
    save(fig, name)
    plt.close(fig)
    pd.DataFrame(listing).to_csv(OUT / f"{name}.csv", index=False)
    print(f"  {name} listo")


def mosaic(name, task, src, tgt, true_cls, wrong_cls, n_tgt=12, n_ref=6):
    plt = plt_setup()
    d = RESULTS / task / src
    cnt, n = run_counts(d, tgt, true_cls, wrong_cls)
    top = cnt.index[:n_tgt]
    sp = pd.read_csv(SPLITS)
    tr = sp[(sp.dataset == src) & (sp.split == "train") & (sp[task] == 1)]
    rng = np.random.default_rng(42)
    conf = wrong_cls or (pd.concat([preds(d, m, 42, tgt) for m in NAMES]).query("true == @true_cls and "
                                                                              "predicted != true").predicted.mode()[0])
    refs = [(f"{DS[src]} training: {CLS[conf]}", tr[tr.clase == conf].archivo_512),
            (f"{DS[src]} training: {CLS[true_cls]}", tr[tr.clase == true_cls].archivo_512)]
    blocks = [(f"{DS[tgt]} {CLS[true_cls]}: most frequently misclassified by {DS[src]} models", list(top), True)]
    blocks += [(t, list(rng.choice(f.to_numpy(), min(n_ref, len(f)), replace=False)), False) for t, f in refs]
    cols = 6
    rows = sum(math.ceil(len(b[1]) / cols) for b in blocks)
    fig, axs = grid(plt, rows, cols, cell_mm=28, text_mm=5, head_mm=0)
    r = 0
    listing = []
    for title, files, show in blocks:
        for k, f in enumerate(files):
            ax = axs[r + k // cols][k % cols]
            ax.imshow(Image.open(IMAGES / f).convert("RGB"))
            if show:
                ax.text(0.5, -0.03, f"{int(cnt[f])}/{n}", transform=ax.transAxes, ha="center", va="top", fontsize=6)
            listing.append(dict(block=title, file=f, runs=int(cnt[f]) if show else ""))
        axs[r][0].text(0, 1.03, title, transform=axs[r][0].transAxes, fontsize=6.5, fontweight="bold", va="bottom")
        for k in range(len(files), math.ceil(len(files) / cols) * cols):
            axs[r + k // cols][k % cols].set_visible(False)
        r += math.ceil(len(files) / cols)
    save(fig, name)
    plt.close(fig)
    pd.DataFrame(listing).to_csv(OUT / f"{name}.csv", index=False)
    print(f"  {name} listo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partes", default="ABCD")
    ap.add_argument("--semillas", default="42", help="42 | todas")
    ap.add_argument("--lote", type=int, default=16, help="imágenes por lote (reduzca si falta memoria)")
    a = ap.parse_args()
    global BATCH
    BATCH = a.lote
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS if a.semillas == "todas" else [int(x) for x in a.semillas.split(",")]
    if "A" in a.partes:
        print("Parte A: máscaras del fruto"); part_a()
    elif "Q" in a.partes:
        print("Control de calidad de las máscaras"); quality_control()
    if "B" in a.partes:
        print("Parte B: atención al fruto"); part_b(seeds)
    if "C" in a.partes:
        print("Parte C: figuras de Grad-CAM")
        for p in PANELS:
            panel(*p)
        background_panel(*BACKGROUND_PANEL)
    if "D" in a.partes:
        print("Parte D: mosaicos de errores")
        for m in MOSAICS:
            mosaic(*m)
    print(f"\nListo. Comprima y envíe la carpeta {OUT}")


if __name__ == "__main__":
    main()

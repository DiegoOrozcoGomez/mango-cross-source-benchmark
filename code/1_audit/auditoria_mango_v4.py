# -*- coding: utf-8 -*-
"""
Auditoría v4 de los datasets de mango: duplicados con DINOv2 + pHash, recortes de
MangoFruitBD, exportación a 512 px y manifiesto limpio con clases unificadas.

Requisitos (entorno cnn_transformer): torch, timm, imagehash, pandas, pyyaml.
La primera vez descarga los pesos de DINOv2 (~90 MB) desde Hugging Face.

Uso (Anaconda Prompt):
    conda activate cnn_transformer
    python E:\\prog_Image_Processing\\fruit_classifier\\auditoria_mango_v4.py

Salidas:
  E:\\fruit_dataset\\mango_512\\<dataset>\\<clase>\\*.jpg   imágenes listas para entrenar
  E:\\fruit_dataset\\resultados_v4\\                       manifiesto, pares, resumen, mosaicos
  E:\\fruit_dataset\\resultados_v4.zip                     (lo que hay que enviar; sin imágenes)
"""
import os
import io
import re
import csv
import time
import random
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageOps
import imagehash

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------- CONFIGURACIÓN
CARPETA_BASE = r"E:\fruit_dataset"
DATASETS = {
    "Amrapali":     "Amrapali",
    "MangoDHDS":    "MangoDHDS",
    "MangoFruitBD": "MangoFruitBD",
    "SenMango":     "SenMangoFruitDDS",
}
CARPETA_512 = os.path.join(CARPETA_BASE, "mango_512")
CARPETA_SALIDA = os.path.join(CARPETA_BASE, "resultados_v4")

LADO_EXPORT = 512          # lado mayor de las copias exportadas
MARGEN_RECORTE = 0.10      # margen alrededor de cada caja de MangoFruitBD
LADO_MIN_RECORTE = 64      # cajas más pequeñas se marcan y excluyen
MODELO = "vit_small_patch14_dinov2.lvd142m"
LOTE = 64
UMBRAL_PHASH = 4           # pHash (mín. sobre 8 rotaciones/volteos) <= esto: copia
UMBRAL_DINO = 0.95         # similitud coseno DINOv2 (máx. sobre 8 transf.) >= esto: copia...
PHASH_MAX_CON_DINO = 16    # ...siempre que el pHash no supere esto (evita encadenar frutos distintos)
GUARDAR_PAR_SI_DINO = 0.90 # se guardan en pares_v4.csv los pares con sim >= esto
SEMILLA = 42
# ------------------------------------------------------------------------------

EXT_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
GENERICAS = {"train", "test", "valid", "val", "validation", "images", "image", "imgs",
             "labels", "label", "data", "dataset", "original", "originals", "augmented",
             "raw", "all"}

# nombre normalizado -> clase canónica
CANON = {
    "healthy": "healthy", "fresh": "healthy", "sano": "healthy",
    "anthracnose": "anthracnose",
    "stemendrot": "stem_end_rot", "stemandrot": "stem_end_rot", "lasio": "stem_end_rot",
    "bacterialcanker": "bacterial_canker", "canker": "bacterial_canker",
    "scab": "scab",
    "alternaria": "alternaria",
    "blackmouldrot": "black_mould_rot", "blackmoldrot": "black_mould_rot",
    "aspergillus": "black_mould_rot",
    "powderymildew": "powdery_mildew",
    "sootymould": "sooty_mould", "sootymold": "sooty_mould",
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def canonica(nombre):
    n = norm(nombre)
    if n in CANON:
        return CANON[n]
    for k, v in CANON.items():
        if k in n:
            return v
    return "otro_" + n


def localizar(clave):
    c = norm(clave)
    cands = [os.path.join(CARPETA_BASE, n) for n in os.listdir(CARPETA_BASE)
             if norm(n).startswith(c)]
    dirs = [x for x in cands if os.path.isdir(x)]
    zips = [x for x in cands if os.path.isfile(x) and zipfile.is_zipfile(x)]
    return dirs or zips


class Fuente:
    def __init__(self, ruta):
        self.ruta = ruta
        self.zip = zipfile.ZipFile(ruta) if os.path.isfile(ruta) else None

    def listar(self):
        if self.zip:
            for zi in self.zip.infolist():
                if not zi.is_dir():
                    yield zi.filename, zi.file_size
        else:
            for raiz, _, archivos in os.walk(self.ruta):
                for a in archivos:
                    p = os.path.join(raiz, a)
                    yield os.path.relpath(p, self.ruta).replace("\\", "/"), os.path.getsize(p)

    def leer(self, rel):
        if self.zip:
            return self.zip.read(rel)
        with open(os.path.join(self.ruta, rel), "rb") as f:
            return f.read()


def fuentes_de(ds, clave):
    """Devuelve la lista de Fuentes del dataset, abriendo zips internos (ya extraídos por v1
    en _zips_internos o extrayéndolos ahora)."""
    salida, pendientes = [], list(localizar(clave))
    while pendientes:
        r = pendientes.pop(0)
        fu = Fuente(r)
        salida.append(fu)
        for rel, tam in fu.listar():
            if rel.lower().endswith(".zip"):
                destino = os.path.join(CARPETA_BASE, "_zips_internos", ds,
                                       re.sub(r"[^\w.\-]", "_", rel))
                if not (os.path.exists(destino) and os.path.getsize(destino) == tam):
                    os.makedirs(os.path.dirname(destino), exist_ok=True)
                    print(f"  {ds}: extrayendo {rel} ...")
                    with fu.zip.open(rel) as s, open(destino, "wb") as d:
                        while True:
                            b = s.read(16 * 1024 * 1024)
                            if not b:
                                break
                            d.write(b)
                pendientes.append(destino)
    return salida


def clase_de_ruta(rel):
    for p in reversed(rel.split("/")[:-1]):
        if p.strip().lower() not in GENERICAS:
            return p.strip()
    return "(raiz)"


def abrir(datos, lado_draft=None):
    im = Image.open(io.BytesIO(datos))
    if lado_draft:
        try:
            im.draft("RGB", (lado_draft, lado_draft))
        except Exception:
            pass
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def reducir(im, lado=LADO_EXPORT):
    im = im.copy()
    im.thumbnail((lado, lado), Image.LANCZOS)
    return im


def hash8(im):
    hs = []
    for flip in (False, True):
        b = im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im
        for rot in (0, 90, 180, 270):
            t = b.rotate(rot, expand=True) if rot else b
            hs.append(int(str(imagehash.phash(t)), 16))
    return hs


def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = x.view(np.uint8).reshape(x.shape + (8,))
    return np.unpackbits(b, axis=-1).sum(axis=-1)


def leer_yolo(fu, rutas):
    """Nombres de clase (data.yaml) y etiquetas por imagen de MangoFruitBD."""
    import yaml
    nombres = None
    for rel in rutas:
        if rel.lower().endswith((".yaml", ".yml")):
            try:
                d = yaml.safe_load(fu.leer(rel).decode("utf-8", "ignore"))
                if isinstance(d, dict) and "names" in d:
                    nombres = d["names"]
                    if isinstance(nombres, dict):
                        nombres = [nombres[k] for k in sorted(nombres, key=lambda z: int(z))]
            except Exception as e:
                print("  [AVISO] no pude leer", rel, e)
    etiquetas = {}
    for rel in rutas:
        if rel.lower().endswith(".txt") and "/labels/" in "/" + rel.lower():
            cajas = []
            for linea in fu.leer(rel).decode("utf-8", "ignore").splitlines():
                v = linea.split()
                if len(v) < 5:
                    continue
                c = int(float(v[0]))
                nums = list(map(float, v[1:]))
                if len(nums) == 4:
                    cx, cy, w, h = nums
                else:  # polígono de segmentación -> caja envolvente
                    xs, ys = nums[0::2], nums[1::2]
                    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                cajas.append((c, cx, cy, w, h))
            clave = re.sub(r"/labels/", "/images/", "/" + rel, flags=re.I)[1:]
            etiquetas[os.path.splitext(clave)[0]] = cajas
    return nombres, etiquetas


def main():
    t0 = time.time()
    random.seed(SEMILLA)
    os.makedirs(os.path.join(CARPETA_SALIDA, "mosaicos"), exist_ok=True)
    items = []   # cada item = una imagen (o un recorte) exportada a 512 px

    # ------------------------------------------------ 1. exportar y hashear
    for ds, clave in DATASETS.items():
        fuentes = fuentes_de(ds, clave)
        if not fuentes:
            print(f"[AVISO] no encontré {clave} en {CARPETA_BASE}")
            continue
        for fu in fuentes:
            rutas = [r for r, _ in fu.listar()]
            imgs = [r for r in rutas if os.path.splitext(r)[1].lower() in EXT_IMG]
            if not imgs:
                continue
            yolo = None
            if ds == "MangoFruitBD":
                nombres, etiquetas = leer_yolo(fu, rutas)
                yolo = (nombres, etiquetas)
                print(f"  MangoFruitBD: clases en data.yaml = {nombres}; "
                      f"{len(etiquetas)} archivos de etiquetas")
            print(f"  {ds}: procesando {len(imgs)} imágenes de {os.path.basename(fu.ruta)}")
            for k, rel in enumerate(imgs):
                if (k + 1) % 250 == 0:
                    print(f"    {k + 1}/{len(imgs)}  ({time.time() - t0:.0f} s)")
                try:
                    datos = fu.leer(rel)
                    im_raw = Image.open(io.BytesIO(datos))
                    w0, h0 = im_raw.size
                    orient = (im_raw.getexif() or {}).get(274, 1)
                    if yolo is None:
                        partes = [(None, abrir(datos, LADO_EXPORT * 2))]
                    else:
                        im = abrir(datos)
                        W, H = im.size
                        partes = []
                        cajas = yolo[1].get(os.path.splitext(rel)[0], [])
                        for j, (c, cx, cy, bw, bh) in enumerate(cajas):
                            x0 = (cx - bw / 2 - MARGEN_RECORTE * bw) * W
                            x1 = (cx + bw / 2 + MARGEN_RECORTE * bw) * W
                            y0 = (cy - bh / 2 - MARGEN_RECORTE * bh) * H
                            y1 = (cy + bh / 2 + MARGEN_RECORTE * bh) * H
                            box = (max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1)))
                            partes.append(((j, c, bw * W, bh * H), im.crop(box)))
                    for meta, im in partes:
                        if meta is None:
                            clase = clase_de_ruta(rel)
                            sufijo, lado_min = "", min(w0, h0)
                        else:
                            j, c, bw, bh = meta
                            nombres = yolo[0] or []
                            clase = nombres[c] if c < len(nombres) else f"clase_{c}"
                            sufijo, lado_min = f"#{j}", min(bw, bh)
                        version = ""
                        if ds == "SenMango":
                            version = "bgremoved" if "bgremoved" in rel.lower() else "original"
                        nombre_ds = ds + ("_bg" if version == "bgremoved" else "")
                        split = ""
                        m = re.search(r"/(train|val|valid|test)/", "/" + rel.lower())
                        if m:
                            split = m.group(1)
                        can = canonica(clase)
                        base = re.sub(r"[^\w\-]", "_", os.path.splitext(rel)[0])[-90:]
                        archivo = os.path.join(nombre_ds, can, f"{base}{sufijo.replace('#', '_box')}.jpg")
                        destino = os.path.join(CARPETA_512, archivo)
                        os.makedirs(os.path.dirname(destino), exist_ok=True)
                        peq = reducir(im)
                        peq.save(destino, quality=95)
                        items.append(dict(
                            id=len(items), dataset=nombre_ds, clase_original=clase, clase=can,
                            ruta_origen=rel + sufijo, archivo_512=archivo.replace("\\", "/"),
                            ancho_orig=w0, alto_orig=h0, lado_min=int(lado_min),
                            orient_exif=orient, split_oficial=split, version=version,
                            posible_web=int(ds == "SenMango" and (w0, h0) != (224, 224)),
                            h8=hash8(peq)))
                except Exception as e:
                    print(f"    [ERROR] {ds} {rel}: {e!r}")
    n = len(items)
    print(f"{n} imágenes/recortes exportados a {CARPETA_512} ({time.time() - t0:.0f} s)")

    # ------------------------------------------------ 2. embeddings DINOv2 (8 transformaciones)
    import torch
    import timm
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Calculando embeddings {MODELO} en {dev} ...")
    modelo = timm.create_model(MODELO, pretrained=True, num_classes=0, img_size=224).eval().to(dev)
    media = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    desv = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def cargar(it):
        im = Image.open(os.path.join(CARPETA_512, it["archivo_512"])).convert("RGB").resize((224, 224))
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)

    E8 = np.zeros((n, 8, modelo.num_features), dtype=np.float16)
    with torch.inference_mode():
        for i in range(0, n, LOTE):
            x = torch.stack([cargar(it) for it in items[i:i + LOTE]]).to(dev).float() / 255
            x = (x - media) / desv
            vistas = []
            for flip in (False, True):
                b = torch.flip(x, dims=[3]) if flip else x
                for r in range(4):
                    vistas.append(torch.rot90(b, r, dims=[2, 3]))
            with torch.autocast(dev, enabled=(dev == "cuda")):
                z = torch.stack([modelo(v) for v in vistas], dim=1).float()   # B x 8 x D
            z = torch.nn.functional.normalize(z, dim=-1)
            E8[i:i + LOTE] = z.cpu().numpy().astype(np.float16)
            if (i // LOTE) % 20 == 0:
                print(f"  {min(i + LOTE, n)}/{n}  ({time.time() - t0:.0f} s)")
    E = E8[:, 0, :].astype(np.float32)
    np.savez_compressed(os.path.join(CARPETA_SALIDA, "embeddings_dinov2.npz"),
                        E=E.astype(np.float16), ids=np.arange(n))

    # ------------------------------------------------ 3. pares candidatos
    print("Comparando todos los pares ...")
    H = np.array([it["h8"][0] for it in items], dtype=np.uint64)
    H8 = np.array([it["h8"] for it in items], dtype=np.uint64)
    Et = torch.from_numpy(E).to(dev)
    E8t = torch.from_numpy(E8.astype(np.float32)).to(dev)            # n x 8 x D
    pares = []
    B = 64
    for i in range(0, n, B):
        dph = popcount64(H[i:i + B, None, None] ^ H8[None, :, :]).min(axis=2)
        with torch.inference_mode():
            sim = torch.einsum("bd,ntd->bnt", Et[i:i + B], E8t).amax(dim=2).cpu().numpy()
        cand = (dph <= 8) | (sim >= GUARDAR_PAR_SI_DINO)
        ii, jj = np.nonzero(cand)
        for a, b in zip(ii, jj):
            a2 = i + int(a)
            if b > a2:
                pares.append((a2, int(b), int(dph[a, b]), float(sim[a, b])))
    print(f"  {len(pares)} pares candidatos guardados")

    with open(os.path.join(CARPETA_SALIDA, "pares_v4.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id_a", "id_b", "phash", "dino", "ds_a", "clase_a", "ds_b", "clase_b",
                    "archivo_a", "archivo_b"])
        for a, b, d, s in sorted(pares, key=lambda t: -t[3]):
            A, Bi = items[a], items[b]
            w.writerow([a, b, d, f"{s:.4f}", A["dataset"], A["clase"], Bi["dataset"], Bi["clase"],
                        A["archivo_512"], Bi["archivo_512"]])

    # ------------------------------------------------ 4. grupos de duplicados y decisión
    def es_copia(a, b, d, s):
        # la versión sin fondo de SenMango es la misma foto a propósito: no se agrupa
        if {items[a]["dataset"], items[b]["dataset"]} == {"SenMango", "SenMango_bg"}:
            return False
        return d <= UMBRAL_PHASH or (s >= UMBRAL_DINO and d <= PHASH_MAX_CON_DINO)

    padre = list(range(n))

    def raiz(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x
    for a, b, d, s in pares:
        if es_copia(a, b, d, s):
            ra, rb = raiz(a), raiz(b)
            if ra != rb:
                padre[ra] = rb
    grupos = defaultdict(list)
    for k in range(n):
        grupos[raiz(k)].append(k)

    for g, miembros in grupos.items():
        clases = {items[k]["clase"] for k in miembros}
        dsets = {items[k]["dataset"] for k in miembros}
        orden = sorted(miembros, key=lambda k: -(items[k]["ancho_orig"] * items[k]["alto_orig"]))
        for pos, k in enumerate(orden):
            it = items[k]
            it["grupo"] = g
            it["tam_grupo"] = len(miembros)
            motivo = ""
            if len(clases) > 1:
                motivo = "etiqueta_conflictiva"
            elif pos > 0:
                motivo = "copia"
            if not motivo and len(dsets) > 1:
                motivo = ""  # se conserva uno, pero se marca abajo
            if not motivo and it["dataset"] == "MangoFruitBD" and it["lado_min"] < LADO_MIN_RECORTE:
                motivo = "recorte_pequeno"
            if not motivo and it["clase"].startswith("otro_"):
                motivo = "clase_no_reconocida"
            it["entre_datasets"] = int(len(dsets) > 1)
            it["mantener"] = int(motivo == "")
            it["motivo_exclusion"] = motivo

    # pareja original <-> sin fondo de SenMango (para el control de fondo)
    idx_o = [k for k in range(n) if items[k]["dataset"] == "SenMango"]
    idx_b = [k for k in range(n) if items[k]["dataset"] == "SenMango_bg"]
    if idx_o and idx_b:
        S = E[idx_b] @ E[idx_o].T
        for r, kb in enumerate(idx_b):
            j = int(S[r].argmax())
            items[kb]["par_sen_original"] = items[idx_o[j]]["archivo_512"]
            items[kb]["sim_par_sen"] = round(float(S[r, j]), 4)

    campos = ["id", "dataset", "clase", "clase_original", "mantener", "motivo_exclusion",
              "grupo", "tam_grupo", "entre_datasets", "archivo_512", "ruta_origen",
              "ancho_orig", "alto_orig", "lado_min", "orient_exif", "split_oficial", "version",
              "posible_web", "par_sen_original", "sim_par_sen"]
    with open(os.path.join(CARPETA_SALIDA, "manifiesto_limpio.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(items)

    # ------------------------------------------------ 5. resumen
    L = [f"Items: {n}   pares candidatos: {len(pares)}   tiempo: {time.time() - t0:.0f} s",
         f"Regla de copia: pHash <= {UMBRAL_PHASH} o (DINOv2 >= {UMBRAL_DINO} y pHash <= {PHASH_MAX_CON_DINO})\n"]
    for ds in sorted({it["dataset"] for it in items}):
        sub = [it for it in items if it["dataset"] == ds]
        L.append(f"===== {ds}: {len(sub)} items, se mantienen {sum(it['mantener'] for it in sub)}")
        for c in sorted({it["clase"] for it in sub}):
            s2 = [it for it in sub if it["clase"] == c]
            mot = Counter(it["motivo_exclusion"] for it in s2 if not it["mantener"])
            L.append(f"   {c:<22} {len(s2):>5} -> {sum(it['mantener'] for it in s2):>5}   {dict(mot)}")
        if ds == "MangoFruitBD":
            L.append(f"   orientación EXIF != 1: {sum(1 for it in sub if it['orient_exif'] not in (1, None))}")
            L.append(f"   por split oficial: {dict(Counter(it['split_oficial'] for it in sub))}")
    L.append("\n===== Pares por similitud DINOv2 (solo los que pHash NO marca como copia, ph > 4)")
    for lo, hi in [(0.98, 1.01), (0.95, 0.98), (0.92, 0.95), (0.90, 0.92)]:
        sel = [p for p in pares if lo <= p[3] < hi and p[2] > UMBRAL_PHASH and es_copia(p[0], p[1], 0, 0)]
        ent = sum(1 for a, b, _, _ in sel if items[a]["dataset"] != items[b]["dataset"])
        L.append(f"   [{lo:.2f}, {hi:.2f}): {len(sel):>6} pares   entre datasets: {ent}")
    grandes = sorted((len(g) for g in grupos.values() if len(g) > 10), reverse=True)
    L.append(f"\nGrupos de más de 10 imágenes (revisar si hay encadenamiento): {grandes[:20]}")
    L.append(f"Grupos que mezclan datasets: {sum(1 for g in grupos.values() if len({items[k]['dataset'] for k in g}) > 1)}")
    L.append(f"Grupos con etiqueta conflictiva: {sum(1 for g in grupos.values() if len({items[k]['clase'] for k in g}) > 1)}")
    if idx_b:
        sims = [items[k].get("sim_par_sen", 0) for k in idx_b]
        L.append(f"SenMango_bg emparejadas con su original: sim mediana {np.median(sims):.3f}, "
                 f"< 0.80: {sum(1 for s in sims if s < 0.80)}")
    with open(os.path.join(CARPETA_SALIDA, "resumen_v4.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))

    # ------------------------------------------------ 6. mosaicos
    lado = 160

    def mini(it):
        im = Image.open(os.path.join(CARPETA_512, it["archivo_512"])).convert("RGB")
        im.thumbnail((lado, lado))
        c = Image.new("RGB", (lado, lado), (255, 255, 255))
        c.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2))
        return c

    for lo, hi in [(0.98, 1.01), (0.95, 0.98), (0.92, 0.95), (0.90, 0.92)]:
        sel = [p for p in pares if lo <= p[3] < hi and p[2] > UMBRAL_PHASH and es_copia(p[0], p[1], 0, 0)]
        muestra = random.sample(sel, min(16, len(sel)))
        if not muestra:
            continue
        lz = Image.new("RGB", (2 * lado + 300, len(muestra) * lado), (255, 255, 255))
        dr = ImageDraw.Draw(lz)
        for y, (a, b, d, s) in enumerate(muestra):
            lz.paste(mini(items[a]), (0, y * lado))
            lz.paste(mini(items[b]), (lado, y * lado))
            dr.text((2 * lado + 8, y * lado + 20),
                    f"dino={s:.3f} ph={d}\nA: {items[a]['dataset']}/{items[a]['clase']}\n"
                    f"B: {items[b]['dataset']}/{items[b]['clase']}", fill=(0, 0, 0))
        lz.save(os.path.join(CARPETA_SALIDA, "mosaicos", f"dino_{lo:.2f}-{hi:.2f}.jpg"), quality=80)

    for ds in sorted({it["dataset"] for it in items}):
        sub = [it for it in items if it["dataset"] == ds and it["mantener"]]
        clases = sorted({it["clase"] for it in sub})
        if not clases:
            continue
        lz = Image.new("RGB", (10 * lado + 200, len(clases) * lado), (255, 255, 255))
        dr = ImageDraw.Draw(lz)
        for y, c in enumerate(clases):
            m = [it for it in sub if it["clase"] == c]
            dr.text((5, y * lado + lado // 2), c, fill=(0, 0, 0))
            for x, it in enumerate(random.sample(m, min(10, len(m)))):
                lz.paste(mini(it), (200 + x * lado, y * lado))
        lz.save(os.path.join(CARPETA_SALIDA, "mosaicos", f"limpio_{ds}.jpg"), quality=80)

    destino = CARPETA_SALIDA + ".zip"
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for r, _, archivos in os.walk(CARPETA_SALIDA):
            for a in archivos:
                p = os.path.join(r, a)
                z.write(p, os.path.relpath(p, os.path.dirname(CARPETA_SALIDA)))
    print(f"\nListo en {time.time() - t0:.0f} s. Envíame: {destino}")


if __name__ == "__main__":
    main()

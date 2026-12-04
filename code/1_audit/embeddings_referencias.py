# -*- coding: utf-8 -*-
"""
Embeddings DINOv2 de las imágenes de referencia (fuentes autorizadas), con el mismo
modelo y preprocesamiento que auditoria_mango_v4.py, para compararlas con las clases
de cada dataset.

Uso (desde C:\\proyectos\\fruit_classifier):
    python codigo\\embeddings_referencias.py

Lee:    datos\\referencias\\<clase>\\*.jpg
Salida: datos\\referencias\\emb_referencias.npz, recortes_referencias.csv,
        mosaico_recortes.jpg (para verificar los recortes)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

REPO = Path(__file__).resolve().parent.parent
REF = REPO / "datos" / "referencias"
MODELO = "vit_small_patch14_dinov2.lvd142m"

# Figuras compuestas: solo los paneles de frutos completos (x0, y0, x1, y1 relativos).
PANELES = {
    "sossah2024_fig": {k: ((c / 3, r / 3, (c + 1) / 3, (r + 1) / 3)) for k, (r, c) in
                       {"c": (0, 2), "d": (1, 0), "e": (1, 1), "f": (1, 2),
                        "g": (2, 0), "h": (2, 1), "i": (2, 2)}.items()},
    "uba_bacterial_canker_02": {"E": (0.006, 0.45, 0.257, 0.99), "F": (0.265, 0.45, 0.522, 0.99),
                                "G": (0.531, 0.45, 0.772, 0.99), "H": (0.782, 0.45, 0.995, 0.99)},
}
EXCLUIR = {
    "uba_stem_end_rot_02",     # caja con muchos frutos: no muestra el síntoma
    "tnau_stem_end_rot_04",    # montón de frutos con manchas tipo antracnosis, sin la lesión en el pedúnculo
}


def recortes():
    for f in sorted(REF.glob("*/*")):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") or f.stem in EXCLUIR:
            continue
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        W, H = im.size
        if f.stem in PANELES:
            for k, (x0, y0, x1, y1) in PANELES[f.stem].items():
                m = 4
                yield f, k, im.crop((int(x0 * W) + m, int(y0 * H) + m, int(x1 * W) - m, int(y1 * H) - m))
        else:
            yield f, "", im


def main():
    import torch
    import timm
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = timm.create_model(MODELO, pretrained=True, num_classes=0, img_size=224).eval().to(dev)
    media = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    desv = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    filas, X, minis = [], [], []
    for f, panel, im in recortes():
        im.thumbnail((512, 512), Image.LANCZOS)          # igual que mango_512
        minis.append((f"{f.parent.name}/{f.stem}{'_' + panel if panel else ''}", im.copy()))
        x = torch.from_numpy(np.asarray(im.resize((224, 224))).copy()).permute(2, 0, 1)
        X.append(x)
        filas.append({"archivo": f.name, "panel": panel, "clase": f.parent.name})
    x = (torch.stack(X).float() / 255 - media) / desv
    with torch.inference_mode():
        z = torch.nn.functional.normalize(modelo(x.to(dev)).float(), dim=-1).cpu().numpy()
    np.savez(REF / "emb_referencias.npz", E=z.astype(np.float16))
    pd.DataFrame(filas).to_csv(REF / "recortes_referencias.csv", index=False)
    L, cols = 200, 6
    rows = (len(minis) + cols - 1) // cols
    S = Image.new("RGB", (cols * L, rows * (L + 18)), "white")
    d = ImageDraw.Draw(S)
    for i, (n, im) in enumerate(minis):
        im.thumbnail((L, L))
        x0, y0 = (i % cols) * L, (i // cols) * (L + 18)
        S.paste(im, (x0, y0))
        d.text((x0 + 2, y0 + L + 2), n[:34], fill="black")
    S.save(REF / "mosaico_recortes.jpg", quality=85)
    print(f"{len(filas)} imágenes/recortes. Archivos en {REF}")
    print(pd.DataFrame(filas).clase.value_counts().to_string())


if __name__ == "__main__":
    main()

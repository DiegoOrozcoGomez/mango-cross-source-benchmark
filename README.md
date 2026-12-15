# Mango cross-source benchmark

Code, partitions and results for the article

> Orozco-Gómez, D.-H.; Ruiz-Obando, S.-H.; Calle-Pérez, J.-I. *Cross-Dataset Generalization of Deep Learning Classifiers for Mango Fruit Diseases: A Leakage-Audited Benchmark.* Submitted to *AgriEngineering* (MDPI), 2026.

Eight architectures (ResNet-50, DenseNet-121, Xception, EfficientNet-B0, ConvNeXt-T, MaxViT-T, Swin-T, ViT-B/16) were tuned on each source dataset, trained with five seeds and evaluated on every other public mango fruit dataset after a near-duplicate audit and a partitioning that keeps visually linked images (a proxy for images of the same fruit or photograph) in the same subset.

This repository lets you (a) rebuild the audited partitions from the public images, (b) retrain every model, and (c) reproduce every number, table and figure of the article from the shipped per-run results **without retraining**.

---

## Datasets (not redistributed)

Download the images from Mendeley Data, in the versions used in the study:

| Dataset | Country | Version | DOI |
|---|---|---|---|
| Amrapali Mango Fruit Diseases | Bangladesh | V1 | [10.17632/ypttkp5fb5.1](https://doi.org/10.17632/ypttkp5fb5.1) |
| MangoDHDS | India | V1 | [10.17632/b4nrw5hyyc.1](https://doi.org/10.17632/b4nrw5hyyc.1) |
| MangoFruitBD | Bangladesh | V2 | [10.17632/bhrz29mkmr.2](https://doi.org/10.17632/bhrz29mkmr.2) |
| SenMangoFruitDDS (original and background-removed) | Senegal | V4 | [10.17632/jvszp9cbpw.4](https://doi.org/10.17632/jvszp9cbpw.4) |

The images are subject to the licences of their authors. Label provenance as described by each dataset's authors is summarised in the article (no dataset reports laboratory confirmation of the pathogen).

---

## Repository layout

```
code/
  1_audit/          auditoria_mango_v4.py      near-duplicate audit (pHash + DINOv2), MangoFruitBD crops, 512-px export, manifest
                    embeddings_referencias.py  DINOv2 embeddings of the external reference images
  2_partitions/     hacer_particiones.py       similarity-grouped, class-stratified 5-fold split (seed 42) + purge
  3_training/       train.py                   training engine (same as AddSubLab-8): Optuna search, seeds, early stopping, metrics
                    train_mango.py             one task x source per experiment + cross-source evaluation of every checkpoint
  4_gradcam/        gradcam_mango.py           fruit masks (U2-Net / rembg), Grad-CAM focus per image, qualitative panels
  5_revision/       revision_mango.py          experiments added in peer review (threshold check sample, photograph-level
                                               regrouping of MangoFruitBD, matched background control, retraining, Grad-CAM)
  6_analysis/       all_summary.py             per-run table + validation-predictiveness table
                    analysis.py, analysis2.py  all numbers, tables and figures of the article
                    gradcam_stats.py           Grad-CAM statistics
                    revision_analyses.py       analyses added in peer review
                    revision2_analyses.py      second-round revision: crossed-bootstrap intervals, tie-aware selection cost, Figures 6, 8 and 10, Table 7
data/               audit manifest, image pairs, partitions, embeddings, threshold-check judgements (see below)
archives/           per-run results (zipped; unzip into work/ to reproduce the analysis)
requirements.txt
```

### `data/`

| File | Content |
|---|---|
| `manifiesto_limpio_v2.csv` | Every image of the four datasets: unified class, kept or excluded, reason for exclusion, duplicate group, original size |
| `pares_v4.csv` | Image pairs with pHash distance ≤ 8 or DINOv2 cosine similarity ≥ 0.90 (8 dihedral views) |
| `particiones_v1.csv` | Partitions used for Amrapali, MangoDHDS, SenMango and SenMango-NB (train / val / test, purge flag, similarity group, task membership) |
| `particiones_v2.csv` | Final partitions: as v1, with MangoFruitBD regrouped so that all crops of one photograph fall in the same subset |
| `particiones_fondo_pareado.csv` | Matched background control: SenMango and SenMango-NB restricted to the same photographs with identical splits |
| `pares_senmango_pixeles.csv` | Pixel-correlation matching of each SenMango-NB image to its original SenMango photograph |
| `threshold_check_pairs.csv` | Blind visual check of 120 pairs in six similarity bands (same photograph / same fruit, other shot / different fruit) |
| `embeddings_dinov2.npz`, `emb_referencias.npz` | DINOv2 ViT-S/14 embeddings (row = `id` in the manifest) and of the 32 reference crops |
| `recortes_referencias.csv` | Reference crops and their disease class |
| `ablation_pairs.csv` | 15-epoch versus 30-epoch ablation (T5, MangoDHDS) |

### `archives/`

| File | Content |
|---|---|
| `runs_T5.zip`, `runs_T3A.zip`, `runs_T3B.zip` | For every task, source, architecture and seed: `metrics.json`, `history.csv`, `cross_source_metrics.json` and per-image predictions with class probabilities on validation, test and every other dataset; hyperparameter-search trials and selected hyperparameters; efficiency measurements |
| `runs_background_control.zip` | Same for the matched background control (SenMango versus SenMango-NB) |
| `gradcam_per_image.zip` | Grad-CAM focus (fraction of the map inside the fruit mask, peak location) for every evaluated image, and mask quality flags |

Model weights (400 checkpoints) are not included because of their size; they are available from the corresponding author on request.

### Note on language

Some file names, column names and code comments are in Spanish, as used in the authors' working pipeline; they were kept unchanged so that the scripts, which import and call each other by name, run exactly as in the study. Main terms: *auditoría* = audit; *particiones* = partitions; *manifiesto limpio* = clean manifest; *pares* = image pairs; *mantener* = kept (1) or excluded (0); *motivo_exclusion* = reason for exclusion; *clase* = class; *grupo_fruto* = similarity group; *purgado* = purged from validation/test; *recortes / referencias* = crops / reference images; *fondo pareado* = matched background control; *pares_umbral* = threshold-check pairs (*misma_foto* = same photograph, *mismo_fruto_otra_toma* = same fruit, other shot, *frutos_distintos* = different fruits); *mascaras* = masks; *foco_por_imagen* = Grad-CAM focus per image; *semillas* = seeds; *resultados* = results; *datos* = data.

---

## Reproduce the analysis without retraining

Python ≥ 3.10.

```bash
pip install -r requirements.txt
mkdir -p work/runs work/runs_background_control work/gradcam
for t in T5 T3A T3B; do unzip -q archives/runs_$t.zip -d work/runs; done
unzip -q archives/runs_background_control.zip -d work/runs_background_control
unzip -q archives/gradcam_per_image.zip -d work/gradcam

python code/6_analysis/all_summary.py work/runs          # work/runs/all_runs_targets.csv, validation_predictiveness.csv
python code/6_analysis/analysis.py                      # work/out/: facts.json, tables, figures
python code/6_analysis/analysis2.py                     # work/out/: calibration, efficiency, Table A1, supplementary figures
python code/6_analysis/gradcam_stats.py work/gradcam/gradcam_main
python code/6_analysis/revision_analyses.py             # work/out/revision/
python code/6_analysis/revision2_analyses.py            # work/out/revision2/
```

On Windows, replace the `for` loop by three `unzip` commands, or extract the archives with the file explorer into the same folders.

---

## Rebuild everything from the images

The scripts were run on Windows 11 with an NVIDIA RTX A5000 (24 GB), PyTorch 2.14 (CUDA 13.2), timm 1.0.30 and Optuna 5.0. Paths are set at the top of each script (the project folder is `C:\proyectos\fruit_classifier`, with the scripts in `codigo\` and the data in `datos\`).

1. **Audit** – `code/1_audit/auditoria_mango_v4.py`. Two images are treated as copies if (pHash ≤ 4 and DINOv2 ≥ 0.90) or (DINOv2 ≥ 0.95 and pHash ≤ 16); copies are joined with union-find, the highest-resolution image is kept, and a group with conflicting labels is removed entirely. SenMango and SenMango-NB are not compared with each other (they are two versions of the same photographs). Output: `manifiesto_limpio_v2.csv`, `pares_v4.csv`, images resized to 512 px.
2. **Partitions** – `code/2_partitions/hacer_particiones.py`. Images linked by DINOv2 ≥ 0.95 within a dataset form one group (a proxy for the same fruit or photograph, not a confirmed identity); `StratifiedGroupKFold` (5 folds, seed 42) assigns fold 0 to test, fold 1 to validation and the rest to training; validation and test images with DINOv2 ≥ 0.92 to a training image (or test images to a validation image) are purged. `code/5_revision/revision_mango.py partitions` then regroups MangoFruitBD by photograph (`particiones_v2.csv`).
3. **Training** – `code/3_training/train_mango.py --experiments all` (Optuna, 12 trials per architecture and source; selection by mean validation macro F1 over the last 5 epochs; final training with seeds 42, 7, 1234, 2025 and 31415; early stopping on validation loss; each checkpoint is evaluated on every other dataset). The MangoFruitBD (T3B) runs and the matched background control are produced by `code/5_revision/revision_mango.py train`.
4. **Grad-CAM** – `code/4_gradcam/gradcam_mango.py --semillas todas` and `code/5_revision/revision_mango.py gradcam`.
5. **Analysis** – as in the previous section.

---

## Citation

If you use this code or these partitions, please cite the article above (the full reference will be added on publication).

## Licence

Code: MIT (see `LICENSE`). Tables and partitions in `data/` and `archives/`: CC BY 4.0. The images belong to the authors of each dataset and are not redistributed here.

## Use of AI tools

Parts of the code were written with the assistance of Claude (Anthropic). The authors reviewed, ran and validated all code and take full responsibility for it.

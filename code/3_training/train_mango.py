# -*- coding: utf-8 -*-
"""
Mango fruit diseases: cross-source benchmark of 8 architectures.

Reuses train.py of AddSubLab-8 WITHOUT modifying it (same search, seeds,
augmentation, schedule, early stopping, and metrics). This file only changes:
  - where the data come from: particiones_v1.csv (one task and one SOURCE
    dataset per experiment; train / validation / test of that source);
  - an extra step after each final run: the best checkpoint is evaluated on
    every OTHER dataset (cross-source test), and the per-image predictions are
    saved for the statistical analysis.

Model selection (hyperparameters and best epoch) uses ONLY the validation split
of the source dataset. The other datasets are never seen until the final test.

Usage (from C:\\proyectos\\fruit_classifier):
    python codigo\\train_mango.py --experiments T5:Amrapali,T5:MangoDHDS
    python codigo\\train_mango.py --experiments all
    python codigo\\train_mango.py --experiments T5:Amrapali --check     (data only)
    python codigo\\train_mango.py --experiments T5:MangoDHDS --ablation
        (30 epochs without early stopping, 8 models x 5 seeds, saved in
         resultados/<task>/<source>/ablation_30_epochs/; main results unchanged)

Outputs: resultados/<task>/<source>/  with the same structure as AddSubLab-8,
plus, in each training/<model>/seed_<s>/:
    target_<dataset>_predictions.csv and cross_source_metrics.json
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import train as T          # train.py of AddSubLab-8, unchanged

REPO = Path(__file__).resolve().parent.parent          # C:\proyectos\fruit_classifier
DATA_DIR = REPO / "datos"
IMAGES_DIR = DATA_DIR / "mango_512"
SPLITS_CSV = DATA_DIR / "particiones_v1.csv"
RESULTS_DIR = REPO / "resultados"

TASKS = {
    "T5":  ["healthy", "anthracnose", "stem_end_rot", "scab", "bacterial_canker"],
    "T3A": ["healthy", "anthracnose", "stem_end_rot"],
    "T3B": ["healthy", "anthracnose", "scab"],
}
SOURCES = {
    "T5":  ["Amrapali", "MangoDHDS"],
    "T3A": ["Amrapali", "MangoDHDS", "SenMango", "SenMango_bg"],
    "T3B": ["Amrapali", "MangoDHDS", "MangoFruitBD"],
}
ORDER = [("T5", s) for s in SOURCES["T5"]] + [("T3A", s) for s in SOURCES["T3A"]] + \
        [("T3B", s) for s in SOURCES["T3B"]]
# The two SenMango versions are the same photographs: never test one on the other.
SAME_PHOTOS = {"SenMango": "SenMango_bg", "SenMango_bg": "SenMango"}

# Same protocol as AddSubLab-8. The duration ablation is off by default; --ablation
# turns it on for all models and seeds.
T.ABLATION_MODELS = []
T.EXPECTED_IMAGES = {}

ABBREV = {"healthy": "Healthy", "anthracnose": "Anthracnose", "stem_end_rot": "Stem-end rot",
          "scab": "Scab", "bacterial_canker": "Bacterial canker"}


def experiment_data(task, source):
    """{split: (files, labels)} for one experiment, the class list and a summary."""
    classes = TASKS[task]
    idx = {c: i for i, c in enumerate(classes)}
    p = pd.read_csv(SPLITS_CSV)
    p = p[p.clase.isin(classes)]
    src = p[p.dataset == source]
    data = {}
    for split, name in (("train", "train"), ("validation", "val"), ("test", "test")):
        s = src[src.split == name]
        if name != "train":
            s = s[s.purgado == 0]          # near-duplicates of training images excluded
        s = s.sort_values("archivo_512")
        data[split] = (s.archivo_512.tolist(), s.clase.map(idx).to_numpy(np.int64))
    # Cross-source targets: every other dataset, all its images of the task classes
    # (the model never saw them, so the split they belong to is irrelevant).
    for d in sorted(p.dataset.unique()):
        if d == source or SAME_PHOTOS.get(source) == d:
            continue
        s = p[p.dataset == d].sort_values("archivo_512")
        data[f"target_{d}"] = (s.archivo_512.tolist(), s.clase.map(idx).to_numpy(np.int64))
    rows = []
    for split, (files, labels) in data.items():
        cnt = np.bincount(labels, minlength=len(classes))
        rows.append({"split": split, "images": len(files),
                     **{c: int(n) for c, n in zip(classes, cnt)}})
    return data, classes, pd.DataFrame(rows)


def configure(task, source):
    data, classes, summary = experiment_data(task, source)
    T.set_paths(dataset=IMAGES_DIR, output=RESULTS_DIR / task / source)
    T.NUM_CLASSES = len(classes)
    T.CACHE = T.MemoryCache()               # never reuse images of another experiment

    def list_dataset():
        problems = [f"{s}: class without images" for s, (f, y) in data.items()
                    if s in ("train", "validation", "test")
                    and len(np.unique(y)) < len(classes)]
        return data, classes, problems

    def write_classes_file(_classes):
        T.save_csv(T.OUTPUT_DIR / "classes.csv",
                   [{"class_id": i, "class_folder": c, "class_name": ABBREV[c],
                     "abbreviation": ABBREV[c]} for i, c in enumerate(classes, start=1)])
        T.save_csv(T.OUTPUT_DIR / "experiment_data.csv", summary.to_dict("records"))
        T.save_json(T.OUTPUT_DIR / "experiment.json",
                    {"task": task, "source": source, "classes": classes,
                     "splits_file": str(SPLITS_CSV),
                     "targets": [s[7:] for s in data if s.startswith("target_")]})

    T.list_dataset = list_dataset
    T.write_classes_file = write_classes_file
    return data, classes, summary


# ----------------------------------------------------------------------------- cross-source
_original_final_training = T.final_training


def final_training_with_targets(key, cfg, hp, seed, *args, **kwargs):
    final = _original_final_training(key, cfg, hp, seed, *args, **kwargs)
    base = kwargs.get("base_folder", "training")
    folder = T.OUTPUT_DIR / base / key / f"seed_{seed}"
    out = folder / "cross_source_metrics.json"
    if out.exists():
        return final
    data, classes, _ = T.list_dataset()
    targets = [s for s in data if s.startswith("target_")]
    device = T.get_device()
    model = T.create_model(key, device, pretrained=False)
    ck = T.torch.load(folder / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    mean = T.torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = T.torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    res = {"model": key, "seed": seed, "best_epoch": final["best_epoch"],
           "source_test_f1_macro": final["test_metrics"]["f1_macro"],
           "source_val_f1_macro": final["validation_metrics"]["f1_macro"], "targets": {}}
    for split in targets:
        imgs, y, files = T.CACHE.get(cfg, split)
        ev = T.evaluate(model, imgs, y, mean, std, device)
        present = sorted(np.unique(y).tolist())
        met = T.full_metrics(ev["probs"], y, classes)
        # macro F1 over the classes present in the target (all of them in the
        # task's own datasets; fewer in the extra datasets)
        from sklearn.metrics import f1_score
        met["f1_macro_present_classes"] = float(f1_score(y, ev["pred"], labels=present,
                                                         average="macro", zero_division=0))
        met["classes_present"] = [classes[i] for i in present]
        T.save_predictions(folder / f"{split}_predictions.csv", files, y, ev["probs"], classes)
        res["targets"][split[7:]] = met
        T.log.info(f"    -> {split[7:]:<14} acc {met['accuracy']:.4f}  "
                   f"f1 {met['f1_macro_present_classes']:.4f}  ({len(y)} images)")
    T.save_json(out, res)
    del model
    T.gc.collect()
    if device.type == "cuda":
        T.torch.cuda.empty_cache()
    return final


T.final_training = final_training_with_targets


# ----------------------------------------------------------------------------- main
def parse_experiments(text):
    if text.strip().lower() == "all":
        return ORDER
    out = []
    for item in text.split(","):
        task, source = item.strip().split(":")
        if task not in TASKS or source not in SOURCES[task]:
            raise SystemExit(f"Unknown experiment {item}. Options: "
                             + ", ".join(f"{t}:{s}" for t, s in ORDER))
        out.append((task, source))
    return out


def main():
    ap = argparse.ArgumentParser(description="Cross-source mango benchmark.")
    ap.add_argument("--experiments", default="T5:Amrapali,T5:MangoDHDS",
                    help="comma-separated task:source list, or 'all'")
    ap.add_argument("--ablation", action="store_true",
                    help="also run the 30-epoch ablation (all models and seeds)")
    ap.add_argument("--check", action="store_true",
                    help="only print the images per split and class; no training")
    a = ap.parse_args()
    exps = parse_experiments(a.experiments)
    if a.ablation:
        T.ABLATION_MODELS = list(T.MODELS)
        T.ABLATION_SEEDS = list(T.SEEDS)
    for task, source in exps:
        print(f"\n######## {task} | source: {source}")
        data, classes, summary = configure(task, source)
        print(summary.to_string(index=False))
        missing = [f for f, _ in [(x, 0) for s in data.values() for x in s[0]]
                   if not (IMAGES_DIR / f).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} images not found in {IMAGES_DIR}, "
                             f"e.g. {missing[0]}")
        if a.check:
            continue
        try:
            T.main()
        finally:
            T.block_sleep(False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again to continue.")

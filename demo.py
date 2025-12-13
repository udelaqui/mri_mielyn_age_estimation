import sys
import os
import argparse
from pathlib import Path
from argparse import Namespace
import inspect
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score

# -----------------------------
# Paths / imports (repo layout)
# -----------------------------
ROOT = Path(__file__).resolve().parent
MYELINAGE_ROOT = ROOT / "MyelinAge"
if str(MYELINAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(MYELINAGE_ROOT))

from classifier.lit_classifier_diag import LitClassifierDiag
from classifier.datasets_diag import NiftiDatasetDiag
from classifier.transformations import get_transforms


# -----------------------------
# Reproducibility
# -----------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Weights for diagnosis sampling
# -----------------------------
def make_inverse_freq_weights(diag_labels: np.ndarray) -> np.ndarray:
    diag_labels = np.asarray(diag_labels)
    unique, counts = np.unique(diag_labels, return_counts=True)
    freq = dict(zip(unique.tolist(), counts.tolist()))
    return np.array([1.0 / freq[int(d)] for d in diag_labels], dtype=np.float64)


# -----------------------------
# 5-fold CV split (deterministic)
# -----------------------------
def make_folds(subjects, labels, diag_labels, n_folds=5, seed=0):
    subjects = np.asarray(subjects)
    labels = np.asarray(labels)
    diag_labels = np.asarray(diag_labels)

    idx = np.arange(len(subjects))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    folds = np.array_split(idx, n_folds)
    out = []
    for f in range(n_folds):
        val_idx = folds[f]
        train_idx = np.concatenate([folds[i] for i in range(n_folds) if i != f])

        out.append(dict(
            train_subj=subjects[train_idx],
            train_lab=labels[train_idx],
            train_diag=diag_labels[train_idx],
            val_subj=subjects[val_idx],
            val_lab=labels[val_idx],
            val_diag=diag_labels[val_idx],
        ))
    return out


# -----------------------------
# Build hparams exactly like transformations.py expects
# -----------------------------
def build_transform_hparams(num_classes=5):
    # EXACT list from transformations.py __main__
    hparam_keys = [
        "daug_prob", "daug_zoom", "daug_elastic", "daug_shift", "daug_scale", "daug_contrast",
        "daug_noise", "daug_smooth", "daug_rotate", "daug_flip", "daug_scale_itensity",
        "daug_random_erasing", "daug_re_area", "daug_re_count", "daug_re_mode", "clip",
        "clip_low", "clip_high", "normalize", "norm_channel_wise", "norm_global",
        "norm_ignore_zero", "daug_bias_field", "daug_sharpen", "daug_histogram_shift",
        "daug_gibbs_noise", "daug_spike_noise", "daug_cutout", "daug_posterize"
    ]
    hp = Namespace(**{k: 0 for k in hparam_keys})

    # Match your 2D training style (fast + stable for demo)
    hp.dim = 2
    hp.crop_size = (170, 170)   # 2D crop used by get_slices_from_3D_img + MONAI crops
    hp.daug_prob = 0.0          # keep augmentations OFF for demo stability/speed

    # MRI-style normalization (avoids global_mean/std requirements)
    hp.normalize = 1
    hp.norm_global = 0
    hp.norm_channel_wise = 1
    hp.norm_ignore_zero = 0
    hp.clip = 0

    # Dataset kwargs (must match NiftiDataset signature/types!)
    dataset_kwargs = dict(
        dim=2,                       # IMPORTANT: int 2, not "2D"
        nr_slices=1,
        multi_orientation=0,
        crop_size=hp.crop_size,
        slice_subset=0,
        img_files=["t1.nii.gz", "t2.nii.gz"],
        loss="ce",
        nr_classes=num_classes,
        deterministic=True,
        tiles=False,
        tta_nr=1,
        tiles_subsample=3,
        tiles_start=4,
        zoom=[1.0, 1.0, 1.0],
        slice_orientation="z",
        unpack_to_npy=True,
    )
    return hp, dataset_kwargs


# -----------------------------
# Instantiate LitClassifierDiag robustly (signature-safe)
# -----------------------------
import inspect

def build_model(num_classes: int, use_diag_conditioning: bool, lr: float, batch_size: int):
    # Demo setup: 2 modalities (T1,T2) × 1 slice = 2 channels
    nr_channels = 2

    # IMPORTANT: your LitClassifierDiag expects these to exist in self.hparams immediately
    return LitClassifierDiag(
        # core task setup
        nr_classes=num_classes,
        nr_classes_config=num_classes,   # torchmetrics wants this
        loss="ce",
        dim=2,

        # input channels
        nr_channels=nr_channels,

        # model choice (this should match your SLURM `-m tf_efficientnet_b0_ns`)
        model="tf_efficientnet_b0_ns",

        # regularization / pretraining flags used in __init__
        dropout=0.0,
        pretrain=1,                      # load local weights (your code loads from MyelinAge/weights)

        # optimizer hparams (may be used elsewhere)
        lr=lr,
        batch_size=batch_size,

        # diagnosis conditioning flags
        use_diag_conditioning=use_diag_conditioning,
        diag_nr_classes=7,               # your meta-classes 0..6

        # a few safe extras that might be referenced elsewhere in the Lightning module
        weight_decay=0.0,
    )

# -----------------------------
# Train + evaluate one fold
# -----------------------------
def train_and_eval_fold(fold_data, mode, data_root: Path, epochs: int, batch_size: int, lr: float):
    use_sampling = mode in ("sampling", "both")
    use_conditioning = mode in ("conditioning", "both")

    device = torch.device("cpu")

    # Transforms + dataset kwargs
    hp_tf, dataset_kwargs = build_transform_hparams(num_classes=5)
    tfs_train, tfs_val = get_transforms(hp_tf)

    ds_train = NiftiDatasetDiag(
        data_root,
        fold_data["train_subj"],
        fold_data["train_lab"],
        transform=tfs_train,
        diag_labels=fold_data["train_diag"],
        **dataset_kwargs
    )
    ds_val = NiftiDatasetDiag(
        data_root,
        fold_data["val_subj"],
        fold_data["val_lab"],
        transform=tfs_val,
        diag_labels=fold_data["val_diag"],
        **dataset_kwargs
    )

    if use_sampling:
        w = make_inverse_freq_weights(fold_data["train_diag"])
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        loader_train = DataLoader(ds_train, batch_size=batch_size, sampler=sampler, num_workers=0)
    else:
        loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=0)

    loader_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=0)

    # Model
    model = build_model(num_classes=5, use_diag_conditioning=use_conditioning, lr=lr, batch_size=batch_size)
    model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # --- training loop (short, demo-friendly) ---
    for _ in range(epochs):
        for x, y, diag in loader_train:
            x = x.to(device)
            y = y.to(device)
            diag = diag.to(device)

            optimizer.zero_grad()

            # Forward: use backbone + optional diag conditioning (same logic as your eval script)
            logits = model.backbone(x)
            if use_conditioning:
                logits = model._apply_diag_conditioning(logits, diag)

            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

    # --- evaluation ---
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for x, y, diag in loader_val:
            x = x.to(device)
            diag = diag.to(device)

            logits = model.backbone(x)
            if use_conditioning:
                logits = model._apply_diag_conditioning(logits, diag)

            y_hat = torch.argmax(logits, dim=1).cpu().numpy()
            preds.append(y_hat)
            trues.append(np.asarray(y))

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "sampling", "conditioning", "both"], default="baseline")
    parser.add_argument("--epochs", type=int, default=2, help="Keep small for demo (e.g., 1–3).")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    print(f"=== Running demo in mode: {args.mode} ===")

    data_dir = ROOT / "demo_dataset"
    data_root = data_dir / "subjects"

    # CSV is semicolon-separated
    meta = pd.read_csv(data_dir / "meta_training.csv", sep=";")

    subjects = meta["image_id"].astype(str).values
    labels = meta["myelin_class"].astype(int).values
    diag_labels = meta["meta_class"].astype(int).values

    # Preflight check: confirm a sample subject has expected files
    sample = subjects[0]
    subj_dir = data_root / sample
    for f in ("t1.nii.gz", "t2.nii.gz"):
        if not (subj_dir / f).exists():
            raise RuntimeError(
                f"Demo subject '{sample}' is missing {f} in {subj_dir}.\n"
                f"Found: {[p.name for p in subj_dir.iterdir()]}"
            )

    folds = make_folds(subjects, labels, diag_labels, n_folds=5, seed=args.seed)

    fold_acc, fold_f1 = [], []
    for i, fd in enumerate(folds):
        print(f"\n--- Fold {i} ---")
        acc, f1 = train_and_eval_fold(
            fold_data=fd,
            mode=args.mode,
            data_root=data_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        print(f"Fold {i}: acc={acc:.3f}, macro-F1={f1:.3f}")
        fold_acc.append(acc)
        fold_f1.append(f1)

    fold_acc = np.array(fold_acc)
    fold_f1 = np.array(fold_f1)

    print("\n=== Summary over 5 folds ===")
    print(f"Accuracy: mean={fold_acc.mean():.3f}, std={fold_acc.std():.3f}")
    print(f"Macro-F1: mean={fold_f1.mean():.3f}, std={fold_f1.std():.3f}")
    print("\nDemo completed.")


if __name__ == "__main__":
    main()

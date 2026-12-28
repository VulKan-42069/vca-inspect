"""Supervised ConvNeXt-Tiny + Temperature Scaling baseline (trained ONLY on `train_ref`).

Answers the key reviewer question: How does a lightweight task-specific vision
backbone trained on 300 local samples compare against zero-shot compact VLMs
in both in-domain and cross-region / degraded selective prediction?
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .datasets import load_manifest
from .degradations import VCA_VIEWS, apply_field_degradation, apply_vca_view
from .env_guard import enforce_project_caches, project_root
from .schemas import DATASET_TAXONOMIES, InferenceRecord, InspectionSample

enforce_project_caches()


class _SampleDataset(Dataset):
    def __init__(self, samples: list[InspectionSample], letters: list[str], tfm, root: Path):
        self.samples = samples
        self.letter_to_idx = {k: i for i, k in enumerate(letters)}
        self.tfm = tfm
        self.root = root

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        with Image.open(self.root / s.image_path) as im:
            x = self.tfm(im.convert("RGB"))
        y = self.letter_to_idx[s.label_letter]
        return x, y


def train_and_evaluate_convnext(
    dataset: str,
    out_jsonl: Path,
    degradations: list[tuple[str, int]] = (("clean", 0),),
    epochs: int = 12,
    lr: float = 2e-4,
    batch_size: int = 24,
    seed: int = 2026,
) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = project_root()
    samples = load_manifest(root / "data" / "manifests" / f"{dataset}_manifest.csv")
    tax = DATASET_TAXONOMIES[dataset]
    letters = list(tax.keys())
    num_classes = len(letters)

    train_s = [s for s in samples if s.split == "train_ref"]
    cal_s = [s for s in samples if s.split == "cal"]
    eval_s = [s for s in samples if s.split in ("cal", "test_id", "test_ood")]

    train_tfm = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    train_loader = DataLoader(
        _SampleDataset(train_s, letters, train_tfm, root),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    cal_loader = DataLoader(
        _SampleDataset(cal_s, letters, eval_tfm, root),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=num_classes)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

    # Fit scalar temperature T strictly on `cal` via NLL minimization
    model.eval()
    cal_logits_list, cal_y_list = [], []
    with torch.inference_mode():
        for xb, yb in cal_loader:
            cal_logits_list.append(model(xb.to(device)).cpu().numpy())
            cal_y_list.append(yb.numpy())
    cal_logits = np.concatenate(cal_logits_list, axis=0)
    cal_y = np.concatenate(cal_y_list, axis=0)

    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = cal_logits / t
        scaled -= scaled.max(axis=1, keepdims=True)
        log_p = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        return float(-np.mean(log_p[np.arange(len(cal_y)), cal_y]))

    opt_res = minimize(_nll, x0=np.array([0.0]), method="Nelder-Mead")
    temp = float(np.clip(np.exp(opt_res.x[0]), 0.25, 10.0))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    # Warm-up 1 batch so CUDA timing is clean
    with torch.inference_mode():
        _ = model(torch.zeros((len(VCA_VIEWS), 3, 224, 224), device=device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    with out_jsonl.open("w", encoding="utf-8") as fout:
        for s in eval_s:
            with Image.open(root / s.image_path) as base_im:
                base_rgb = base_im.convert("RGB")
            for dname, sev in degradations:
                deg_img = apply_field_degradation(base_rgb, s.sample_id, dname, sev)
                tensors = torch.stack([eval_tfm(apply_vca_view(deg_img, vw)) for vw in VCA_VIEWS], dim=0).to(device)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    logits_batch = model(tensors).float() / temp
                    log_probs_batch = torch.log_softmax(logits_batch, dim=-1).cpu().numpy()
                    probs_batch = np.exp(log_probs_batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
                else:
                    peak_vram = 0.0
                lat_per_view_ms = ((time.perf_counter() - t0) * 1000.0) / float(len(VCA_VIEWS))

                for vi, vw in enumerate(VCA_VIEWS):
                    log_probs = log_probs_batch[vi]
                    probs = probs_batch[vi]
                    pred_idx = int(np.argmax(probs))
                    pred_letter = letters[pred_idx]
                    sorted_p = np.sort(probs)[::-1]
                    margin = float(sorted_p[0] - sorted_p[1])
                    ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / math.log(num_classes))

                    rec = InferenceRecord(
                        sample_id=s.sample_id,
                        dataset=s.dataset,
                        region=s.region,
                        split=s.split,
                        degradation=dname,
                        severity=sev,
                        view_id=vw,
                        model_id="convnext_tiny_temp_scaled",
                        backend="pytorch_cnn",
                        quantization="fp32",
                        prompt_mode="direct",
                        label_letter=s.label_letter,
                        label_code=s.label_code,
                        all_label_codes=s.all_label_codes,
                        pred_letter=pred_letter,
                        pred_code=tax[pred_letter]["code"],
                        raw_text=pred_letter,
                        verbalized_conf=None,
                        option_logprobs={k: float(v) for k, v in zip(letters, log_probs)},
                        option_probs={k: float(v) for k, v in zip(letters, probs)},
                        top1_prob=float(sorted_p[0]),
                        margin=margin,
                        norm_entropy=ent,
                        latency_ms=lat_per_view_ms,
                        peak_vram_mb=peak_vram,
                    )
                    fout.write(json.dumps(rec.to_dict()) + "\n")

    return {"temperature": temp, "train_samples": float(len(train_s)), "eval_samples": float(len(eval_s))}

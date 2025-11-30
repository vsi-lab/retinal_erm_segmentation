import math
import os, json, glob
import time

import numpy as np
import torch
from typing import Dict

from torch.utils.data import DataLoader

from data_utils.file_utils import clean_or_make
from .dataset import SegPairDataset, build_augmentor_from_cfg
from models.models import _build_model_from_cfg
from .train import dice_per_channel
from .train import _select_device, _bfscore
from .pred_qual_dump import _qual_dump

import cv2

def dice_per_channel_hard(pb, gb, eps=1e-6):
    # pb, gb: (N,C,H,W) in {0,1}
    num = 2.0 * (pb * gb).sum(dim=(0,2,3))
    den = pb.sum(dim=(0,2,3)) + gb.sum(dim=(0,2,3)) + eps
    return (num / den).detach().cpu().numpy()


def _device():
    if _select_device is not None:
        return _select_device("auto")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _find_best_ckpt(cfg: Dict) -> str:
    """
    Finds the last training runs by time and picks the best checkpoint in that run.
    """
    t = cfg["train"]
    base = t.get("out_dir", t.get("save_dir", "{work_root}/{run_id}/training")).format(**cfg)
    pats = [os.path.join(base, "**", "ckpts", "best.pt"), os.path.join(base, "ckpts", "best.pt")]
    cands = []
    for p in pats: cands.extend(glob.glob(p, recursive=True))
    if not cands:
        raise FileNotFoundError(f"No best.pt under {base}")
    cands.sort(key=lambda p: os.path.getmtime(p))
    return cands[-1]

def _fallback_dump(out_dir, idx, logits, gts, imgs, class_names, cfg=None):
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        pr = (torch.sigmoid(logits[0]) > 0.5).float().cpu().numpy()  # C,H,W
    gt = (gts[0].detach().cpu().numpy() > 0.5).astype(np.uint8)

    img = imgs[0].detach().float().cpu()
    if img.shape[0] == 1:
        img = img.repeat(3, 1, 1)
    rgb = (img.clamp(0,1) * 255).byte().permute(1,2,0).numpy()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    colors = {"ERM": (0,255,0), "Forceps": (0,165,255), "Light tool": (255,255,0)}
    def edges(mask01):
        m = (mask01.astype(np.uint8) * 255)
        e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8)) > 0
        return e

    def overlay_edges(base, mask01, col):
        out = base.copy()
        e = edges(mask01)
        c = np.zeros_like(out); c[:] = col
        out[e] = (0.85 * c[e] + 0.15 * out[e]).astype(np.uint8)
        return out

    t_gt = bgr.copy()
    t_pr = bgr.copy()
    for ci, name in enumerate(class_names):
        col = colors.get(name, (200,200,200))
        t_gt = overlay_edges(t_gt, gt[ci], col)
        t_pr = overlay_edges(t_pr, pr[ci], col)

    panel = np.concatenate([bgr, t_gt, t_pr], axis=1)
    cv2.imwrite(os.path.join(out_dir, f"sample_{idx:04d}.png"), panel)


def run(cfg: Dict, split: str = "test", save_previews: int = 20, chk_pt: str = None) -> Dict[str, float]:
    """
    Evaluate on a split. Returns dict of per-class Dice (all-frames).
    Also prints/saves:
      • present-only Dice (ignoring frames where a class is absent),
      • per-class FP-rate on GT-absent frames (>= fp_min_pixels),
      • ERM Boundary-F1 for both 'all' and 'present-only' (using same thresholds).
    """
    # --- helpers (local; avoid cross-file deps) ---
    def _nan_to_none(x: float | None):
        if x is None:
            return None
        try:
            return None if (x != x) else float(x)  # NaN check via x!=x
        except:
            return None

    def _dice_soft(pb: torch.Tensor, gb: torch.Tensor, eps: float = 1e-6) -> float:
        # pb, gb: (N,H,W) or (M,H,W) floats in [0,1]
        num = 2.0 * (pb * gb).sum()
        den = (pb * pb).sum() + (gb * gb).sum() + eps
        return float((num / den).cpu())

    def _bf_all_definition(p_bin: np.ndarray, g_bin: np.ndarray, tol_px: int) -> float:
        """
        'All-frames' BF1:
          - empty pred & empty GT  → 1.0
          - empty pred & non-empty GT, or non-empty pred & empty GT → 0.0
          - both non-empty → standard boundary F1.
        """
        has_p = bool(p_bin.any())
        has_g = bool(g_bin.any())
        if not has_p and not has_g:
            return 1.0
        if not has_p and has_g:
            return 0.0
        if has_p and not has_g:
            return 0.0
        # both present
        return _bfscore(p_bin, g_bin, tol_px)

    # --- config & data ---
    t = cfg["train"]
    use_binary = bool(t.get("use_binary_masks", False))
    class_names = [t.get("binary_class_name", "ERM")] if use_binary else t.get("class_names")
    out_ch = 1 if use_binary else len(class_names)
    erm_idx = 0 if use_binary else class_names.index("ERM")

    tol_px = int(cfg.get("metrics", {}).get("boundary_tol_px", 2))
    thr_list = cfg.get("metrics", {}).get("thresholds", [0.5] * out_ch)
    if len(thr_list) != out_ch:
        # pad/trim to length out_ch for safety
        thr_list = (list(thr_list) + [0.5] * out_ch)[:out_ch]
    fp_min_pixels = int(cfg.get("metrics", {}).get("fp_min_pixels", 50))

    run_root = os.path.join(cfg["work_root"], cfg["run_id"])
    split_txt = os.path.join(run_root, "splits", f"{split}.txt")

    ds = SegPairDataset(
        cfg,
        split_txt=split_txt,
        transform=build_augmentor_from_cfg(cfg, for_val=True, target_sz=cfg["resize"]["target_size"]),
        for_val=True,
    )
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=int(t.get("num_workers", 4)))

    device = _device()
    model = _build_model_from_cfg(cfg, out_ch).to(device)

    if not chk_pt:
        ckpt = _find_best_ckpt(cfg)
    else:
        ckpt = chk_pt
    print(f"Using checkpoint: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    # base_out_dir = os.path.join(run_root, "eval", time.strftime("%Y%m%d_%H%M%S"))
    base_out_dir = os.path.join(run_root, "eval", t.get("model"))
    clean_or_make(base_out_dir)
    previews_dir = os.path.join(base_out_dir, "qual")
    os.makedirs(previews_dir, exist_ok=True)

    # accumulators
    dices_batches = []     # classic all-frames soft Dice per batch
    probs_list = []        # to build present-only & FP metrics (concatenate later)
    gts_list = []

    with torch.no_grad():
        s_idx = 0
        for batch in dl:
            imgs = batch["image"].to(device)
            gts  = batch["mask"].to(device)

            out = model(imgs)
            logits = out[0] if isinstance(out, (tuple, list)) else out

            # classic batch Dice (all frames; same as before)
            dices_batches.append(dice_per_channel(logits, gts))

            # stash for present-only/FP/BF metrics
            probs_list.append(torch.sigmoid(logits).cpu())
            gts_list.append(gts.cpu())

            # previews (keep your existing behavior)
            if save_previews and s_idx < save_previews:
                if _qual_dump is not None:
                    _qual_dump(previews_dir, s_idx, logits, gts, imgs, class_names, cfg, img_paths=batch.get("image_path"))
                else:
                    _fallback_dump(previews_dir, s_idx, logits, gts, imgs, class_names, cfg)
                s_idx += 1

    # === All-frames Dice (unchanged semantics) ===
    if dices_batches:
        dices_all = np.stack(dices_batches, 0).mean(0)  # per-class
        mean_dice_all = float(dices_all.mean())
    else:
        dices_all = np.zeros((out_ch,), dtype=np.float32)
        mean_dice_all = 0.0

    # === Present-only Dice + FP-rate + BF1 ===
    if probs_list:
        probs_all = torch.cat(probs_list, dim=0)   # (N,C,H,W)
        gts_all   = torch.cat(gts_list,   dim=0)   # (N,C,H,W)

        # thresholds per class
        thr = torch.tensor(thr_list, device=probs_all.device, dtype=probs_all.dtype).view(1, -1, 1, 1)
        pr_bin = (probs_all > thr).float()
        gt_bin = (gts_all > 0.5).float()

        # present-only soft Dice
        present_dice = np.full((out_ch,), np.nan, dtype=np.float32)
        for c in range(out_ch):
            present_mask = gt_bin[:, c].any(dim=(1, 2))
            if present_mask.any():
                p = probs_all[present_mask, c]
                g = gts_all[present_mask, c]
                present_dice[c] = _dice_soft(p, g)

        present_mean = float(np.nanmean(present_dice)) if not np.all(np.isnan(present_dice)) else float("nan")

        # FP-rate on GT-absent frames (per class)
        fp_rate = np.full((out_ch,), np.nan, dtype=np.float32)
        for c in range(out_ch):
            neg_mask = ~gt_bin[:, c].any(dim=(1, 2))
            if neg_mask.any():
                pos_pix = pr_bin[neg_mask, c].sum(dim=(1, 2))  # per-image pixel count
                fp_rate[c] = float((pos_pix > fp_min_pixels).float().mean().cpu())

        # ERM Boundary-F1 (both definitions) using SAME thresholds
        bf_all_vals, bf_present_vals = [], []
        erm_thr = float(thr.view(-1)[erm_idx].cpu())
        p_maps = (probs_all[:, erm_idx] > erm_thr).float().cpu().numpy().astype(np.uint8)
        g_maps = (gts_all[:,   erm_idx] > 0.5).float().cpu().numpy().astype(np.uint8)
        for i in range(p_maps.shape[0]):
            bfa = _bf_all_definition(p_maps[i], g_maps[i], tol_px)
            if bfa is not None:
                bf_all_vals.append(bfa)
            if g_maps[i].any():
                bfp = _bfscore(p_maps[i], g_maps[i], tol_px)
                if bfp is not None:
                    bf_present_vals.append(bfp)

        erm_bf_all     = float(np.mean(bf_all_vals))     if bf_all_vals     else None
        erm_bf_present = float(np.mean(bf_present_vals)) if bf_present_vals else None
    else:
        present_dice = np.full((out_ch,), np.nan, dtype=np.float32)
        present_mean = float("nan")
        fp_rate = np.full((out_ch,), np.nan, dtype=np.float32)
        erm_bf_all = None
        erm_bf_present = None

    # === Console ===
    pcs_all = "  ".join(f"{n}:{float(d):.3f}" for n, d in zip(class_names, dices_all))
    print(f"[eval] {split}_dice(all-frames)={mean_dice_all:.4f}  {pcs_all}  ERM-BF(all) @{tol_px}px:{('NA' if erm_bf_all is None else f'{erm_bf_all:.3f}')}")

    def _fmt_present(v):  # pretty-print NaN as N/A
        return "N/A" if (v != v) else f"{float(v):.3f}"

    pcs_present = "  ".join(f"{n}:{_fmt_present(present_dice[i])}" for i, n in enumerate(class_names))
    print(f"[eval] {split}_dice(present-only)={('nan' if present_mean!=present_mean else f'{present_mean:.4f}')}  {pcs_present}")
    print(f"[eval] ERM-BF(present-only) @{tol_px}px:{('NA' if erm_bf_present is None else f'{erm_bf_present:.3f}')}")

    # present_counts = {n: int((gt_bin[:, i].any(dim=(1, 2))).sum()) for i, n in enumerate(class_names)}
    # only available if we actually built gt_bin above
    if probs_list:
        present_counts = {n: int((gt_bin[:, i].any(dim=(1, 2))).sum()) for i, n in enumerate(class_names)}
        print("        [val GT-present counts] " + " ".join(f"{n}:{present_counts[n]}" for n in class_names))
    else:
        print("        [val GT-present counts] (no samples in split)")


    fps_line = "  ".join(f"{n}:{_fmt_present(fp_rate[i])}" for i, n in enumerate(class_names))
    print(f"[eval] {split}_fp_rate(absent>={fp_min_pixels}px)  {fps_line}")

    # === JSON (make it match the console numbers exactly) ===
    metrics = {
        "split": split,
        "thresholds": {n: thr_list[i] for i, n in enumerate(class_names)},
        "all_frames": {
            "mean_dice": mean_dice_all,
            "per_class_dice": {n: float(dices_all[i]) for i, n in enumerate(class_names)},
            "erm_bf1_all": _nan_to_none(erm_bf_all),
            "boundary_tol_px": tol_px,
        },
        "present_only": {
            "mean_dice": _nan_to_none(present_mean),
            "per_class_dice": {n: _nan_to_none(float(present_dice[i])) for i, n in enumerate(class_names)},
            "erm_bf1_present": _nan_to_none(erm_bf_present),
        },
        "fp_rate_absent": {n: _nan_to_none(float(fp_rate[i])) for i, n in enumerate(class_names)},
    }

    with open(os.path.join(base_out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nEVAL results in {base_out_dir}\n")
    # Return the classic all-frames per-class dict (kept for backward compatibility)
    return {n: float(dices_all[i]) for i, n in enumerate(class_names)}
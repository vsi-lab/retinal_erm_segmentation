import os, json, glob
import numpy as np
import torch
from typing import Dict

from .dataset import SegPairDataset, build_augmentor_from_cfg
from models.models import _build_model_from_cfg
from .train import dice_per_channel
from .train import _select_device, _bfscore
from .pred_qual_dump import _qual_dump

import cv2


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


def run(cfg: Dict, split: str = "test", save_previews: int = 6) -> Dict[str, float]:
    """
    Evaluate on a split. Returns dict of per-class Dice (present-only; see JSON).
    Prints:
      - mean Dice (all-frames)
      - per-class Dice (all-frames)
      - mean Dice (present-only)
      - per-class Dice (present-only)
      - ERM Boundary-F1 (present-only) and (all-frames)
      - FP-rate per class on absent frames (>= fp_min_pixels)
    """
    import time, json, os, numpy as np, torch
    from torch.utils.data import DataLoader

    t = cfg["train"]
    use_binary = bool(t.get("use_binary_masks", False))
    class_names = [t.get("binary_class_name","ERM")] if use_binary else t.get("class_names")
    out_ch = 1 if use_binary else len(class_names)
    erm_idx = 0 if use_binary else class_names.index("ERM")

    # --- thresholds: optional per-class list in cfg.metrics.thresholds ---
    mcfg = cfg.get("metrics", {}) or {}
    thr_cfg = mcfg.get("thresholds", None)
    if thr_cfg is None:
        thr_list = [0.5] * out_ch
    elif isinstance(thr_cfg, (int, float)):
        thr_list = [float(thr_cfg)] * out_ch
    else:
        thr_list = [float(x) for x in thr_cfg] + [0.5] * max(0, out_ch - len(thr_cfg))
    thr_t = None  # lazy tensor on device later

    tol_px = int(mcfg.get("boundary_tol_px", 2))
    fp_min_pixels = int(mcfg.get("fp_min_pixels", 50))

    run_root = os.path.join(cfg["work_root"], cfg["run_id"])
    split_txt = os.path.join(run_root, "splits", f"{split}.txt")

    ds = SegPairDataset(
        cfg,
        split_txt=split_txt,
        transform=build_augmentor_from_cfg(cfg, for_val=True, target_sz=cfg["resize"]["target_size"]),
        for_val=True
    )
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=int(t.get("num_workers", 4)))

    device = _device()
    model = _build_model_from_cfg(cfg, out_ch).to(device)
    ckpt = _find_best_ckpt(cfg)
    print(f"[info] Loading checkpoint {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    base_out_dir = os.path.join(run_root, "eval", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(base_out_dir, exist_ok=True)
    previews_dir = os.path.join(base_out_dir, "qual")
    os.makedirs(previews_dir, exist_ok=True)

    # Accumulators
    dice_all_list = []     # all-frames dice vectors
    dice_pres_list = []    # present-only dice vectors (masked later)
    pres_counts = np.zeros((out_ch,), dtype=np.int64)
    abs_counts  = np.zeros((out_ch,), dtype=np.int64)
    fp_counts   = np.zeros((out_ch,), dtype=np.int64)

    bf_present = []        # ERM present-only BF1
    bf_all = []            # ERM all-frames BF1

    with torch.no_grad():
        s_idx = 0
        for batch in dl:
            imgs = batch["image"].to(device)
            gts  = batch["mask"].to(device)

            out = model(imgs)
            logits = out[0] if isinstance(out, (tuple, list)) else out

            # all-frames Dice (soft, no threshold)
            dice_all_list.append(dice_per_channel(logits, gts))

            # per-class presence mask for present-only stats
            gt_bin = (gts > 0.5)
            pres_vec = gt_bin.flatten(2).any(dim=2).sum(0).cpu().numpy()  # (C,)
            pres_counts += pres_vec
            abs_counts  += ( (gt_bin.flatten(2).any(dim=2).sum(0) == 0).cpu().numpy().astype(np.int64) )

            # thresholds tensor on device (once)
            if thr_t is None:
                thr_t = torch.tensor(thr_list, device=device, dtype=logits.dtype).view(1, -1, 1, 1)
            pr_bin = (torch.sigmoid(logits) > thr_t).float()

            # FP counts on absent frames (per class)
            # Frame is "absent" for class c if no GT positive pixels.
            # Count as FP if predicted positives >= fp_min_pixels
            pred_pos_px = (pr_bin > 0.5).flatten(2).sum(2).cpu().numpy()  # (B,C)
            gt_has_pos  = gt_bin.flatten(2).any(dim=2).cpu().numpy()       # (B,C)
            for c in range(out_ch):
                absent_rows = np.where(gt_has_pos[:, c] == 0)[0]
                abs_counts[c] += len(absent_rows) - 0  # (already added above per-batch; keep if you want separate)
                if len(absent_rows):
                    fp_counts[c] += int((pred_pos_px[absent_rows, c] >= fp_min_pixels).sum())

            # present-only Dice accumulation: mask away classes absent in GT for this batch
            # We compute dice for the batch, then zero-out classes that are absent in all items of the batch.
            d_this = dice_per_channel(logits, gts)  # (C,)
            # For present-only averaging, add per-class dice only for items where class is present:
            # Do it item-wise to be exact:
            per_item_dice = []
            probs = torch.sigmoid(logits)
            for i in range(logits.shape[0]):
                di = dice_per_channel(logits[i:i+1], gts[i:i+1])  # (C,)
                # keep only classes present in this item
                present_mask = gt_bin[i].flatten(1).any(dim=1).cpu().numpy().astype(bool)  # (C,)
                di_present = np.where(present_mask, di, np.nan)
                per_item_dice.append(di_present)
            per_item_dice = np.vstack(per_item_dice)  # (B,C)
            dice_pres_list.append(per_item_dice)

            # ERM Boundary-F1 (present-only + all-frames)
            gt_np = gt_bin.cpu().numpy().astype(np.uint8)
            pr_np = pr_bin.cpu().numpy().astype(np.uint8)
            for i in range(pr_np.shape[0]):
                p_erm = pr_np[i, erm_idx]
                g_erm = gt_np[i, erm_idx]
                g_sum = int(g_erm.sum())
                p_sum = int(p_erm.sum())
                # present-only
                if g_sum > 0:
                    bf_present.append(_bfscore(p_erm, g_erm, tol_px))
                # all-frames: empty/empty=1.0, empty/pred>0=0.0, else normal BF
                if g_sum == 0 and p_sum == 0:
                    bf_all.append(1.0)
                elif g_sum == 0 and p_sum > 0:
                    bf_all.append(0.0)
                else:
                    bf_all.append(_bfscore(p_erm, g_erm, tol_px))

            # Previews
            if save_previews and s_idx < save_previews:
                if _qual_dump is not None:
                    _qual_dump(previews_dir, s_idx, logits, gts, imgs, class_names, cfg, img_paths=batch.get("image_path"))
                else:
                    _fallback_dump(previews_dir, s_idx, logits, gts, imgs, class_names, cfg)
                s_idx += 1

    # --- reduce / report ---
    dice_all = np.stack(dice_all_list, 0).mean(0) if len(dice_all_list) else np.zeros((out_ch,), np.float32)

    # present-only mean: ignore NaNs (classes absent in an item)
    if dice_pres_list:
        pres_concat = np.vstack(dice_pres_list)  # (N_items, C) with NaNs for absent
        dice_present = np.nanmean(pres_concat, axis=0)
    else:
        dice_present = np.zeros((out_ch,), np.float32)

    per_class_all = {n: float(v) for n, v in zip(class_names, dice_all)}
    per_class_present = {n: float(v) for n, v in zip(class_names, dice_present)}

    mean_dice_all = float(np.mean(dice_all)) if len(dice_all) else 0.0
    mean_dice_present = float(np.nanmean(dice_present)) if np.isfinite(dice_present).any() else 0.0

    # FP-rate on absent frames (per class)
    fp_rate = {}
    for c, name in enumerate(class_names):
        denom = int(abs_counts[c]) if int(abs_counts[c]) > 0 else 0
        fp_rate[name] = (float(fp_counts[c]) / denom) if denom > 0 else None

    # ERM BF1s
    erm_bf_present = float(np.mean(bf_present)) if len(bf_present) else None
    erm_bf_all = float(np.mean(bf_all)) if len(bf_all) else None

    # Print
    print(f"[eval] {split}_dice(all-frames)={mean_dice_all:.4f}  " +
          "  ".join([f"{k}:{v:.3f}" for k, v in per_class_all.items()]) +
          (f"  ERM-BF(all) @{tol_px}px:{erm_bf_all:.3f}" if erm_bf_all is not None else "  ERM-BF(all):NA"))
    print(f"[eval] {split}_dice(present-only)={mean_dice_present:.4f}  " +
          "  ".join([f"{k}:{v:.3f}" for k, v in per_class_present.items()]) +
          (f"\n[eval] ERM-BF(present-only:to report) @{tol_px}px:{erm_bf_present:.3f} " if erm_bf_present is not None else " [eval] ERM-BF(present-only):NA"))
    # print("[eval] test_fp_rate(absent>={:d}px)  ".format(fp_min_pixels) +
    #       "  ".join([f"{k}:{('NA' if v is None else f'{v:.3f}')}" for k, v in fp_rate.items()]))
    print(f"\nEVAL results in {base_out_dir}\n")

    # Persist
    with open(os.path.join(base_out_dir, "metrics.json"), "w") as f:
        json.dump({
            "split": split,
            "mean_dice_all": mean_dice_all,
            "per_class_dice_all": per_class_all,
            "mean_dice_present": mean_dice_present,
            "per_class_dice_present": per_class_present,
            "erm_boundary_f1_present": erm_bf_present,
            "erm_boundary_f1_all": erm_bf_all,
            "boundary_tol_px": tol_px,
            "fp_rate_absent_min_px": fp_min_pixels,
            "fp_rate_per_class": fp_rate,
            "thresholds": {n: thr for n, thr in zip(class_names, thr_list)}
        }, f, indent=2)

    # Return present-only per-class dice by default (often preferred for imbalanced data)
    return per_class_present
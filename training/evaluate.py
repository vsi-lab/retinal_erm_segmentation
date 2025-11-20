import os, json, glob
import numpy as np
import torch
from typing import Dict
from torch.utils.data import DataLoader

from .dataset import SegPairDataset, build_augmentor_from_cfg
from models.models import _build_model_from_cfg
from .train import dice_per_channel
from .train import _select_device, _bfscore
from .pred_qual_dump import _qual_dump

import cv2
import time


def _device():
    if _select_device is not None:
        return _select_device("auto")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _find_best_ckpt(cfg: Dict) -> str:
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
    Evaluate on a split. Returns dict of per-class Dice.
    Also prints and saves ERM Boundary-F1 with tolerance from cfg['metrics']['boundary_tol_px'].
    """
    t = cfg["train"]
    use_binary = bool(t.get("use_binary_masks", False))
    class_names = [t.get("binary_class_name","ERM")] if use_binary else t.get("class_names")
    out_ch = 1 if use_binary else len(class_names)
    erm_idx = 0 if use_binary else class_names.index("ERM")

    tol_px = int(cfg.get("metrics", {}).get("boundary_tol_px", 2))

    run_root = os.path.join(cfg["work_root"], cfg["run_id"])
    split_txt = os.path.join(run_root, "splits", f"{split}.txt")

    ds = SegPairDataset(cfg, split_txt=split_txt, transform=build_augmentor_from_cfg(cfg, for_val=True, target_sz = cfg["resize"]['target_size']), for_val=True)
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=int(t.get("num_workers", 4)))

    device = _device()
    model = _build_model_from_cfg(cfg, out_ch).to(device)
    ckpt = _find_best_ckpt(cfg)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    dices = []
    bf_list = []  # Boundary-F1 for ERM on frames where GT ERM exists
    base_out_dir = os.path.join(run_root, "eval", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(base_out_dir, exist_ok=True)
    previews_dir = os.path.join(base_out_dir, "qual")
    os.makedirs(previews_dir, exist_ok=True)

    with torch.no_grad():
        s_idx = 0
        for batch in dl:
            imgs = batch["image"].to(device)
            gts  = batch["mask"].to(device)

            out = model(imgs)
            logits = out[0] if isinstance(out, (tuple, list)) else out

            # Dice
            dices.append(dice_per_channel(logits, gts))

            # Boundary-F1 (ERM)
            pr = (torch.sigmoid(logits) > 0.5).float()
            gt = (gts > 0.5).float()
            for i in range(pr.shape[0]):
                p_erm = pr[i, erm_idx].detach().cpu().numpy()
                g_erm = gt[i, erm_idx].detach().cpu().numpy()
                bf = _bfscore(p_erm, g_erm, tol_px)
                if bf is not None:
                    bf_list.append(bf)

            # Previews
            if save_previews and s_idx < save_previews:
                if _qual_dump is not None:
                    _qual_dump(previews_dir, s_idx, logits, gts, imgs, class_names, cfg, img_paths=batch.get("image_path"))
                else:
                    _fallback_dump(previews_dir, s_idx, logits, gts, imgs, class_names, cfg)
                s_idx += 1

    dices = np.stack(dices, 0).mean(0) if len(dices) else np.zeros((out_ch,), dtype=np.float32)
    per_class = {n: float(v) for n, v in zip(class_names, dices)}
    mean_dice = float(dices.mean()) if len(dices) else 0.0
    erm_bf = float(np.mean(bf_list)) if len(bf_list) else None

    # Print & persist
    bf_str = f"  ERM-BF @ {tol_px}px:{erm_bf:.3f}" if erm_bf is not None else "  ERM-BF:NA"
    print(f"[eval] {split}_dice={mean_dice:.4f}  " + "  ".join([f"{k}:{v:.3f}" for k,v in per_class.items()]) + bf_str)
    print(f"\nEVAL results in {base_out_dir}\n")

    # out_dir = os.path.join(run_root, "eval", time.strftime("%Y%m%d_%H%M%S"))
    # os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(base_out_dir, "metrics.json"), "w") as f:
        json.dump({
            "split": split,
            "mean_dice": mean_dice,
            "per_class_dice": per_class,
            "erm_boundary_f1": erm_bf,
            "boundary_tol_px": tol_px
        }, f, indent=2)

    return per_class

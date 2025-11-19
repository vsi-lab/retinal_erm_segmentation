import csv
import json
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import SegPairDataset, build_augmentor_from_cfg, build_sample_weights_from_tags
from models.models import _build_model_from_cfg, MultiTaskSegWithPhase
from torch.utils.data import WeightedRandomSampler


def _case_from_path(p: str) -> str:
    parts = p.replace("\\", "/").split("/")
    for s in parts:
        if s.startswith("case"):
            return s
    return "unknown"

def _read_split_cases(txt_path: str) -> list[str]:
    cases = set()
    if os.path.isfile(txt_path):
        with open(txt_path, "r") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                cases.add(_case_from_path(ln))
    return sorted(cases)



# ---------- Boundary-F1 helpers ----------
def _boundary_map(mask01: np.ndarray) -> np.ndarray:
    """Return a thin boundary for a binary mask (H,W) in {0,1}."""
    k = np.ones((3,3), np.uint8)
    m = (mask01.astype(np.uint8) * 255)
    grad = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, k)  # edges ~1 px
    return (grad > 0).astype(np.uint8)

def _bfscore(pred01: np.ndarray, gt01: np.ndarray, tol_px: int) -> Optional[float]:
    """
    Boundary-F1 between predicted and GT binary masks with distance tolerance (pixels).
    Returns None if GT has no boundary (undefined); otherwise F1 in [0,1].
    """
    pb = _boundary_map(pred01)
    gb = _boundary_map(gt01)

    if gb.sum() == 0:
        # Undefined recall; skip this sample for BF aggregation
        return None

    # Distance transforms on inverse (so pixels inside boundary measure distance to nearest boundary)
    dt_gb = cv2.distanceTransform((1 - gb).astype(np.uint8), cv2.DIST_L2, 3)
    dt_pb = cv2.distanceTransform((1 - pb).astype(np.uint8), cv2.DIST_L2, 3)

    # A predicted boundary pixel is a TP if within tol of any GT boundary
    tp_pred = (pb > 0) & (dt_gb <= tol_px)
    # A GT boundary pixel is a TP if within tol of any predicted boundary
    tp_gt   = (gb > 0) & (dt_pb <= tol_px)

    tp_p = tp_pred.sum()
    tp_g = tp_gt.sum()
    p_tot = max(1, int((pb > 0).sum()))
    g_tot = max(1, int((gb > 0).sum()))

    prec = tp_p / p_tot
    rec  = tp_g / g_tot
    if (prec + rec) == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def _bce_logits(input: torch.Tensor, target: torch.Tensor, pos_w_vec: torch.Tensor | None):
    """
    BCEWithLogits with channel-wise pos_weight for NCHW.
    Broadcast pos_weight correctly as (1,C,1,1).
    """
    pw = None
    if pos_w_vec is not None:
        pw = pos_w_vec.to(input.device, dtype=input.dtype).view(1, input.shape[1], 1, 1)
    return F.binary_cross_entropy_with_logits(input, target, pos_weight=pw)


# --- shape/format guards -----------------------------------------------------
def _maybe_to_nchw(x, want_ch: int):
    """
    If a 4D tensor looks NHWC (channels last == want_ch) but C in dim1 isn't want_ch,
    permute to NCHW. Always return a contiguous tensor.
    """
    if x is None or x.dim() != 4:
        return x
    # If channels are in the last dim and match want_ch, but dim1 != want_ch → NHWC → NCHW
    if x.shape[1] != want_ch and x.shape[-1] == want_ch:
        return x.permute(0, 3, 1, 2).contiguous()
    return x.contiguous()

def _align_logits_targets(seg_logits, gts, out_ch: int, debug_once_flag: list):
    """
    Unwrap HF outputs, ensure (N,C,H,W) for both logits and targets,
    cast targets to float for BCE, and (optionally) print a one-time debug line.
    """
    # HuggingFace models sometimes return an object with `.logits`
    if hasattr(seg_logits, "logits"):
        seg_logits = seg_logits.logits

    # Binary targets might arrive as (N,H,W) → add channel
    if gts is not None and gts.dim() == 3:
        gts = gts.unsqueeze(1)

    # Heuristically enforce NCHW
    seg_logits = _maybe_to_nchw(seg_logits, out_ch)
    gts        = _maybe_to_nchw(gts, out_ch)

    # Targets must be float for BCEWithLogits
    if gts is not None and not gts.is_floating_point():
        gts = gts.float()

    # Last resort: if shapes still mismatch in the (C vs last) dims, flip targets NHWC→NCHW
    if seg_logits is not None and gts is not None and seg_logits.dim() == 4 and gts.dim() == 4:
        if seg_logits.shape != gts.shape:
            if gts.shape[-1] == seg_logits.shape[1] and gts.shape[1] == seg_logits.shape[-1]:
                gts = gts.permute(0, 3, 1, 2).contiguous()

    # One-time print for troubleshooting if cfg.train.debug_shapes = true
    if debug_once_flag and not debug_once_flag[0]:
        debug_once_flag[0] = True
        print(f"[debug] loss inputs -> logits {tuple(seg_logits.shape)} gts {tuple(gts.shape)}")

    return seg_logits, gts

def _log_csv_row(ep, phase, lr, loss, dice_vec, class_names, writer, file_handle, erm_bf=None):
    """
    Writes one row into train_log.csv with optional per-class Dice.
    If dice_vec is None, the 'dice_mean' and per-class columns are left blank.
    """
    row = [ep, phase, f"{lr:.6f}", ("" if loss is None else f"{loss:.5f}")]
    if dice_vec is None:
        row.append("")  # dice_mean
        row += [""] * len(class_names)
        row += [f"{float(erm_bf):.5f}"] if erm_bf is not None else ["", ""]
    else:
        dice_mean = float(dice_vec.mean())
        row.append(f"{dice_mean:.5f}")
        row += [f"{float(d):.5f}" for d in dice_vec]
        row += [f"{float(erm_bf):.5f}"] if erm_bf is not None else ["", ""]
    writer.writerow(row)
    file_handle.flush()

def _select_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)

# ---- helpers: BCE with per-channel pos_weight ----
class ChannelWeightedBCE(torch.nn.Module):
    def __init__(self, pos_weight: torch.Tensor | None):
        super().__init__()
        # keeps it on the right device when the model moves
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.clone().float().view(-1))
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        # logits/targets: (B, C, H, W)
        if self.pos_weight is None:
            return F.binary_cross_entropy_with_logits(logits, targets)
        w = self.pos_weight.view(1, -1, 1, 1).to(dtype=logits.dtype, device=logits.device)
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=w)

# ---------- losses ----------
class DiceLoss(torch.nn.Module):
    def __init__(self, weights: Optional[List[float]] = None, eps: float = 1e-6):
        super().__init__()
        self.weights = None if weights is None else torch.tensor(weights, dtype=torch.float32)
        self.eps = eps

    def forward(self, logits, targets):
        # logits, targets: (N, C, H, W)
        probs = torch.sigmoid(logits)
        num = 2.0 * (probs * targets).sum(dim=(0, 2, 3))
        den = (probs.pow(2) + targets.pow(2)).sum(dim=(0, 2, 3)) + 1e-6
        dice_c = 1.0 - (num / den)  # per-channel loss
        if self.weights is not None:
            w = self.weights.to(dice_c.device)
            dice = (dice_c * w).sum() / (w.sum() + self.eps)
        else:
            dice = dice_c.mean()
        return dice

class TverskyLoss(torch.nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, weights: Optional[List[float]] = None, eps=1e-6):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.weights = None if weights is None else torch.tensor(weights, dtype=torch.float32)
        self.eps = eps

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        tp = (p * targets).sum(dim=(0,2,3))
        fp = (p * (1-targets)).sum(dim=(0,2,3))
        fn = ((1-p) * targets).sum(dim=(0,2,3))
        tversky_c = 1.0 - (tp + self.eps) / (tp + self.alpha*fp + self.beta*fn + self.eps)
        if self.weights is not None:
            w = self.weights.to(tversky_c.device)
            return (tversky_c * w).sum() / (w.sum() + self.eps)
        return tversky_c.mean()

# ---------- metrics ----------
def dice_per_channel(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    num = 2.0*(probs*targets).sum((0,2,3))
    den = (probs*probs).sum((0,2,3)) + (targets*targets).sum((0,2,3)) + eps
    return (num/den).detach().cpu().numpy()

# ---------- training loop ----------
def _open_csv(path, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "w", newline="")
    w = csv.writer(f); w.writerow(header); f.flush()
    return f, w

# ---------- QUAL VIS HELPERS ----------

def _class_palette(class_names):
    # BGR (cv2) colours chosen for contrast
    base = {
        "ERM": (40, 220, 40),           # green
        "Forceps": (0, 165, 255),       # orange
        "Light tool": (255, 200, 0),    # cyan-ish
    }
    # fallback colours if class name not in base
    extras = [(255, 0, 255), (0, 255, 255), (255, 0, 0)]
    pal = []
    for i, n in enumerate(class_names):
        pal.append(base.get(n, extras[i % len(extras)]))
    return pal  # list of BGR tuples

def _dice_np(pred_bin, gt_bin, eps=1e-6):
    inter = (pred_bin & gt_bin).sum()
    return (2.0 * inter + eps) / (pred_bin.sum() + gt_bin.sum() + eps)

# ---------- NEW _qual_dump (per-class) ----------
def _qual_dump(out_dir, step, logits, gts, rgbs, class_names, thr_list=None):
    """
    Writes a 4-up panel:
      [ RGB | GT overlay (per-class colours) | Pred overlay | Legend (per-class Dice) ]
    Shapes:
      logits: [B, C, H, W] (raw)
      gts:    [B, C, H, W] in {0,1}
      rgbs:   [B, 3, H, W] in [0,1] or [0,255]
    """
    os.makedirs(out_dir, exist_ok=True)

    with torch.no_grad():
        B, C, H, W = logits.shape

        # -------- resolve thresholds robustly --------
        def _as_float_list(x, C, default=0.5):
            # None -> all default
            if x is None:
                return [float(default)] * C
            # cfg dict (common gotcha when caller passed the whole cfg)
            if isinstance(x, dict):
                tr = x.get("train", {}) if "train" in x else {}
                v = tr.get("pred_threshold", default)
                # could be scalar or list
                if isinstance(v, (list, tuple)):
                    try:
                        vals = [float(t) for t in v]
                    except Exception:
                        vals = [float(default)] * C
                    return vals + [float(default)] * max(0, C - len(vals))
                else:
                    try:
                        f = float(v)
                    except Exception:
                        f = float(default)
                    return [f] * C
            # scalar (incl. numpy/str scalars)
            try:
                if isinstance(x, (float, int, np.floating, np.integer)) or (isinstance(x, str) and x.strip() != ""):
                    return [float(x)] * C
            except Exception:
                pass
            # iterable (list/tuple of per-class thresholds)
            try:
                vals = [float(t) for t in x]
            except Exception:
                vals = [float(default)] * C
            if len(vals) < C:
                vals += [float(default)] * (C - len(vals))
            return vals

        thr_vals = _as_float_list(thr_list, C, default=0.5)

        # -------- tensors → cpu numpy --------
        pr = torch.sigmoid(logits).detach().cpu().numpy()   # (B,C,H,W)
        gt = gts.detach().cpu().numpy().astype(np.uint8)    # (B,C,H,W)
        rgb = rgbs.detach().cpu().numpy()                    # (B,3,H,W)
        if rgb.max() <= 1.01:
            rgb = (rgb * 255.0).clip(0, 255)
        rgb = rgb.astype(np.uint8).transpose(0, 2, 3, 1)     # (B,H,W,3)

        palette = _class_palette(class_names)

        for i in range(B):
            # img = rgb[i].copy()
            img_rgb = rgb[i].copy()  # (H,W,3) RGB
            img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)  # -> BGR for cv2
            gt_i = gt[i]
            pr_i = pr[i]

            # --- coloured overlays (contours) for GT and Pred ---
            gt_ov = img.copy()
            pr_ov = img.copy()

            dices = []
            for c in range(C):
                thr = thr_vals[c]
                pred_bin = (pr_i[c] >= thr).astype(np.uint8)
                pred_bin = cv2.morphologyEx(pred_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                gt_bin   = (gt_i[c] > 0).astype(np.uint8)

                # Dice for legend (ignore empty/empty -> 1.0)
                if gt_bin.sum() == 0 and pred_bin.sum() == 0:
                    d = 1.0
                else:
                    d = float(_dice_np(pred_bin.astype(bool), gt_bin.astype(bool)))
                dices.append(d)

                color = palette[c]

                # contours: GT (2px), Pred (1px) — thinner than before
                for mask, canvas, thick in ((gt_bin, gt_ov, 1), (pred_bin, pr_ov, 1)):
                    if mask.any():
                        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if cnts:
                            cv2.drawContours(canvas, cnts, -1, color, thickness=thick, lineType=cv2.LINE_AA)

            # --- legend tile ---
            legend = np.zeros_like(img) + 30  # dark background
            y = 30
            cv2.putText(legend, "Per-class Dice", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA)
            y += 24
            for c, (name, d) in enumerate(zip(class_names, dices)):
                swatch = np.zeros((18, 18, 3), np.uint8)
                swatch[:] = palette[c]
                legend[y-15:y+3, 20:38] = swatch
                txt = f"{name}: {d:.3f}"
                cv2.putText(legend, txt, (48, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2, cv2.LINE_AA)
                y += 26

            # --- compose 4-up ---
            gap = 10
            tiles = [img, gt_ov, pr_ov, legend]
            h = max(t.shape[0] for t in tiles)
            tiles = [cv2.resize(t, (H, h)) if t.shape[1] != H else t for t in tiles]
            panel = np.zeros((h, sum(t.shape[1] for t in tiles) + gap * (len(tiles) - 1), 3), np.uint8)
            x = 0
            for t in tiles:
                w = t.shape[1]
                panel[:, x:x+w] = t
                x += w + gap

            cv2.imwrite(os.path.join(out_dir, f"step{step:06d}_idx{i:02d}.jpg"), panel)

def _accum_pos_counts(sum_pos: torch.Tensor, gts: torch.Tensor) -> torch.Tensor:
    # gts: (B,C,H,W) in {0,1}
    with torch.no_grad():
        csum = gts.sum(dim=(0,2,3)).detach().cpu()
        return sum_pos + csum

def _print_pixel_ratios(sum_pos: torch.Tensor, total_px: int, class_names: list[str], phase: str):
    ratios = (sum_pos / max(1, total_px)).numpy()
    pretty = {n: f"{r:.2%}" for n, r in zip(class_names, ratios)}
    print(f"[{phase}] class-pixel ratios:", pretty)

def run(cfg: Dict, cases_sel: Optional[List[str]] = None):
    t = cfg["train"]
    device = _select_device(t.get("device", "auto"))
    print(f"Using device: {device}")

    use_binary = bool(t.get("use_binary_masks", False))
    class_names = [t.get("binary_class_name", "ERM")] if use_binary else t.get("class_names")
    out_ch = 1 if use_binary else len(class_names)

    # Data
    run_root = os.path.join(cfg["work_root"], cfg["run_id"])
    splits_dir = os.path.join(run_root, "splits")
    tr_txt = os.path.join(splits_dir, "train.txt")
    va_txt = os.path.join(splits_dir, "val.txt")




    aug_tr = build_augmentor_from_cfg(cfg, for_val=False, target_sz=cfg["resize"]['target_size'])
    aug_va = build_augmentor_from_cfg(cfg, for_val=True, target_sz=cfg["resize"]['target_size'])

    ds_tr = SegPairDataset(cfg, split_txt=tr_txt if os.path.isfile(tr_txt) else None,
                           cases_sel=cases_sel, transform=aug_tr, for_val=False)




    sampler = None
    if t.get("oversample_membrane", False):
        w = build_sample_weights_from_tags(cfg, ds_tr.items)  # aligns with dataset items
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)

    dl_tr = DataLoader(
        ds_tr,
        batch_size=int(t.get("batch_size", 4)),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=int(t.get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
    )
    ds_va = SegPairDataset(cfg, split_txt=va_txt if os.path.isfile(va_txt) else None,
                           cases_sel=cases_sel, transform=aug_va, for_val=True)


    #  Validate no overlap in train / test cases.
    tr_cases = _read_split_cases(tr_txt) if os.path.isfile(tr_txt) else sorted(
        {_case_from_path(p) for _, p, _ in ds_tr.items})
    va_cases = _read_split_cases(va_txt) if os.path.isfile(va_txt) else sorted(
        {_case_from_path(p) for _, p, _ in ds_va.items})
    print(f"[splits] train cases: {tr_cases}")
    print(f"[splits] val   cases: {va_cases}")
    overlap = set(tr_cases) & set(va_cases)
    if overlap:
        print("[WARNING] train/val case overlap:", sorted(overlap))

    dl_va = DataLoader(ds_va, batch_size=max(1, int(t.get("batch_size", 4))), shuffle=False,
                       num_workers=int(t.get("num_workers", 4)), pin_memory=(device.type == "cuda"))

    # Model
    model = _build_model_from_cfg(cfg, out_ch).to(device)

    # Losses
    tversky = TverskyLoss(alpha=0.3, beta=0.7, weights=t.get("class_weights"))
    lambda_tversky = float(t.get("lambda_tversky", 0.0))
    dice_loss = DiceLoss(weights=t.get("class_weights"))
    bce_pos_w = None

    if not use_binary and t.get("class_weights"):
        bce_pos_w = torch.tensor(t["class_weights"], dtype=torch.float32)  # keep on CPU for now
    bce = ChannelWeightedBCE(bce_pos_w)
    # Optim & sched
    opt = torch.optim.AdamW(model.parameters(), lr=float(t.get("lr", 1e-4)),
                            weight_decay=float(t.get("weight_decay", 1e-4)))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)

    # Logs/dirs
    out_dir = t.get("out_dir", t.get("save_dir", "{work_root}/{run_id}/training")).format(**cfg)
    exp_dir = os.path.join(out_dir, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(exp_dir, exist_ok=True)

    tol = int(cfg.get("metrics", {}).get("boundary_tol_px", 2))
    with open(os.path.join(exp_dir, "config_snapshot.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    fcsv, wcsv = _open_csv(os.path.join(exp_dir, "logs", "train_log.csv"),
                           ["epoch", "phase", "lr", "loss", "dice_mean"] + [f"dice_{n}" for n in class_names] + [f"ERM Boundary F1 @{tol}px"])
    best_metric, best_path = -1.0, os.path.join(exp_dir, "ckpts", "best.pt")

    # AMP only on CUDA; plain FP on CPU/MPS
    use_amp = (device.type == "cuda") and bool(t.get("amp", False))
    scaler = (torch.amp.GradScaler('cuda') if use_amp else None)
    debug_once = [False] if bool(t.get("debug_shapes", False)) else []

    patience = int(t.get("early_stop_patience", 10))
    min_epochs = int(t.get("early_stop_min_epochs", 15))
    epochs_no_improve = 0
    eps = 1e-4

    epochs = int(t.get("epochs", 80))
    monitor_class = t.get("monitor_class", "ERM")
    # mon_idx = class_names.index(monitor_class) if monitor_class in class_names else None
    mon_idx = None if monitor_class in (None, "mean", "avg") else (class_names.index(monitor_class) if monitor_class in class_names else None)

    step = 0
    for ep in range(1, epochs + 1):
        train_dice_batches = []
        # ---- train ----
        model.train()
        tloss = 0.0
        tnum = 0
        for batch in dl_tr:
            imgs = batch["image"].to(device)
            gts  = batch["mask"].to(device)
            opt.zero_grad(set_to_none=True)

            if isinstance(model, MultiTaskSegWithPhase):
                if use_amp:
                    with torch.amp.autocast('cuda'):
                        seg_logits, phase_logits = model(imgs)
                        seg_logits, gts = _align_logits_targets(seg_logits, gts, out_ch, debug_once)

                        with torch.no_grad():
                            train_dice_batches.append(dice_per_channel(seg_logits, gts))

                        if t.get("debug_shapes", False) and not hasattr(run, "_dbg_printed"):
                            run._dbg_printed = True
                            print("[debug1] logits", tuple(seg_logits.shape), "gts", tuple(gts.shape),
                                  "pos_w", (None if bce_pos_w is None else tuple(bce_pos_w.shape)))

                        # loss_seg = dice_loss(seg_logits, gts) + _bce_logits(seg_logits, gts, bce_pos_w)
                        loss_seg = dice_loss(seg_logits, gts) + bce(seg_logits, gts)
                        loss_seg = loss_seg + lambda_tversky * tversky(seg_logits, gts)
                        lam = float(t.get("phase_head", {}).get("lambda", 0.3))
                        loss = loss_seg
                        if lam > 0 and ("phase" in batch):
                            ph = batch["phase"].to(device)
                            valid = ph >= 0
                            if valid.any():
                                loss = loss + lam * F.cross_entropy(phase_logits[valid], ph[valid])
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    seg_logits, phase_logits = model(imgs)
                    seg_logits, gts = _align_logits_targets(seg_logits, gts, out_ch, debug_once)
                    with torch.no_grad():
                        train_dice_batches.append(dice_per_channel(seg_logits, gts))


                    # loss_seg = dice_loss(seg_logits, gts) + _bce_logits(seg_logits, gts, bce_pos_w)
                    loss_seg = dice_loss(seg_logits, gts) + bce(seg_logits, gts)
                    loss_seg = loss_seg + lambda_tversky * tversky(seg_logits, gts)
                    lam = float(t.get("phase_head", {}).get("lambda", 0.3))
                    loss = loss_seg
                    if lam > 0 and ("phase" in batch):
                        ph = batch["phase"].to(device)
                        valid = ph >= 0
                        if valid.any():
                            loss = loss + lam * F.cross_entropy(phase_logits[valid], ph[valid])
                    loss.backward()
                    opt.step()
            else:
                if use_amp:
                    with torch.amp.autocast('cuda'):
                        seg_logits = model(imgs)
                        seg_logits, gts = _align_logits_targets(seg_logits, gts, out_ch, debug_once)
                        loss = dice_loss(seg_logits, gts) + _bce_logits(seg_logits, gts, bce_pos_w) #+ bce(seg_logits, gts)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    seg_logits = model(imgs)
                    seg_logits, gts = _align_logits_targets(seg_logits, gts, out_ch, debug_once)
                    loss = dice_loss(seg_logits, gts) + _bce_logits(seg_logits, gts, bce_pos_w) #+ bce(seg_logits, gts)
                    loss.backward()
                    opt.step()

            if not torch.isfinite(loss):
                print("[warn] non-finite loss; skipping step")
                continue

            tloss += float(loss.item()); tnum += 1
            if (ep % max(1, int(t.get("qualitative_every", 1))) == 0) and (step % 50 == 0):
                _qual_dump(os.path.join(exp_dir, "qual", "train"), step, seg_logits, gts, imgs, class_names)
            step += 1
        tloss /= max(1, tnum)

        # --- START: summarise train dice for the epoch ---
        if train_dice_batches:
            tr_dices = np.stack(train_dice_batches, axis=0).mean(0)  # per-channel
            train_dice_mean = float(tr_dices.mean())
        else:
            tr_dices = np.zeros((out_ch,), dtype=np.float32)
            train_dice_mean = 0.0


        # ---- val ----
        model.eval()
        dices = []
        bf_list = []
        sum_pos = torch.zeros((out_ch,), dtype=torch.float32)  # CPU accumulator
        total_px = 0
        with torch.no_grad():

            for batch in dl_va:
                imgs = batch["image"].to(device)
                gts  = batch["mask"].to(device)
                total_px += gts.shape[0] * gts.shape[2] * gts.shape[3]
                sum_pos = _accum_pos_counts(sum_pos, gts)
                out  = model(imgs)
                seg_logits = out[0] if isinstance(out, tuple) else out
                seg_logits, gts = _align_logits_targets(seg_logits, gts, out_ch, debug_once_flag=[])
                dices.append(dice_per_channel(seg_logits, gts))


                erm_idx = 0 if use_binary else class_names.index("ERM")

                pr = (torch.sigmoid(seg_logits) > 0.5).float()
                gt = (gts > 0.5).float()
                for i in range(pr.shape[0]):
                    bf = _bfscore(pr[i, erm_idx].detach().cpu().numpy(),
                                  gt[i, erm_idx].detach().cpu().numpy(), tol)
                    if bf is not None:
                        bf_list.append(bf)


            if dices:
                dices = np.stack(dices, axis=0).mean(0)  # per-channel
                dice_mean = float(dices.mean())
            else:
                dices = np.zeros((out_ch,), dtype=np.float32)
                dice_mean = 0.0

            # _print_pixel_ratios(sum_pos, total_px, class_names, phase="val")

            # erm_boundary_f1
            # Boundary F1 (BF1) for ERM segmentation measures how well the predicted membrane contour matches the ground-truth contour, treating boundary pixels as positives.
            # It computes precision/recall on boundary pixels within a small tolerance (e.g., 1–2 px) and reports their F1,
            #   emphasizing edge localization rather than region overlap
            erm_bf = float(np.mean(bf_list)) if bf_list else None

        # 1) Log TRAIN (loss only; we’re not computing train dice here)
        _log_csv_row(
            ep=ep,
            phase="train",
            lr=opt.param_groups[0]["lr"],
            loss=tloss,
            dice_vec=tr_dices,
            class_names=class_names,
            writer=wcsv,
            file_handle=fcsv,
        )

        # 2) Log VAL (dice per class)
        _log_csv_row(
            ep=ep,
            phase="val",
            lr=opt.param_groups[0]["lr"],
            loss=None,  # optional: leave blank for val loss
            dice_vec=dices if isinstance(dices, (list, tuple, np.ndarray)) else None,
            class_names=class_names,
            writer=wcsv,
            file_handle=fcsv,
            erm_bf=erm_bf,
        )

        # 3) Console print (nice single-line progress)
        if dices is not None and len(dices):
            pcs = " ".join(f"{n}:{float(d):.3f}" for n, d in zip(class_names, dices))
            print(
                f"[ep {ep:03d}] train_loss={tloss:.4f} train_dice={train_dice_mean:.4f} val_dice={float(np.mean(dices)):.4f}  {pcs}  lr={opt.param_groups[0]['lr']:.2e}   "
                f"ERM-BF @ {tol}px={erm_bf:.3f}" if erm_bf is not None else "ERM-BF:NA"
                )
        else:
            print(f"[ep {ep:03d}] train_loss={tloss:.4f}  (no val set)  lr={opt.param_groups[0]['lr']:.2e}")

        # save ckpt(s)
        os.makedirs(os.path.join(exp_dir, "ckpts"), exist_ok=True)
        if ep % int(t.get("ckpt_every", 5)) == 0:
            torch.save(model.state_dict(), os.path.join(exp_dir, "ckpts", f"epoch_{ep:04d}.pt"))

        # track best
        metric = dice_mean if mon_idx is None else float(dices[mon_idx])
        if metric > best_metric + eps:
            best_metric = metric
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_no_improve += 1

        # periodic checkpoint to keep tests deterministic
        if ep % int(t.get("ckpt_every", 1)) == 0:
            ckdir = os.path.join(exp_dir, "ckpts")
            os.makedirs(ckdir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(ckdir, f"epoch_{ep:04d}.pt"))

        sched.step(metric)

        if (ep >= min_epochs) and (epochs_no_improve >= patience):
            print(f"[early-stop] no improvement for {patience} epochs. best={best_metric:.4f}")
            break


    fcsv.close()

    label = ("mean" if mon_idx is None else monitor_class)
    print(f"[train] finished. best_{label}={best_metric:.4f} → {best_path}")
    print(f"\nTRAINING results in : {exp_dir}\n")
    return {"exp_dir": exp_dir, "best": best_path, "best_score": best_metric}
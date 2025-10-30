# training/dataset.py
import os, glob
import cv2, random
import numpy as np
from typing import List, Tuple, Optional, Dict
from glob import glob

"""
Use this commented for Training Option C) i.e. dual head, segmentation using masks + phase tag classifier
"""

PHASE_FNAME = "tags.csv"  # expected at <case_root>/metadata/tags.csv

# ---------- helpers to find roots ------------------------------------------------

def _nonempty_dir(p: str) -> bool:
    return os.path.isdir(p) and any(os.scandir(p))

def _case_root(work_root: str, run_id: str, case_id: str) -> str:
    return os.path.join(work_root, run_id, case_id)

def _pick_frames_root(case_root: str, prefer_resized: bool, use_maskcrop: bool) -> Optional[str]:
    """
    Respect flags in this order:
      1) prefer_resized -> frames_resized
      2) use_maskcrop   -> frames_maskcrop
      3) fallback       -> frames_cropped -> frames_dedup -> frames_raw
    """
    if prefer_resized:
        p = os.path.join(case_root, "frames_resized")
        if _nonempty_dir(p):
            return p

    # maskcrop allowed?
    if use_maskcrop:
        p = os.path.join(case_root, "frames_maskcrop")
        if _nonempty_dir(p):
            return p

    # fallbacks
    for d in ("frames_cropped", "frames_dedup", "frames_raw"):
        p = os.path.join(case_root, d)
        if _nonempty_dir(p):
            return p
    return None

def _pick_masks_root(case_root: str, prefer_resized: bool, use_maskcrop: bool, use_binary_masks: bool) -> Optional[str]:
    """
    Respect flags in this order:
      1) prefer_resized -> masks_resized
      2) use_maskcrop   -> masks_multiclass_crop
      3) binary toggle  -> masks_binary (if asked and present)
      4) fallback       -> masks_multiclass
    """
    if prefer_resized:
        p = os.path.join(case_root, "masks_resized")
        if _nonempty_dir(p):
            return p

    if use_maskcrop:
        p = os.path.join(case_root, "masks_multiclass_crop")
        if _nonempty_dir(p):
            return p

    if use_binary_masks:
        p = os.path.join(case_root, "masks_binary")
        if _nonempty_dir(p):
            return p

    p = os.path.join(case_root, "masks_multiclass")
    if _nonempty_dir(p):
        return p

    # last-ditch (rare): if user asked for binary but only multiclass exists, we’ll still use multiclass and binarize later
    if use_binary_masks:
        p = os.path.join(case_root, "masks_multiclass")
        if _nonempty_dir(p):
            return p

    return None

def _match_mask_for_image(img_path: str, masks_root: str) -> Optional[str]:
    """Match by basename, allow .png/.jpg/.jpeg for masks."""
    base = os.path.splitext(os.path.basename(img_path))[0]
    # some steps prefix dbg_, so normalize both sides
    if base.startswith("dbg_"):
        base = base[4:]
    for ext in (".png", ".jpg", ".jpeg"):
        cand = os.path.join(masks_root, base + ext)
        if os.path.isfile(cand):
            return cand
    return None

# ---------- letterbox (only when we are NOT using frames_resized/masks_resized) --

def _letterbox_pair(img: np.ndarray,
                    msk: Optional[np.ndarray],
                    out_hw: Tuple[int, int],
                    pad_rgb=(0,0,0),
                    pad_mask=0) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Aspect-preserving resize + pad to out_hw=(H,W)."""
    H, W = out_hw
    h, w = img.shape[:2]
    scale = min(W / w, H / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))

    # resize
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if msk is not None:
        interp = cv2.INTER_NEAREST
        msk_r = cv2.resize(msk, (nw, nh), interpolation=interp)
    else:
        msk_r = None

    # pad to center
    top  = (H - nh) // 2
    left = (W - nw) // 2
    bottom = H - nh - top
    right  = W - nw - left

    img_out = cv2.copyMakeBorder(img_r, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=pad_rgb)
    if msk_r is not None:
        if msk_r.ndim == 2:
            msk_out = cv2.copyMakeBorder(msk_r, top, bottom, left, right,
                                         cv2.BORDER_CONSTANT, value=pad_mask)
        else:
            msk_out = cv2.copyMakeBorder(msk_r, top, bottom, left, right,
                                         cv2.BORDER_CONSTANT, value=(pad_mask,)*msk_r.shape[2])
    else:
        msk_out = None
    return img_out, msk_out

# ---------- mask loading / binarization --------------------------------------

def _read_mask(path: str) -> Optional[np.ndarray]:
    if path is None:
        return None
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    # if RGBA from Supervisely → alpha channel is the mask
    if m.ndim == 3 and m.shape[2] == 4:
        m = m[..., 3]
    elif m.ndim == 3 and m.shape[2] == 3:
        # If multiclass was exported as indexed PNG but loaded as BGR,
        # this will turn it into a single channel. You can replace with
        # palette-aware read if needed.
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    return m

def _maybe_binarize(msk: Optional[np.ndarray], use_binary_masks: bool) -> Optional[np.ndarray]:
    if msk is None:
        return None
    if not use_binary_masks:
        return msk
    # Anything >0 is foreground
    bin_m = (msk > 0).astype(np.uint8) * 255
    return bin_m

# ---------- dataset object ----------------------------------------------------

class SegPairDataset:
    """
    Yields (image, mask, meta) dicts.

    Honor flags:
      - prefer_resized: if frames_resized/masks_resized exist, use them and DO NOT resize again
      - use_maskcrop:   prefer frames/masks *_maskcrop
      - use_binary_masks: binarize masks on the fly (even if source is multiclass)
      - target_size:    only applied (letterbox) when we are not using pre-resized roots
    """

    def __init__(self,
                 cases: List[str],
                 cfg_train: Dict,
                 work_root: str,
                 run_id: str,
                 transform=None):
        self.cfg = cfg_train
        self.work_root = work_root
        self.run_id = run_id
        self.transform = transform

        self.prefer_resized  = bool(cfg_train.get("prefer_resized", True))
        self.use_maskcrop    = bool(cfg_train.get("use_maskcrop", True))
        self.use_binary      = bool(cfg_train.get("use_binary_masks", False))
        self.target_size     = tuple(cfg_train.get("target_size", [512, 512]))

        self.pad_rgb = tuple(cfg_train.get("pad_value_rgb", [0,0,0]))
        self.pad_mask= int(cfg_train.get("pad_value_mask", 0))
        self._aug_p = float(cfg_train.get("p", 1.0)) # top-level gate prob (1.0 = legacy always-augment)

        # Collect pairs
        self.samples: List[Tuple[str, Optional[str], bool]] = []
        # last flag in tuple: used_resized (so we can skip letterbox if True)
        for case_id in cases:
            root = _case_root(work_root, run_id, case_id)
            froot = _pick_frames_root(root, self.prefer_resized, self.use_maskcrop)
            if not froot:
                continue
            mroot = _pick_masks_root(root, self.prefer_resized, self.use_maskcrop, self.use_binary)  # may be None

            used_resized = (os.path.basename(froot) == "frames_resized") and (mroot is None or os.path.basename(mroot) in ("masks_resized",))
            # collect sorted images
            imgs = sorted(glob.glob(os.path.join(froot, "*.jpg")) + glob.glob(os.path.join(froot, "*.png")))
            for ip in imgs:
                mp = _match_mask_for_image(ip, mroot) if mroot else None
                self.samples.append((ip, mp, used_resized))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        ipath, mpath, used_resized = self.samples[idx]
        img = cv2.imread(ipath, cv2.IMREAD_COLOR)
        msk = _read_mask(mpath)

        # binarize if requested
        msk = _maybe_binarize(msk, self.use_binary)

        # only letterbox when NOT using pre-resized roots
        if (not used_resized) and self.target_size:
            img, msk = _letterbox_pair(img, msk, self.target_size,
                                       self.pad_rgb, self.pad_mask)

        # APPLY TRAIN-TIME AUGMENTOR with a top-level probability gate:
        # with probability (1 - self._aug_p) return ORIGINAL (no aug);
        # with probability self._aug_p apply ERM transform as-is.
        if self.transform is not None:
            if random.random() < self._aug_p:
                img, msk = self.transform(img, msk)  # expects (np.uint8 BGR, mask or None) -> (img, msk)
            # else: keep originals untouched

        meta = {
            "image_path": ipath,
            "mask_path": mpath,
            "used_resized": used_resized
        }
        return img, msk, meta


import os
from glob import glob

import cv2
import numpy as np

from data_utils.file_utils import prepare_output_dir

"""
# To run 
 python pipeline.py --config config.yaml --cmd preview_augs --case case1

# This will write panels into:
<work_root>/<run_id>/training/aug_previews/

Augmentation notes
	•	Rotate +6° → Rotates the image and mask slightly (6 degrees clockwise). Helps the model handle small orientation variations.
	•	Scale ×1.03 → Zooms in by 3%. Simulates slight magnification changes from the surgical camera.
	•	Translate 3% → Shifts the image and mask by ~3% of width/height. Mimics small movements of the surgical field.
	•	Color Jitter → Randomly perturbs brightness, contrast, saturation, and hue. Improves robustness to lighting variations.
	•	H-Flip → Flips image and mask horizontally. Helps generalize across mirrored surgical views.
"""

# Preferred search order
PREF_COLOR_DIRS = ["frames_resized", "frames_maskcrop", "frames_cropped", "frames_dedup", "frames_raw"]
PREF_MASK_DIRS  = ["masks_resized",  "masks_multiclass_crop", "masks_multiclass", "masks_binary"]


# ======= preview layout knobs (can also be read from cfg) =======
DEF_HEADER_H = 26          # pixels for the label strip
DEF_COL_GAP  = 16          # gap between image and mask within a row
DEF_ROW_GAP  = 10          # gap between rows

def _cfg_val(cfg, path, default):
    # tiny helper: dot-lookup in dict
    cur = cfg
    for k in path.split('.'):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _ensure_bgr_u8(img):
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def _pad_to_size(img, w, h):
    img = _ensure_bgr_u8(img)
    ih, iw = img.shape[:2]
    # fit inside (w,h) keeping aspect
    scale = min(w / iw, h / ih)
    rw, rh = max(1, int(iw * scale)), max(1, int(ih * scale))
    img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
    # center pad
    top  = (h - rh) // 2
    bot  = h - rh - top
    left = (w - rw) // 2
    right = w - rw - left
    return cv2.copyMakeBorder(img, top, bot, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))

def _header_strip(text, width, height, color=(0, 255, 0)):
    strip = np.zeros((height, width, 3), np.uint8)
    cv2.putText(strip, text, (8, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return strip

def _tile_with_header(img, label, tile_w, tile_h, header_h, cfg=None, is_mask=False):
    # optional dark-border crop BEFORE fitting inside tile
    if _cfg_val(cfg or {}, "preview_augs.crop_dark_borders", True):
        thr = int(_cfg_val(cfg or {}, "preview_augs.crop_thresh", 12))
        mar = int(_cfg_val(cfg or {}, "preview_augs.crop_margin", 6))
        img = _tight_crop(img, thresh=thr, margin=mar)

    # body area height after header
    body_h = tile_h - header_h
    body   = _pad_to_size(img, tile_w, body_h)
    head   = _header_strip(label, tile_w, header_h,
                           color=tuple(_cfg_val(cfg or {}, "preview_augs.label_color", [0,255,0])))
    return cv2.vconcat([head, body])

def _row(img, msk, label, cfg=None, tile_w=640, tile_h=640, col_gap=16, header_h=26):
    # build two tiles (image + mask) with identical size and a fixed gap between them
    li = _tile_with_header(_ensure_bgr_u8(img), label, tile_w, tile_h, header_h, cfg)
    lm = _tile_with_header(_mask_vis(msk, cfg), f"{label} (mask)", tile_w, tile_h, header_h, cfg)
    gap = np.zeros((tile_h, col_gap, 3), np.uint8)
    return cv2.hconcat([li, gap, lm])

def _panel_for(cfg, img, msk):
    # layout params (overridable in config)
    header_h = int(_cfg_val(cfg, "preview_augs.header_h", DEF_HEADER_H))
    col_gap  = int(_cfg_val(cfg, "preview_augs.col_gap",  DEF_COL_GAP))
    row_gap  = int(_cfg_val(cfg, "preview_augs.row_gap",  DEF_ROW_GAP))

    # choose a comfortable tile size based on the original image
    ih, iw = img.shape[:2]
    tile_w = min(640, max(320, iw))  # clamp into [320..640]
    tile_h = min(640, max(320, ih))

    rows_imgs = []
    # header row
    rows_imgs.append(_row(img, msk, "Original", cfg, tile_w, tile_h, col_gap, header_h))

    # deterministic, labeled variants from config
    for name, fn, kwargs in _build_ops_from_cfg(cfg):
        i2, m2 = fn(img, msk, **kwargs)
        rows_imgs.append(_row(i2, m2, name, cfg, tile_w, tile_h, col_gap, header_h))

    # add a uniform vertical gap between rows, then vconcat
    if len(rows_imgs) > 1:
        g = np.zeros((row_gap, rows_imgs[0].shape[1], 3), np.uint8)
        stacked = [rows_imgs[0]]
        for r in rows_imgs[1:]:
            # make sure widths match exactly
            if r.shape[1] != stacked[-1].shape[1]:
                r = _pad_to_size(r, stacked[-1].shape[1], r.shape[0])
            stacked.extend([g, r])
        panel = cv2.vconcat(stacked)
    else:
        panel = rows_imgs[0]

    return panel, rows_imgs


# ------------------------------------------------------------------------------------
# Small config helpers
# ------------------------------------------------------------------------------------
def _cfg_pv(cfg, key, default=None):
    return cfg.get("preview_augs", {}).get(key, default)

def _case_dir(cfg, case_id):
    return os.path.join(cfg["work_root"], cfg["run_id"], case_id)

def _build_ops_from_cfg(cfg):
    """Translate config rows -> list[(label, fn, kwargs)]."""
    mapping = {
        "rotate":    _rotate_pair,
        "scale":     _scale_pair,
        "translate": _translate_pair,
        "jitter":    _jitter_img_only,
        "hflip":     _hflip_pair,
    }
    rows_cfg = _cfg_pv(cfg, "rows", []) or []
    ops = []
    for row in rows_cfg:
        name = row.get("name", row.get("op", "aug"))
        op   = row.get("op")
        fn   = mapping.get(op)
        if not fn:
            continue
        kwargs = {k: v for k, v in row.items() if k not in ("name", "op")}
        ops.append((name, fn, kwargs))
    return ops

# ------------------------------------------------------------------------------------
# Label / mask visualization
# ------------------------------------------------------------------------------------
def _put_label(img, text, pos=(12, 28)):
    if img is None:
        return None
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                2.6, (0, 255, 0), 3, cv2.LINE_AA)
    return img

def _mask_vis(msk, cfg=None):
    """
    Robust mask preview renderer.

    Modes:
      - "binary_any": show any non-zero label as white (membrane will show).
      - "index_color": colorize each class ID via a LUT for clear per-class view.
      - "grayscale_rescale": min-max normalize IDs -> 0..255 grayscale.

    Also supports optional dilation to make thin structures visible.
    """
    if msk is None:
        return np.zeros((32, 32, 3), np.uint8)

    pv = (cfg or {}).get("preview_augs", {})
    mp = pv.get("mask_preview", {}) if isinstance(pv, dict) else {}

    mode = mp.get("mode", "binary_any")  # "binary_any" | "index_color" | "grayscale_rescale"
    dilate_px = int(mp.get("dilate_px", 3))

    # ---- get a single-channel label image (uint8) ----
    if msk.ndim == 3:
        # If it's already a colorized PNG, convert to label-ish gray.
        # Heuristic: if it looks near-binary (unique in {0,255}), keep that.
        unique_vals = np.unique(msk.reshape(-1, msk.shape[-1]), axis=0)
        if msk.shape[2] == 3:
            gray = cv2.cvtColor(msk, cv2.COLOR_BGR2GRAY)
        else:
            gray = msk[..., 0].copy()
    else:
        gray = msk.copy()

    if gray.dtype != np.uint8:
        gray = cv2.convertScaleAbs(gray)

    # ---- render by mode ----
    if mode == "index_color":
        # map small integer IDs -> RGB colors
        # default palette: 0=black, 1=cyan, 2=yellow, 3=magenta, 4=green, 5=red
        default_colors = [
            (0, 0, 0),       # 0 background (BGR)
            (255, 255, 0),   # 1 -> cyan  (BGR)
            (0, 255, 255),   # 2 -> yellow
            (255, 0, 255),   # 3 -> magenta (membrane by default)
            (0, 255, 0),     # 4 -> green
            (0, 0, 255),     # 5 -> red
        ]
        colors = mp.get("class_colors", default_colors)
        # build a LUT up to max label
        max_lab = int(gray.max())
        lut = np.zeros((max_lab + 1, 3), np.uint8)
        for i in range(max_lab + 1):
            lut[i] = colors[i] if i < len(colors) else (128, 128, 128)
        vis = lut[gray]  # (H,W,3)
    elif mode == "grayscale_rescale":
        mn, mx = int(gray.min()), int(gray.max())
        if mx > mn:
            vis = cv2.convertScaleAbs(gray, alpha=255.0 / (mx - mn), beta=-255.0 * mn / (mx - mn))
        else:
            vis = np.zeros_like(gray, np.uint8)
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    else:
        # "binary_any": show any non-zero as white (membrane won’t disappear)
        binm = (gray > 0).astype(np.uint8) * 255
        vis = cv2.cvtColor(binm, cv2.COLOR_GRAY2BGR)

    # Optional dilation to thicken thin masks for visibility ONLY IN PREVIEW
    if dilate_px > 0:
        kernel = np.ones((dilate_px, dilate_px), np.uint8)
        vis = cv2.dilate(vis, kernel, iterations=1)

    return vis

# ------------------------------------------------------------------------------------
# Paired, mask-safe deterministic transforms (for preview)
# ------------------------------------------------------------------------------------
def _rotate_pair(img, msk, deg=6):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    img2 = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    msk2 = None if msk is None else cv2.warpAffine(msk, M, (w, h), flags=cv2.INTER_NEAREST,
                                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img2, msk2

def _scale_pair(img, msk, scale=1.03):
    h, w = img.shape[:2]
    nw, nh = int(w * scale), int(h * scale)
    img2 = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    msk2 = None if msk is None else cv2.resize(msk, (nw, nh), interpolation=cv2.INTER_NEAREST)

    # center-crop/pad back to original
    def center_to(orig_h, orig_w, arr, pad_val):
        h2, w2 = arr.shape[:2]
        if h2 >= orig_h and w2 >= orig_w:
            y0 = (h2 - orig_h) // 2
            x0 = (w2 - orig_w) // 2
            return arr[y0:y0 + orig_h, x0:x0 + orig_w]
        top = (orig_h - h2) // 2
        bot = orig_h - h2 - top
        left = (orig_w - w2) // 2
        right = orig_w - w2 - left
        return cv2.copyMakeBorder(arr, top, bot, left, right,
                                  cv2.BORDER_CONSTANT, value=pad_val)

    img2 = center_to(h, w, img2, (0, 0, 0))
    if msk2 is not None:
        msk2 = center_to(h, w, msk2, 0)
    return img2, msk2

def _translate_pair(img, msk, frac=0.02):
    """Shift right/down by a fraction of width/height (keeps size)."""
    h, w = img.shape[:2]
    dx, dy = int(w * frac), int(h * frac)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    img2 = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    msk2 = None if msk is None else cv2.warpAffine(msk, M, (w, h), flags=cv2.INTER_NEAREST,
                                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img2, msk2

def _hflip_pair(img, msk):
    return cv2.flip(img, 1), (None if msk is None else cv2.flip(msk, 1))

def _jitter_img_only(img, msk, b=0.10, c=0.10, s=0.10, h=0.05):
    """Brightness/contrast/saturation/hue jitter on image only; mask untouched."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * (1.0 + b), 0, 255)   # brightness
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + s), 0, 255)   # saturation
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    out = cv2.convertScaleAbs(out, alpha=(1.0 + c), beta=0)    # contrast-ish
    return out, msk

# ------------------------------------------------------------------------------------
# Directory picking and name mapping
# ------------------------------------------------------------------------------------
def _guess_frame_root(case_root, prefer_resized=True):
    frames = [os.path.join(case_root, d) for d in PREF_COLOR_DIRS]
    masks  = [os.path.join(case_root, d) for d in PREF_MASK_DIRS]
    if prefer_resized:
        # keep order; frames_resized/masks_resized already first
        pass
    frames = [p for p in frames if os.path.isdir(p) and any(os.scandir(p))]
    masks  = [p for p in masks  if os.path.isdir(p) and any(os.scandir(p))]
    return (frames[0] if frames else None), (masks[0] if masks else None)

def _guess_mask_path_from_roots(img_path, frames_root, masks_root):
    if not masks_root:
        return None
    name = os.path.splitext(os.path.basename(img_path))[0]
    # strip dbg_ if present
    if name.startswith("dbg_"):
        name = name[4:]
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(masks_root, name + ext)
        if os.path.isfile(p):
            return p
    return None

def _pad_to_width(img, width):
    """Right-pad to given width with black to make rows equal width for vconcat."""
    img = _ensure_bgr_u8(img)
    h, w = img.shape[:2]
    if w == width:
        return img
    if w < width:
        pad = width - w
        return cv2.copyMakeBorder(img, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    # if wider (shouldn’t happen), clip
    return img[:, :width]

def _resize_tile_keep_h(tile, max_w=None):
    """Shrink tile by width (keep aspect). Use INTER_AREA for downscale quality."""
    if tile is None or not max_w or tile.shape[1] <= max_w:
        return tile
    h, w = tile.shape[:2]
    new_w = int(max_w)
    new_h = int(round(h * (new_w / float(w))))
    return cv2.resize(tile, (new_w, new_h), interpolation=cv2.INTER_AREA)

def _strip_multi_columns(tiles, cols=3, pad=8, max_w=None, bg=(0,0,0)):
    """
    tiles: list of HxWx3 tiles (each tile already has [image|mask] side-by-side with a label).
    Arrange into N rows × 'cols' columns, keeping one final image (a 'strip').
    """
    if not tiles:
        return None
    # 1) optionally shrink tiles to max_w
    tiles = [_resize_tile_keep_h(t, max_w) for t in tiles]

    # 2) group per row
    rows = [tiles[i:i+cols] for i in range(0, len(tiles), cols)]

    # 3) equalize heights within each row and hconcat
    row_imgs = []
    for rtiles in rows:
        # target height = min height (to avoid upscaling)
        tgt_h = min(t.shape[0] for t in rtiles)
        r_resized = [cv2.resize(t, (int(t.shape[1] * (tgt_h / t.shape[0])), tgt_h),
                                interpolation=cv2.INTER_AREA) for t in rtiles]
        # insert horizontal padding
        if pad > 0 and len(r_resized) > 1:
            pads = [np.full((tgt_h, pad, 3), bg, dtype=np.uint8) for _ in range(len(r_resized)-1)]
            row = r_resized[0]
            for t, p in zip(r_resized[1:], pads):
                row = cv2.hconcat([row, p, t])
        else:
            row = cv2.hconcat(r_resized)
        row_imgs.append(row)

    # 4) vconcat with vertical padding
    if pad > 0 and len(row_imgs) > 1:
        max_w = max(r.shape[1] for r in row_imgs)
        # pad rows to same width
        row_padded = []
        for r in row_imgs:
            if r.shape[1] < max_w:
                delta = max_w - r.shape[1]
                rightpad = np.full((r.shape[0], delta, 3), bg, dtype=np.uint8)
                r = cv2.hconcat([r, rightpad])
            row_padded.append(r)
        pads_v = [np.full((pad, max_w, 3), bg, dtype=np.uint8) for _ in range(len(row_padded)-1)]
        strip = row_padded[0]
        for r, p in zip(row_padded[1:], pads_v):
            strip = cv2.vconcat([strip, p, r])
    else:
        strip = cv2.vconcat(row_imgs) if len(row_imgs) > 1 else row_imgs[0]

    return strip


def _tight_crop(img, thresh=12, margin=6):
    """
    Preview-only: remove dark vignette so labels sit closer to the retina.
    Keeps a small margin. If nothing bright is found, returns original.
    """
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = (gray > thresh).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return img
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    y0 = max(0, y0 - margin); y1 = min(img.shape[0]-1, y1 + margin)
    x0 = max(0, x0 - margin); x1 = min(img.shape[1]-1, x1 + margin)
    return img[y0:y1+1, x0:x1+1]


# ------------------------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------------------------
def run(cfg, cases_sel):
    # one_strip   = bool(_cfg_pv(cfg, "one_strip", False))
    # scale_up    = float(_cfg_pv(cfg, "scale_up", 1.0))
    prefer_resz = bool(_cfg_pv(cfg, "prefer_resized", True))
    max_images_per_case = cfg.get("preview_augs", {}).get('max_images_per_case', 6)
    save_root = os.path.join(cfg["work_root"], cfg["run_id"], "training", "aug_previews")
    prepare_output_dir(save_root, allow_overwrite=True, step_name="preview_augs")

    for c in cfg["cases"]:
        if c["case_id"] not in cases_sel:
            continue

        case_root = _case_dir(cfg, c["case_id"])
        frames_root, masks_root = _guess_frame_root(case_root, prefer_resized=prefer_resz)
        if not frames_root:
            continue

        imgs = sorted(
            glob(os.path.join(frames_root, "*.jpg")) +
            glob(os.path.join(frames_root, "*.png"))
        )[:max_images_per_case]

        for p_img in imgs:
            img = cv2.imread(p_img)
            if img is None:
                continue
            p_msk = _guess_mask_path_from_roots(p_img, frames_root, masks_root)
            msk = cv2.imread(p_msk, cv2.IMREAD_UNCHANGED) if p_msk else None


            panel, rows = _panel_for(cfg, img, msk)
            base = os.path.splitext(os.path.basename(p_img))[0]

            cols = int(_cfg_pv(cfg, "cols", 3))
            tile_maxw = int(_cfg_pv(cfg, "tile_max_w", 420))
            pad_px = 8
            # strip = _strip_multi_columns(rows, cols=cols, pad=pad_px, max_w=tile_maxw)
            strip = _strip_multi_columns(rows, cols=cols, pad=4, max_w=tile_maxw)
            # final readability scaling
            scale_up = float(_cfg_pv(cfg, "scale_up", 1.4))
            if scale_up != 1.0:
                strip = cv2.resize(strip, None, fx=scale_up, fy=scale_up, interpolation=cv2.INTER_NEAREST)

            out_path = os.path.join(save_root, f"{c['case_id']}_{base}.png")
            cv2.imwrite(out_path, strip)
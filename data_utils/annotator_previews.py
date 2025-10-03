import os

import cv2
import numpy as np
from tqdm import tqdm

from data_utils.file_utils import prepare_output_dir

"""
Annotator preview transforms for retinal surgery frames (ERM context).

This module generates side-by-side preview tiles to help *humans* annotate
membrane vs. retina. The goal is *visual discrimination* (not model pre-processing):
boost the cues that make the ERM flap and tools easier to see.

Included techniques (ranked by practical usefulness for annotators):

1) CLAHE (color-preserving)
   - What: Local contrast enhancement limited to avoid noise blow-up.
   - How: Convert BGR→LAB; apply CLAHE to L channel; merge back to BGR.
   - Effect: Aim a strong separation of stained vs. unstained tissue; preserves color.
   - OpenCV: cv2.createCLAHE; cvtColor LAB <-> BGR
   - Refs: OpenCV hist/CLAHE docs; Pizer et al., 1987 (adaptive hist eq.)

2) Unsharp Masking
   - What: Edge-accentuating sharpening (high-boost).
   - How: Gaussian blur then weighted sum (orig * 1.5 − blur * 0.5).
   - Effect: Crisper instrument tips and membrane folds/edges.
   - OpenCV: GaussianBlur, addWeighted
   - Refs: Bovik, Handbook of Image & Video Processing (2000)

3) Gamma Correction
   - What: Nonlinear brightness scaling.
   - How: Per-channel LUT with γ≈1.5.
   - Effect: Aims to lift dim/transparent membrane while compressing highlights.
   - OpenCV: cv2.LUT
   - Refs: Bankman, Handbook of Medical Image Processing (2009)

4) Channel Separations / Ratios (G-only, B-only, 2-Ch R+B, R/B ratio)
   - What: Simple spectral views to exploit dye/tissue color differences.
   - How: Split/merge channels; robust ratio with eps + min-max norm.
   - Effect: Emphasizes blue-dyed membrane vs. reddish retina; quick wins.
   - OpenCV: split/merge, cv2.cvtColor (for grayscale→BGR expansion)
   - Refs: OpenCV channel ops; Abràmoff et al., 2003 (retinal color analysis)

5) LAB-L (Lightness only)
   - What: Illumination/contrast view without hue.
   - How: BGR→LAB; keep L channel; expand to 3-ch for tiling.
   - Effect: Highlights intensity boundaries (flaps/edges) without color bias.
   - OpenCV: cvtColor

6) False-color (HSV)
   - What: Pseudo-coloring of a single channel (e.g., Blue) into HSV space.
   - How: Normalize channel→Value; fix Hue (~30°) & moderate Saturation.
   - Effect: Adds separable color contrast without hallucinating edges.
   - OpenCV: cvtColor HSV<->BGR

7) Gabor Filter Bank (texture emphasis)
   - What: Oriented band-pass filters to enhance streaks/striations.
   - How: 21×21 kernels at 0°,45°,90°,135°; max-response; normalize.
   - Effect: Accentuates oriented folds/texture in the membrane.
   - OpenCV: getGaborKernel, filter2D
   - Refs: Daugman, 1985 (Gabor in vision); texture analysis in medical imaging.

8) PCA PC1 (unsupervised channel mixing)
   - What: First principal component of RGB per frame.
   - How: OpenCV PCACompute/PCAProject; normalize result to 0..255.
   - Effect: Data-driven grayscale maximizing variance; sometimes separates dye vs. tissue.
   - OpenCV: cv2.PCACompute, cv2.PCAProject
   - Refs: Jolliffe, Principal Component Analysis.

Design notes
------------
• All outputs are converted to 3-channel uint8 BGR and resized to the original H×W
  before tiling → robust hconcat/vconcat with labels on top.
• These views are intended as *annotation aids*. Keep raw color frames as the
  source of truth for model training unless clinical sign-off decides otherwise.
• Toggle which tiles to show via `config.yaml -> previews.include` (list of names).

Key OpenCV doc links
--------------------
- Image I/O               : https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html
- Hist/CLAHE              : https://docs.opencv.org/4.x/d6/dc7/group__imgproc__hist.html
- Filtering (Gaussian etc): https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html
- LUT                     : https://docs.opencv.org/4.x/d2/de8/group__core__array.html#ga56dcd90d3cb3d7ef12a10f6d88af3ac3
- Gabor                   : https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html#ga90a168eb964f969e4ef58f220fbe89ea
- PCA                     : https://docs.opencv.org/4.x/d1/dee/classcv_1_1PCA.html
"""


# ---------- helpers ----------

def _ensure_bgr(img, target_shape=None):
    """Return 3ch uint8 BGR, optionally resized to target_shape (H,W)."""
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img)
    if target_shape is not None and (img.shape[0] != target_shape[0] or img.shape[1] != target_shape[1]):
        img = cv2.resize(img, (target_shape[1], target_shape[0]))
    return img

def _label(im, text):
    cv2.putText(im, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3, cv2.LINE_AA)
    return im

def _safe_ratio(num, den, eps=1e-6):
    num = num.astype(np.float32)
    den = den.astype(np.float32)
    r = num / (den + eps)
    # robust min-max normalize to 0..255
    r = r - r.min()
    if r.max() > 0:
        r = r / r.max()
    return (r * 255.0).clip(0,255).astype(np.uint8)

# ---------- transforms (color/contrast) ----------

def t_original(img):  # baseline
    return img.copy()

def t_clahe_color(img):
    """
    CLAHE (color-preserving)
    Converts BGR→LAB, applies CLAHE to L (lightness), merges back to BGR.
    Effect: boosts local contrast without color shifts; good for stained/unstained
    separation and subtle ERM boundaries.
    OpenCV: cv2.createCLAHE, cv2.cvtColor
    Ref: Pizer et al., 1987; OpenCV hist/CLAHE docs.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    L2 = clahe.apply(L)
    out = cv2.cvtColor(cv2.merge((L2, A, B)), cv2.COLOR_LAB2BGR)
    return out

def t_unsharp(img, ksize=9, sigma=10.0, amount=1.5):
    """
    Unsharp masking (high-boost sharpening).
    Effect: accentuates edges (tools, ERM folds).
    Impl: GaussianBlur → addWeighted(original, 1+amount, blur, -amount).
    OpenCV: GaussianBlur, addWeighted.
    Ref: Bovik (2000), classic image enhancement.
    """
    blur = cv2.GaussianBlur(img, (ksize, ksize), sigma)
    out = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
    return out

def t_gamma(img, gamma=1.5):
    """
    Gamma correction (nonlinear brightness).
    Effect: lifts dark/transparent membrane; compresses highlights.
    Impl: per-channel LUT with γ (default ~1.5).
    OpenCV: cv2.LUT.
    Ref: Bankman (2009), medical imaging preproc.
    """
    inv = 1.0 / gamma
    table = (np.arange(256) / 255.0) ** inv
    table = (table * 255.0).astype(np.uint8)
    return cv2.LUT(img, table)

# ---------- channel separations / derived channels ----------

def t_green_only(img):
    """
    Green channel view (grayscale expanded to 3-ch).
    Effect: removes hue; shows intensity where G is strongest.
    Useful when retina contrast appears mainly in G.
    OpenCV: split, cvtColor.
    """
    g = img[:,:,1]
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

def t_blue_only(img):
    """
    Blue channel view.
    Effect: emphasizes Brilliant Blue dye regions vs. background.
    OpenCV: split, cvtColor.
    """
    b = img[:,:,0]
    return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)

def t_twoch_rb(img):
    """
    2-Channel (R+B) composite, green suppressed.
    Effect: exaggerates blue-dyed membrane vs. reddish retina without full
    false color; simple spectral separation.
    OpenCV: split/merge.
    """
    """2-Ch (R+B): show blue and red, suppress green."""
    b, g, r = cv2.split(img)
    # map as: B->B, R->R, G->0
    out = cv2.merge([b, np.zeros_like(g), r])
    return out

def t_r_over_b(img):
    """
    R/B ratio (robust).
    Effect: highlights areas where red dominates over blue (or vice versa if inverted).
    Impl: ratio with epsilon; min-max normalize to 0..255; expand to 3-ch.
    OpenCV/NumPy ops.
    Ref: Channel-ratio techniques commonly used in ophthalmic image analysis.
    """
    """R/B ratio (robust). Often complements B/G when blue dye present."""
    b, g, r = cv2.split(img)
    ratio = _safe_ratio(r, b)
    return cv2.cvtColor(ratio, cv2.COLOR_GRAY2BGR)

def t_lab_L(img):
    """
    LAB-L (lightness only).
    Effect: removes hue; retains illumination/contrast edges.
    OpenCV: cvtColor.
    """
    """Lightness only; removes hue, keeps illumination/contrast."""
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:,:,0]
    return cv2.cvtColor(L, cv2.COLOR_GRAY2BGR)

def t_false_color_hsv(img, channel="B"):
    """
    False-color composite in HSV.
    Effect: maps one informative channel to Value while fixing Hue (~orange)
    and moderate Saturation → creates separable color contrast for annotators
    without inventing edges.
    OpenCV: cvtColor HSV<->BGR.
    """
    """
    Map one channel to HSV for pseudo-coloring:
    - value := normalized chosen channel
    - hue := fixed (e.g., 30°/orange) to avoid weird tints
    """
    b, g, r = cv2.split(img)
    ch = {"B": b, "G": g, "R": r}.get(channel, g)
    ch = ch.astype(np.float32)
    ch = (ch - ch.min()) / (ch.max() - ch.min() + 1e-6)
    V = (ch * 255).astype(np.uint8)
    H = np.full_like(V, 30, dtype=np.uint8)   # ~orange
    S = np.full_like(V, 200, dtype=np.uint8)  # fairly saturated
    hsv = cv2.merge([H, S, V])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr

def t_gabor_bank(img):
    """
    Gabor filter bank (0°,45°,90°,135°; max response).
    Effect: enhances oriented textures/striations, sometimes revealing ERM folds.
    OpenCV: getGaborKernel, filter2D; normalize to 0..255; expand to 3-ch.
    Ref: Daugman (1985); texture analysis in medical imaging.
    """
    """Max response of a small oriented Gabor bank (grayscale → 3ch)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    acc = np.zeros_like(gray, dtype=np.float32)
    thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    for th in thetas:
        k = cv2.getGaborKernel((21,21), 8.0, th, 10.0, 0.5, 0, ktype=cv2.CV_32F)
        resp = cv2.filter2D(gray, cv2.CV_32F, k)
        np.maximum(acc, resp, out=acc)
    acc = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(acc, cv2.COLOR_GRAY2BGR)

def t_pca_pc1(img):
    """
    PCA PC1 (unsupervised spectral mixing per frame).
    Effect: grayscale projection maximizing variance; may separate dye vs tissue.
    Impl: OpenCV PCACompute/PCAProject on float32; safe normalization; 3-ch expand.
    OpenCV: cv2.PCACompute, cv2.PCAProject.
    Ref: Jolliffe, Principal Component Analysis.
    """
    """
    Robust PCA (PC1) using OpenCV:
      - float32 data with OpenCV's PCACompute / PCAProject (stable & fast)
      - guards against NaN/Inf and near-constant images
      - returns 3-channel BGR uint8 image
    """
    h, w, _ = img.shape

    # Flatten to (N,3) in float32
    X = img.reshape(-1, 3).astype(np.float32)

    # Clean any nans
    X = np.nan_to_num(X, nan=0.0, posinf=255.0, neginf=0.0)

    # If image is constant -> zeros
    if not np.isfinite(X).all() or X.var() < 1e-6:
        g = np.zeros((h, w), dtype=np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    # OpenCV PCA (keeps things numerically well-behaved)
    # mean: (1,3), eigenvectors: (3,3) sorted by descending eigenvalue
    mean, eigenvectors = cv2.PCACompute(X, mean=None, maxComponents=1)
    if eigenvectors is None or eigenvectors.shape[0] == 0:
        g = np.zeros((h, w), dtype=np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    pc1 = eigenvectors[0:1, :]  # shape (1,3)

    # Project onto PC1 → (N,1)
    proj = cv2.PCAProject(X, mean, pc1)
    proj = proj.reshape(h, w)

    # Normalize to 0..255
    pmin = float(np.min(proj))
    pmax = float(np.max(proj))
    if not np.isfinite(pmin) or not np.isfinite(pmax) or (pmax - pmin) < 1e-6:
        g = np.zeros((h, w), dtype=np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    g = ((proj - pmin) / (pmax - pmin) * 255.0).astype(np.uint8)

    # Return as 3-channel
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


DEFAULT_ORDER = [
    ("Original",        t_original),
    ("CLAHE",           t_clahe_color),
    ("Unsharp",         t_unsharp),
    ("Gamma correct",           t_gamma),
    ("G-only",          t_green_only),
    ("B-only",          t_blue_only),
    ("2-Ch (R+B)",      t_twoch_rb),
    ("R/B ratio",       t_r_over_b),
    ("LAB-L",           t_lab_L),
    ("False-color (B)", t_false_color_hsv),
    ("Gabor (bank)",    t_gabor_bank),
    ("PCA PC1",         t_pca_pc1),
]

def save_previews(
    in_dir: str,
    out_dir: str,
    allow_overwrite: bool = False,
    include: list[str] | None = None,
):
    """
    Build a labeled panel per frame with selected transforms.
      - include: optional list of names to keep (subset of DEFAULT_ORDER labels)
    """
    prepare_output_dir(out_dir, allow_overwrite, step_name="annotator_previews")

    # choose transforms
    pipeline = [(n,f) for (n,f) in DEFAULT_ORDER if (include is None or n in include)]
    if not pipeline:
        pipeline = DEFAULT_ORDER[:]

    # files
    exts = (".jpg",".jpeg",".png",".bmp")
    files = sorted([f for f in os.listdir(in_dir) if f.lower().endswith(exts)])

    for f in tqdm(files, desc="annotator_previews"):
        path = os.path.join(in_dir, f)
        img  = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue

        H, W = img.shape[:2]
        tiles = []
        for name, fn in pipeline:
            try:
                out = fn(img)
                out = _ensure_bgr(out, (H, W))
                tiles.append(_label(out, name))
            except Exception:
                # skip failed transform for this image
                continue

        if not tiles:
            continue

        # grid: 4 tiles per row
        row_w = 4
        rows = [cv2.hconcat(tiles[i:i+row_w]) for i in range(0, len(tiles), row_w)]
        # pad last row if needed (to keep vconcat happy)
        last = rows[-1]
        need = row_w - (len(tiles) % row_w) if (len(tiles) % row_w) else 0
        if need and tiles:
            pad = np.zeros_like(tiles[0])
            padded = [pad]*need
            rows[-1] = cv2.hconcat([last] + padded) if last.ndim > 0 else last
        panel = cv2.vconcat(rows)

        cv2.imwrite(os.path.join(out_dir, f), panel)
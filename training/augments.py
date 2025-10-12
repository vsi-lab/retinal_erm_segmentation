# training/augments.py
from typing import Tuple

import cv2
import numpy as np

"""
Augmentation notes
	•	Rotate +6° → Rotates the image and mask slightly (6 degrees clockwise). Helps the model handle small orientation variations.
	•	Scale ×1.03 → Zooms in by 3%. Simulates slight magnification changes from the surgical camera.
	•	Translate 3% → Shifts the image and mask by ~3% of width/height. Mimics small movements of the surgical field.
	•	Color Jitter → Randomly perturbs brightness, contrast, saturation, and hue. Improves robustness to lighting variations.
	•	H-Flip → Flips image and mask horizontally. Helps generalize across mirrored surgical views.
"""

def _affine(img, msk, M, dsize):
    # Border = black; masks use NEAREST
    im = cv2.warpAffine(img, M, dsize, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mm = cv2.warpAffine(msk, M, dsize, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return im, mm

class LightAugmentor:
    """
    Aspect-preserving, mask-safe augmentations:
      - small rotate
      - mild scale / translate
      - optional H-flip
      - photometric jitter (b,c,s,h) on image ONLY
    """
    def __init__(self,
                 target_size: Tuple[int,int],
                 rotate_deg=8,
                 scale_range=(0.97, 1.03),
                 translate_frac=0.02,
                 hflip_prob=0.0,
                 jitter=(0.1, 0.1, 0.1, 0.05)):
        self.H, self.W = target_size
        self.rotate_deg = float(rotate_deg)
        self.scale_range = scale_range
        self.translate_frac = translate_frac
        self.hflip_prob = float(hflip_prob)
        self.jitter = jitter

    def __call__(self, img, msk):
        H, W = img.shape[:2]
        cx, cy = W * 0.5, H * 0.5

        # geometric
        ang = np.random.uniform(-self.rotate_deg, self.rotate_deg)
        scl = np.random.uniform(self.scale_range[0], self.scale_range[1])
        tx = np.random.uniform(-self.translate_frac, self.translate_frac) * W
        ty = np.random.uniform(-self.translate_frac, self.translate_frac) * H

        M = cv2.getRotationMatrix2D((cx, cy), ang, scl)
        M[:, 2] += (tx, ty)
        img, msk = _affine(img, msk, M, (W, H))

        # horizontal flip (optional)
        if np.random.rand() < self.hflip_prob:
            img = cv2.flip(img, 1)
            msk = cv2.flip(msk, 1)

        # photometric jitter on image (keep mask untouched)
        b_delta, c_delta, s_delta, h_delta = self.jitter
        # brightness / contrast
        alpha = 1.0 + np.random.uniform(-c_delta, c_delta)
        beta  = 255.0 * np.random.uniform(-b_delta, b_delta)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # saturation / hue (convert to HSV)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:,:,1] *= (1.0 + np.random.uniform(-s_delta, s_delta))
        hsv[:,:,0] += (180.0 * np.random.uniform(-h_delta, h_delta))
        hsv[:,:,1] = np.clip(hsv[:,:,1], 0, 255)
        hsv[:,:,0] = np.mod(hsv[:,:,0], 180.0)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return img, msk

    # ---------- deterministic single-effect variants for preview ----------
    def demo_variants(self, img, msk):
        """Return a list of (label, img_aug, msk_aug) each showcasing ONE effect."""
        H, W = img.shape[:2]
        cx, cy = W * 0.5, H * 0.5
        out = []

        # Rotate
        M = cv2.getRotationMatrix2D((cx, cy),  +self.rotate_deg, 1.0)
        out.append(("Rotate", *_affine(img, msk, M, (W, H))))

        # Scale
        M = cv2.getRotationMatrix2D((cx, cy), 0.0, self.scale_range[1])
        out.append(("Scale+", *_affine(img, msk, M, (W, H))))

        # Translate
        tx = self.translate_frac * W
        ty = self.translate_frac * H
        M = np.float32([[1,0,tx],[0,1,ty]])
        out.append(("Translate", *_affine(img, msk, M, (W, H))))

        # H-Flip (shown regardless of prob since this is preview)
        out.append(("H-Flip", cv2.flip(img,1), cv2.flip(msk,1)))

        # Photometric (fix deltas to show effect)
        b_delta, c_delta, s_delta, h_delta = self.jitter
        alpha = 1.0 + c_delta
        beta  = 255.0 * b_delta
        jimg = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        hsv = cv2.cvtColor(jimg, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:,:,1] *= (1.0 + s_delta)
        hsv[:,:,0] += (180.0 * h_delta)
        hsv[:,:,1] = np.clip(hsv[:,:,1], 0, 255); hsv[:,:,0] = np.mod(hsv[:,:,0], 180.0)
        jimg = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        out.append(("Photometric", jimg, msk.copy()))
        return out
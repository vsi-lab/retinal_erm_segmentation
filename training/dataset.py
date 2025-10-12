# training/dataset.py
import cv2
import numpy as np
from torch.utils.data import Dataset


def _letterbox(img, target_hw):
    th, tw = target_hw
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    top = (th - nh) // 2; left = (tw - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, (scale, left, top)

def _letterbox_mask(msk, target_hw):
    th, tw = target_hw
    h, w = msk.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(msk, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((th, tw), dtype=msk.dtype)
    top = (th - nh) // 2; left = (tw - nw) // 2
    canvas[top:top+nh, left:left+nw] = resized
    return canvas, (scale, left, top)

class SegPairDataset(Dataset):
    """
    Reads (image, mask) pairs from lists of frame paths. Mask selection is
    controlled by flags rather than num_classes:
      - use_maskcrop:     frames_maskcrop + masks_multiclass_crop (else frames_dedup/frames_cropped + masks_multiclass)
      - use_binary_masks: convert mask to {0,1} on the fly
    """
    def __init__(self, image_paths, cfg_train, transform=None):
        self.image_paths = image_paths
        self.cfg = cfg_train
        self.transform = transform
        self.target_hw = tuple(cfg_train["target_size"])  # (H,W)

    def _mask_path_for(self, img_path):
        if self.cfg.get("use_maskcrop", False):
            return img_path.replace("/frames_maskcrop/", "/masks_multiclass_crop/").replace(".jpg", ".png")
        else:
            # default: use multiclass masks aligned to dedup/cropped frames
            return img_path.replace("/frames_cropped/", "/masks_multiclass/").replace("/frames_dedup/", "/masks_multiclass/").replace(".jpg", ".png")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        ip = self.image_paths[idx]
        mp = self._mask_path_for(ip)

        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        msk = cv2.imread(mp, cv2.IMREAD_UNCHANGED)

        if msk is None:
            # fall back to grayscale read if needed
            msk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)

        # normalize mask to single channel int
        if msk.ndim == 3:
            # many label exports are single-channel PNG; if 3, take first
            msk = msk[:, :, 0]

        # letterbox BOTH (no aspect distortion)
        img, _ = _letterbox(img, self.target_hw)
        msk, _ = _letterbox_mask(msk, self.target_hw)

        if self.cfg.get("use_binary_masks", False):
            # convert any non-zero label to 1
            msk = (msk > 0).astype(np.uint8)

        if self.transform is not None:
            img, msk = self.transform(img, msk)

        # → to tensors (you already have torch code in your train loop; keep as-is)
        return img, msk
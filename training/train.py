# training/train.py
import os
from typing import Dict, Any, List

import torch
from torch import nn
from torch.utils.data import DataLoader

from .augments import LightAugmentor
from .dataset import SegPairDataset

# ---- try to import your UNet from models/ ----
try:
    from models.unet import UNet  # must accept (n_channels=3, n_classes=...)
except Exception as e:
    # tiny fallback if models.unet is missing
    class DoubleConv(nn.Module):
        def __init__(self, in_c, out_c):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
            )
        def forward(self, x): return self.net(x)

    class UNet(nn.Module):
        def __init__(self, n_channels=3, n_classes=2):
            super().__init__()
            self.enc1 = DoubleConv(n_channels, 32)
            self.enc2 = DoubleConv(32, 64)
            self.pool = nn.MaxPool2d(2)
            self.dec1 = DoubleConv(64, 32)
            self.outc = nn.Conv2d(32, n_classes, 1)
        def forward(self, x):
            x1 = self.enc1(x); x2 = self.pool(x1)
            x3 = self.enc2(x2)
            x4 = nn.functional.interpolate(x3, scale_factor=2, mode='bilinear', align_corners=False)
            x5 = self.dec1(x4)
            return self.outc(x5)

def _resolve(cfg: Dict[str,Any]) -> Dict[str,Any]:
    def repl(v):
        if isinstance(v, str):
            return v.replace("{work_root}", cfg["work_root"]).replace("{data_root}", cfg["data_root"]).replace("{run_id}", cfg["run_id"])
        if isinstance(v, list): return [repl(x) for x in v]
        if isinstance(v, dict): return {k: repl(val) for k, val in v.items()}
        return v
    return repl(cfg)

def _case_dir(cfg, case_id): return os.path.join(cfg["work_root"], cfg["run_id"], case_id)

def _pick_img_dir(base):
    for d in ("frames_maskcrop","frames_cropped","frames_dedup","frames_raw"):
        p = os.path.join(base, d)
        if os.path.isdir(p) and any(x.name.lower().endswith((".jpg",".png")) for x in os.scandir(p)): return p
    return None

def _pick_msk_dir(base, num_classes):
    # prefer cropped
    candidates = ["masks_multiclass_crop","masks_multiclass"]
    if num_classes == 2:
        candidates = ["masks_binary"] + candidates
    for d in candidates:
        p = os.path.join(base, d)
        if os.path.isdir(p) and any(x.name.lower().endswith((".png",".jpg")) for x in os.scandir(p)):
            return p
    return None

def _build_pairs(cfg, split_names: List[str], num_classes: int):
    pairs = []
    for cid in split_names:
        base = _case_dir(cfg, cid)
        ip = _pick_img_dir(base); mp = _pick_msk_dir(base, num_classes)
        if ip and mp: pairs.append((ip, mp))
    if not pairs:
        raise RuntimeError(f"No train/val dirs found for cases: {split_names}")
    return pairs

def _dice_coeff(logits, target, eps=1e-7):
    if logits.shape[1] == 1:     # binary
        probs = torch.sigmoid(logits)
        pred = probs
        target = target.float()
    else:                         # multiclass (soft dice over channels)
        probs = torch.softmax(logits, dim=1)
        target = nn.functional.one_hot(target.long(), num_classes=logits.shape[1]).permute(0,3,1,2).float()
        pred = probs
    inter = (pred * target).sum(dim=(2,3))
    denom = (pred + target).sum(dim=(2,3)).clamp(min=eps)
    dice = (2*inter / denom).mean()
    return dice

def _make_augmentor(cfg_train, cfg_resize):
    target = tuple(cfg_train.get("target_size", cfg_resize.get("target_size", [512,512])))
    return LightAugmentor(
        target_size=target,
        pad_rgb=tuple(cfg_resize.get("pad_value_rgb",[0,0,0])),
        pad_mask_val=int(cfg_resize.get("pad_value_mask",0)),
        max_rotate_deg=float(cfg_train.get("max_rotate_deg",8)),
        scale_range=tuple(cfg_train.get("scale_range",[0.97,1.03])),
        translate_frac=float(cfg_train.get("translate_frac",0.02)),
        hflip=False,  # keep clinical orientation
        do_color_jitter=bool(cfg_train.get("do_color_jitter",True)),
        jitter_brightness=0.10,
        jitter_contrast=0.10
    )

def run(cfg: Dict[str,Any]):
    """
    Train entrypoint. Expects a dict loaded from config.yaml.
    Uses:
      cfg['train'], cfg['splits'], cfg['work_root'], cfg['run_id'], cfg['data_root'], cfg['resize']
    """
    cfg = _resolve(cfg)
    tr = cfg["train"]; sp = cfg["splits"]

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    os.makedirs(tr["save_dir"], exist_ok=True)

    # datasets
    augmentor = _make_augmentor(tr, cfg.get("resize", {}))
    train_pairs = _build_pairs(cfg, sp.get("train", []), tr["num_classes"])
    val_pairs   = _build_pairs(cfg, sp.get("val", []),   tr["num_classes"]) if sp.get("val") else []

    ds_train = SegPairDataset(train_pairs, num_classes=tr["num_classes"], augment=augmentor)
    dl_train = DataLoader(ds_train, batch_size=tr["batch_size"], shuffle=True, num_workers=tr["num_workers"])

    if val_pairs:
        ds_val = SegPairDataset(val_pairs, num_classes=tr["num_classes"], augment=_make_augmentor(tr, cfg.get("resize", {})))
        dl_val = DataLoader(ds_val, batch_size=tr["batch_size"], shuffle=False, num_workers=tr["num_workers"])
    else:
        ds_val, dl_val = None, None

    # model & losses
    model = UNet(n_channels=3, n_classes=tr["num_classes"]).to(device)
    if tr["num_classes"] == 2:
        bce = nn.BCEWithLogitsLoss()
        def loss_fn(logits, y):
            l = bce(logits, y)
            if tr.get("use_dice", True):
                return l + (1.0 - _dice_coeff(logits, y))
            return l
    else:
        ce = nn.CrossEntropyLoss()
        def loss_fn(logits, y):
            return ce(logits, y) + (1.0 - _dice_coeff(logits, y))

    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])

    # train loop
    for epoch in range(1, int(tr["epochs"])+1):
        model.train()
        ep_loss, ep_dice = 0.0, 0.0
        for x, y, _ in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            ep_dice += _dice_coeff(logits.detach(), y).item()
        n = len(dl_train)
        print(f"[train] epoch {epoch} loss={ep_loss/n:.4f} dice={ep_dice/n:.4f}")

        # val
        if dl_val:
            model.eval()
            with torch.no_grad():
                vl, vd = 0.0, 0.0
                for x, y, _ in dl_val:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    vl += loss_fn(logits, y).item()
                    vd += _dice_coeff(logits, y).item()
            vn = len(dl_val)
            print(f"[val]   epoch {epoch} loss={vl/vn:.4f} dice={vd/vn:.4f}")

        # checkpoint
        if epoch % max(1, int(tr.get("ckpt_every", 5))) == 0 or epoch == int(tr["epochs"]):
            ck = os.path.join(tr["save_dir"], f"epoch_{epoch:03d}.pt")
            torch.save({"epoch": epoch, "model": model.state_dict(), "cfg": tr}, ck)
            print(f"[ckpt]  saved {ck}")
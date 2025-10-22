# train.py
import os
import time
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

"""
Unverified attempt: Supports both UNet + dual head as Option C) i.e. segmentation using masks + phase tag classifier
"""


# ------ simple UNet import (replace with your model import if different)
# Expect forward(x) -> seg_logits (B, C, H, W)
from models.unet import UNet  # adjust if your path/name differs
from training.augments import LightAugmentor  # your existing paired augmentor
from training.dataset import SegPairDataset


# ------ tiny phase head (image -> phase logits)
class TinyPhaseHead(nn.Module):
    def __init__(self, num_phases):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.bn2 = nn.BatchNorm2d(32)
        self.fc = nn.Linear(32, num_phases)

    def forward(self, x):
        # x: (B,3,H,W) in [0,1]
        z = F.relu(self.bn1(self.conv1(x)))
        z = F.relu(self.bn2(self.conv2(z)))
        z = F.adaptive_avg_pool2d(z, (1,1)).flatten(1)  # (B,32)
        return self.fc(z)  # (B, num_phases)

# ------ losses
def dice_loss(logits, target, eps=1e-6):
    # logits: (B,C,H,W)  target: (B,H,W) int64
    num_classes = logits.shape[1]
    tgt_1h = F.one_hot(target.clamp(min=0), num_classes=num_classes).permute(0,3,1,2).float()
    probs = torch.softmax(logits, dim=1)
    inter = (probs * tgt_1h).sum(dim=(2,3))
    denom = probs.sum(dim=(2,3)) + tgt_1h.sum(dim=(2,3)) + eps
    dice = 1.0 - (2.0 * inter / denom).mean()
    return dice

def bce_or_ce_loss(logits, target):
    # multi-class CE
    return F.cross_entropy(logits, target, ignore_index=-1)

# ------ train entry
def run(cfg, cases_sel=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tcfg = cfg["train"]
    H, W = tcfg["target_size"]
    use_maskcrop   = bool(tcfg.get("use_maskcrop", True))
    use_binary     = bool(tcfg.get("use_binary_masks", False))
    use_phase_head = bool(tcfg.get("use_phase_head", True))
    phase_wt       = float(tcfg.get("phase_loss_weight", 0.3))
    phases_canon   = [p.lower() for p in tcfg.get("phases", ["dye_injection","flap_initiation","peeling","completion"])]

    # ---------- build case roots ----------
    case_roots = []
    for c in cfg["cases"]:
        if cases_sel and (c["case_id"] not in cases_sel):
            continue
        case_roots.append(os.path.join(cfg["work_root"], cfg["run_id"], c["case_id"]))

    # ---------- datasets / loaders ----------
    aug = LightAugmentor(
        target_size=(H,W),
        rotate_deg=float(tcfg.get("max_rotate_deg", 8)),
        scale_range=tuple(tcfg.get("scale_range", [0.97,1.03])),
        translate_frac=float(tcfg.get("translate_frac", 0.02)),
        jitter=bool(tcfg.get("do_color_jitter", True)),
        hflip_prob=float(tcfg.get("hflip_prob", 0.0))
    )

    aug_cfg = tcfg.get("augment", {})
    augmentor = LightAugmentor(
        target_size=tuple(tcfg.get("target_size", [512, 512])),  # used only if your augmentor needs it
        rotate_deg=float(aug_cfg.get("rotate_deg", 8)),
        scale_range=tuple(aug_cfg.get("scale_range", [0.97, 1.03])),
        translate_frac=float(aug_cfg.get("translate_frac", 0.02)),
        hflip_prob=float(aug_cfg.get("hflip_prob", 0.0)),
        jitter=True if aug_cfg.get("jitter", None) is not None else False,
        # jitter_vals=tuple(aug_cfg.get("jitter", [0.10, 0.10, 0.10, 0.05]))  # (b,c,s,h)
    )

    cfg_train = cfg["train"]
    cases_train = cfg["splits"]["train"]
    cases_val = cfg["splits"].get("val", [])
    train_ds = SegPairDataset(
        cases=cases_train,
        cfg_train=cfg_train,
        work_root=cfg["work_root"],
        run_id=cfg["run_id"],
        transform=augmentor          # ← AUGMENT HERE (train only)
    )
    # You likely have splits; if so, filter by split lists here.
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]),
                              shuffle=True, num_workers=int(tcfg["num_workers"]),
                              pin_memory=True, drop_last=True)

    # ---------- model(s) ----------
    # Adjust num_classes as per your masks; here read from mask max or set via config
    num_classes = int(tcfg.get("num_seg_classes", 2))
    seg_model = UNet(in_channels=3, num_classes=num_classes).to(device)

    phase_head = TinyPhaseHead(num_phases=len(phases_canon)).to(device) if use_phase_head else None

    # ---------- optim ----------
    params = list(seg_model.parameters()) + (list(phase_head.parameters()) if phase_head else [])
    opt = torch.optim.Adam(params, lr=float(tcfg["lr"]))

    # ---------- training loop ----------
    epochs = int(tcfg["epochs"])
    save_dir = tcfg["save_dir"].format(**cfg)
    exp_dir = os.path.join(save_dir, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(exp_dir, "ckpts"), exist_ok=True)

    with open(os.path.join(exp_dir, "config_snapshot.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    best_dice = 0.0
    for ep in range(1, epochs+1):
        seg_model.train()
        if phase_head: phase_head.train()

        running = {"seg":0.0, "phase":0.0, "dice":0.0, "n":0}
        for batch in train_loader:
            img = torch.from_numpy(batch["image"]).to(device)          # (B,3,H,W)
            msk = torch.from_numpy(batch["mask"]).to(device)           # (B,H,W)
            pid = torch.tensor(batch["phase_id"]).to(device)           # (B,)

            opt.zero_grad()
            seg_logits = seg_model(img)                                # (B,C,H,W)
            seg_ce = F.cross_entropy(seg_logits, msk, ignore_index=-1)
            seg_dc = dice_loss(seg_logits, msk)
            seg_loss = 0.5*seg_ce + 0.5*seg_dc

            total = seg_loss
            phase_loss_val = torch.tensor(0.0, device=device)

            if phase_head:
                # use only samples with valid phase_id
                mask_valid = (pid >= 0)
                if mask_valid.any():
                    phase_logits = phase_head(img[mask_valid])
                    phase_tgt = pid[mask_valid].long()
                    phase_loss_val = F.cross_entropy(phase_logits, phase_tgt)
                    total = total + phase_wt * phase_loss_val

            total.backward()
            opt.step()

            with torch.no_grad():
                probs = torch.softmax(seg_logits, dim=1)
                pred = probs.argmax(1)
                inter = ((pred == msk) & (msk != -1)).sum().item()  # rough proxy, not Dice
                # track dice properly:
                d = 1.0 - dice_loss(seg_logits, msk).item()

            running["seg"]   += seg_loss.item()
            running["phase"] += float(phase_loss_val.item()) if phase_head else 0.0
            running["dice"]  += d
            running["n"]     += 1

        # epoch summary
        n = max(running["n"], 1)
        print(f"[ep {ep:03d}] seg={running['seg']/n:.4f} "
              f"+ λ*phase={phase_wt*(running['phase']/n):.4f} "
              f"→ dice≈{running['dice']/n:.4f}")

        # save checkpoints
        torch.save(seg_model.state_dict(), os.path.join(exp_dir, "ckpts", f"epoch_{ep:04d}.pt"))
        if running["dice"]/n > best_dice:
            best_dice = running["dice"]/n
            torch.save(seg_model.state_dict(), os.path.join(exp_dir, "ckpts", "best.pt"))
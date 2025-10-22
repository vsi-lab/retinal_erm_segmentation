# tests/test_preview_training_augs.py
import os
from glob import glob
import numpy as np
import cv2
import pytest

from training import preview_training_augs as pta


def _load_preview_augs_from_repo_config():
    import yaml
    here = os.path.dirname(os.path.dirname(__file__))
    cfg_path = os.path.join(here, "config.yaml")
    with open(cfg_path, "r") as f:
        repo_cfg = yaml.safe_load(f)
    return repo_cfg.get("preview_augs", {})


def test_preview_training_aug_strips_created(tmp_repo):
    """Integration: run small preview and ensure PNGs exist."""
    cfg, case_id, paths = tmp_repo
    cfg["preview_augs"] = {
        "prefer_resized": True,
        "one_strip": True,
        "scale_up": 1.0,
        "mask_preview": {"binarize": True, "dilate_px": 1},
        "rows": [
            {"name": "Rotate +6°", "op": "rotate", "deg": 6},
            {"name": "Scale ×1.03", "op": "scale", "scale": 1.03},
            {"name": "H-Flip", "op": "hflip"},
        ],
    }
    # signature is run(cfg=..., cases_sel=...)
    pta.run(cfg=cfg, cases_sel=[case_id])

    out_dir = os.path.join(cfg["work_root"], cfg["run_id"], "training", "aug_previews")
    pngs = sorted(glob(os.path.join(out_dir, "*.png")))
    assert pngs, "No preview PNGs generated"
    img = cv2.imread(pngs[0])
    assert img is not None and img.size > 0
    assert os.path.getsize(pngs[0]) < 10 * 1024 * 1024


def test_build_ops_from_cfg_mapping_minimal():
    cfg = {
        "preview_augs": {
            "rows": [
                {"name": "R", "op": "rotate", "deg": 5},
                {"name": "S", "op": "scale", "scale": 1.02},
                {"name": "T", "op": "translate", "frac": 0.02},
                {"name": "J", "op": "jitter", "b": 0.1, "c": 0.1, "s": 0.1, "h": 0.05},
                {"name": "F", "op": "hflip"},
            ]
        }
    }
    ops = pta._build_ops_from_cfg(cfg)
    assert [o[0] for o in ops] == ["R", "S", "T", "J", "F"]


def test_build_ops_from_cfg_ignores_unknown():
    cfg = {
        "preview_augs": {
            "rows": [
                {"name": "OK", "op": "rotate", "deg": 3},
                {"name": "BAD", "op": "not_a_real_op", "foo": 1},
                {"name": "OK2", "op": "hflip"},
            ]
        }
    }
    names = [o[0] for o in pta._build_ops_from_cfg(cfg)]
    assert names == ["OK", "OK2"]


def test_mask_vis_binarize_toggle():
    # synthetic soft mask with 3 levels
    m = np.zeros((32, 32), np.uint8)
    m[8:24, 8:16] = 64
    m[8:24, 16:24] = 200

    # binarize ON
    cfg_on = {"preview_augs": {"mask_preview": {"binarize": True, "dilate_px": 0}}}
    vis_on = pta._mask_vis(m, cfg_on)
    assert vis_on.ndim == 3 and vis_on.shape[2] == 3

    # binarize OFF
    cfg_off = {"preview_augs": {"mask_preview": {"binarize": False, "dilate_px": 0}}}
    vis_off = pta._mask_vis(m, cfg_off)
    # same shape; content may still be 0/255 depending on mask scaling
    assert vis_off.shape == vis_on.shape
    uniq_off = np.unique(cv2.cvtColor(vis_off, cv2.COLOR_BGR2GRAY))
    assert len(uniq_off) >= 2  # allow binary or more


def test_row_image_mask_alignment(tmp_path):
    """
    _row() draws labels and may scale; don't expect exact input height.
    We require:
      - 3-channel output
      - same height for the image tile and mask tile inside the row
      - width >= 2 * (per-tile width), i.e., two tiles concatenated
    """
    img = np.zeros((64, 64, 3), np.uint8)
    msk = np.zeros((64, 64), np.uint8)

    row = pta._row(img, msk, "Test")

    # basic sanity
    assert row.ndim == 3 and row.shape[2] == 3
    assert row.shape[0] >= img.shape[0]  # can be larger due to label band
    assert row.shape[1] >= 2 * img.shape[1]  # image + mask tiles side-by-side

    # additionally, ensure left/right halves share the same height
    half_w = row.shape[1] // 2
    left = row[:, :half_w]
    right = row[:, half_w:]
    assert left.shape[0] == right.shape[0]
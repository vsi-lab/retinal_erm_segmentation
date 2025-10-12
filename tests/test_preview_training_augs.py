# tests/test_preview_training_augs.py
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

# Import the module-under-test
import training.preview_training_augs as pta


def _load_preview_augs_from_repo_config() -> dict:
    """
    Load preview_augs defaults from the project's config.yaml so tests
    stay aligned with real settings.
    """
    cfg_path = Path("config.yaml")
    if not cfg_path.exists():
        # Fallback for CI: allow running from repo root or tests/
        cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    with cfg_path.open("r") as f:
        full = yaml.safe_load(f)
    return full.get("preview_augs", {}) or {}


def test_preview_training_aug_strips_created(tmp_repo):
    """
    Integration-style test:
    - Use the tmp_repo fixture’s tiny synthetic case.
    - Merge preview_augs from repo config.yaml into the cfg produced by the fixture.
    - Run the preview pipeline and assert that PNG strips are written.
    """
    cfg, case_id, paths = tmp_repo

    # Merge in preview_augs from the repo config
    cfg["preview_augs"] = _load_preview_augs_from_repo_config()

    # Keep it small & fast
    pta.run(cfg=cfg, cases_sel=[case_id], max_images_per_case=2)

    out_dir = Path(cfg["work_root"]) / cfg["run_id"] / "training" / "aug_previews"
    assert out_dir.exists(), "Expected aug_previews output directory to be created"

    outs = sorted([p for p in out_dir.glob("*.png")])
    assert len(outs) >= 1, "Expected at least one augmentation preview strip to be produced"

    # Basic sanity on image readability
    img = cv2.imread(str(outs[0]))
    assert img is not None and img.size > 0, "Saved strip must be a readable image"


def test_build_ops_matches_config_rows(tmp_repo):
    """
    Unit-level test:
    - Ensure _build_ops_from_cfg produces one op per row specified in preview_augs.rows.
    - Also verify that panel creation yields 1 + len(ops) rows (Original + aug rows).
    """
    cfg, _, _ = tmp_repo
    cfg["preview_augs"] = _load_preview_augs_from_repo_config()

    ops = pta._build_ops_from_cfg(cfg)
    rows_cfg = cfg.get("preview_augs", {}).get("rows", []) or []
    assert len(ops) == len(rows_cfg), "Mismatch between config rows and built ops"

    # Make a tiny synthetic image & mask and ask for a panel
    img = np.zeros((64, 64, 3), np.uint8)
    cv2.circle(img, (32, 32), 18, (0, 128, 255), -1)
    mask = np.zeros((64, 64), np.uint8)
    cv2.ellipse(mask, (32, 32), (16, 12), 0, 0, 360, 1, -1)

    panel, row_imgs = pta._panel_for(cfg, img, mask)
    assert isinstance(panel, np.ndarray) and panel.size > 0
    assert len(row_imgs) == 1 + len(ops), "Panel should contain Original + one row per aug op"


def test_mask_guessing_from_roots(tmp_repo):
    """
    Unit-level test for mask-path inference:
    - Ensure mask lookup finds the corresponding PNG for a given frame name.
    """
    _, _, paths = tmp_repo
    frames_root = paths["frames_dedup"]
    masks_root = paths["masks_multiclass"]

    # Pick one seeded frame (conftest seeds frame_000001.jpg etc.)
    frame_path = next(Path(frames_root).glob("frame_*.jpg"))
    guessed = pta._guess_mask_path_from_roots(str(frame_path), frames_root, masks_root)

    assert guessed is not None, "Expected a matching mask for the synthetic frame"
    assert Path(guessed).exists(), "Guessed mask path must exist on disk"
    assert Path(guessed).suffix.lower() in {".png", ".jpg", ".jpeg"}
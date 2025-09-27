# Retinal Segmentation (Data ➜ Training ➜ Evaluation)

End-to-end pipeline for **retinal surgery image segmentation** (e.g., ERM + instruments) using **Supervisely** annotations.  
The repo provides:

- **Data prep**: frame extraction (FFmpeg), de-dup (SSIM), blur filter,  Supervisely integration, black-border crop, multi-class → binary masks, case-based splits.
- **Training (to be extended)**: datasets, baseline models (U-Net/MedSam/TransUNet later), on-the-fly resize/augment.
- **Evaluation (to be extended)**: Dice/IoU, boundary F1, qualitative overlays.
- **Reproducibility** via `config.yaml`, idempotent steps, and per-step metadata.

---

## Repository layout

```
code/
├─ pipeline.py                     # Orchestrates data-prep steps
├─ config.yaml                     # Configurations: Paths, cases, thresholds, splits
├─ data_utils/
│  ├─ extract_frames.py            # ffmpeg wrapper (+ metadata)
│  ├─ deduplicate_frames.py        # deduplicate and blur filtering
│  ├─ crop_black_borders.py        # Crop the black borders in color images : fixed-ROI 
│  ├─ generate_binary_masks.py     # collapse multiclass → binary
│  └─ split_train_val_test.py      # case-based split lists
├─ models/                         # model architectures (expand here later)
│  ├─ unet.py
│  ├─ transunet.py                 # 
│  └─ medsam.py                    # 
├─ training/                       # training & evaluation scripts
│  ├─ train.py                     # (placeholder)
│  ├─ evaluate.py                  # 
│  ├─ dataset_resize.py            # helpers (optional)
│  └─ dataset_augment.py           # helpers (optional)
├─ docs/
│  └─ Project_Notes.docs           # Running Project documentation
├─ requirements.txt
└─ README.md
```

### Data layout (per **run** ➜ per **case**)

```
{work_root}/{run_id}/
  case1/
    frames_raw/                    # Raw color Images captued from video using ffmpeg
    frames_dedup/                  # Deuplicated and de-blurred images
    frames_cropped/                # Cropped color images (if done prior to annotations)
    frames_maskcrop/               # Cropped color images if cropping done using masks
    supervisely_export/            # raw Supervisely export (provenance)
      meta.json
      obj_class_to_machine_color.json
      ann/                         # JSON per frame (optional use)
      masks_machine/               # multi-class PNG masks from Supervisely
    masks_multiclass/              # copy of masks_machine/* for training
    masks_multiclass_crop/         # Cropped masks here (if cropping done  after annotations
    masks_binary/                  # derived by script (nonzero→255)
    metadata/                      # per-step JSON logs
      tags_all_cases.csv           # CSV file with per image Tags, other metadata columns used during training.
  case2/
    ...
  splits/
    train.txt
    val.txt
    test.txt
```

Why this structure?
- Per-case folders keep artifacts together and reproducible.
- Raw Supervisely export is preserved; **training masks live in `masks_multiclass/ or masks_multiclass_crop\`**.
- `masks_binary/` is derived and can be regenerated.

---

## Quickstart

### 0) Install
```bash
python -m venv vret
source vret/bin/activate        # Windows: vret\Scripts\activate
pip install -r requirements.txt
# Also install ffmpeg:
#   macOS: brew install ffmpeg
#   Windows: choco install ffmpeg
```

### 1) Configure paths – `config.yaml`
- `data_root`  → shared data (e.g., Google Drive mount Or local copy)
- `work_root`  → your local scratch area (safe for writes)
- `run_id`     → version tag (e.g., `run1_YYYY-MM-DD`)
- `cases[]`    → case IDs, `video_path`, `fps`
- thresholds in `dedup`, `crop`; split membership in `splits`

> CLI overrides: `--data_root`, `--work_root`, `--run_id`, `--case`, `--force`, `--dry_run`

### 2) Data-prep (per case)
```bash
cd code

# Extract → Dedup 
python pipeline.py --config config.yaml --cmd extract --case case1
python pipeline.py --config config.yaml --cmd dedup   --case case1

# If prefer to crop color images prior to annotations. This may not produce best results.
[//]: # (python pipeline.py --config config.yaml --cmd crop    --case case1)
```

### 3) Supervisely annotate
Export into:
```
{work_root}/{run_id}/case1/supervisely_export/
  meta.json
  obj_class_to_machine_color.json
  ann/*
  masks_machine/*
```
Then:
```bash
# Prepare training masks
# (copy/symlink masks_machine/* → masks_multiclass/)
cp -a {work_root}/{run_id}/case1/supervisely_export/masks_machine/*       {work_root}/{run_id}/case1/masks_multiclass/

# Crop using masks (if not done earlier). 
# This crops color images into frames_maskcrop/ and masks into masks_multiclass_crop/
python pipeline.py --config config.yaml --cmd maskcrop --case case1

# Create binary masks (foreground vs background)
python pipeline.py --config ../config.yaml --cmd binmask --case case1

# Generate single metadata file.
python pipeline.py --config config.yaml --cmd tags --case case1
 it would write {work_root}/{run_id}/{case_id}/metadata/tags.csv
```

### 4) Splits
```bash
python pipeline.py --config ../config.yaml --cmd split
```

> Final dataset = `frames_cropped/`, `masks_multiclass/` (and/or `masks_binary/`), plus `splits/*.txt`.

---

## Training (baseline – to be expanded)

**Datasets:**  
- Read `splits/train.txt`, `val.txt`, `test.txt` (paths to `frames_cropped/*`).  
- For each image path, replace `/frames_cropped/` with `/masks_multiclass/` (or `/masks_binary/`) to locate the mask.

**Datasets: Metadata**  
- Read the metadata.csv file to be input to model + image + mask during training/inference
- This metadata.csv file would have columns like 
  `image_name,phase,<other_tag_columns...>,membrane_present,forceps_present,light_tool_present,object_count`

** Preprocessing (loader):**
- Resize **on the fly** to `train_prep.target_size` from `config.yaml`.
- Augment **train only**: flip, rotate ±15°, small scale/shift; photometric on image only.
- Interpolation: **bilinear** for images, **nearest** for masks.

**Baselines to add in `training/`:**
- `train.py` with U-Net/DeepLabv3+ (PyTorch).
- Loss: Dice + BCE (or Dice + Focal).
- Metrics: per-class Dice, mIoU; boundary F1 for thin structures.
- Logging: TensorBoard or W&B.

---

## Evaluation & Inference (to be added)
- `evaluate.py`: compute metrics on `val`/`test`.
- Visual overlays: colorize mask, blend with image, grid of failure cases.
- Simple `inference.py` for individual images or folders.

---

## Google Drive (shared data)

### Desktop app (recommended)
1. In Drive web UI, open professor’s shared folder → **Add shortcut to Drive** (My Drive).
2. In Google Drive for Desktop → **Preferences** → enable sync for that shortcut.  
3. Set `data_root` (or `final_sync_root`) to that local path, e.g.:
   ```
   /Users/<you>/Google Drive/retinal_segmentation_data
   ```

### Colab
```python
from google.colab import drive
drive.mount('/content/drive')
DATA_ROOT = '/content/drive/MyDrive/retinal_segmentation_data'
```

**Best practice:** use local `work_root` while iterating; copy a finished `run_id` to Drive to share.

---

## Supervisely notes

- Annotate **membrane + instruments as masks** (bitmap).  
- Export masks via Supervisely; keep `meta.json` and `obj_class_to_machine_color.json` for provenance.  
- We train with the exported mask PNGs in `masks_multiclass/`.  
- Generate binary masks with `pipeline.py --cmd binmask` (nonzero → 255).

---

## Algorithms & references

- **FFmpeg fps sampling** – ffmpeg docs  
- **Blur filter** – variance of Laplacian (Pech-Pacheco et al., ICPR 2000)  
- **Dedup** – SSIM (Wang et al., TIP 2004; `skimage.metrics.structural_similarity`)  
- **Black-border crop** – HSV threshold + connected components (OpenCV)  
- **Binary masks** – class collapse (standard in semantic segmentation)

---

## Development tips

- Use `--dry_run` to preview actions; `--force` to allow overwriting.
- Every step writes a `metadata/*.json` for traceability.
- Keep `masks_multiclass/` and `masks_binary/` **separate**.

---

## Contributing

- PRs should touch code + README + `config.yaml` defaults if behavior changes.  
- Keep steps **idempotent**, inputs/outputs explicit, and add a brief docstring to new modules.

---

## License & Acknowledgements

This code is for academic research and use by VSI Labs, University Of Arizona.  
We credit Supervisely for annotation tooling and ffmpeg for frame extraction.

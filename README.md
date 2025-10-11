# Retinal Segmentation (Data ➜ Training ➜ Evaluation)

End-to-end pipeline for **retinal surgery image segmentation** (e.g., ERM + instruments) using **Supervisely** annotations.  
The repo provides:

- **Data prep**: frame extraction (FFmpeg), de-dup (SSIM), blur filter,  Supervisely integration, black-border crop, multi-class → binary masks, case-based splits.
- **Training (to be extended)**: datasets, baseline models (U-Net/MedSam/TransUNet later), on-the-fly resize/augment.
- **Evaluation (to be extended)**: Dice/IoU, boundary F1, qualitative overlays.
- **Reproducibility** via `config.yaml`, idempotent steps, and per-step metadata.



## Literature Context & Novelty

## Background
Surgical video segmentation is an active research field, especially in **laparoscopic and robotic surgery** for tasks such as instrument tracking, tissue segmentation, and workflow recognition.  

**Challenges:**
- Dynamic lighting, reflections, and motion artifacts  
- Occlusions by surgical instruments  
- Subtle texture and contrast differences  
- Limited availability of annotated datasets  

Most established benchmarks focus on **laparoscopic abdominal surgery**, not on **retinal microsurgery**.

---

### Gaps in Current Research
- **Pixel-level segmentation of subtle, transparent epiretinal membranes (ERM)** is **rarely addressed**.  
- Ophthalmology datasets mainly focus on **fundus or OCT imaging**, not **surgical microscope videos**.  
- Public surgical datasets (Cholec80, EndoVis challenges, CholecTrack20) do **not cover ERM/ILM peeling**.  

---

### What This Project Adds
- First attempt (to our knowledge) at **ERM membrane segmentation in surgical videos**.  
- Dataset structure includes:  
  - **ERM/ILM masks**  
  - **Peeled vs. unpeeled retinal zones**  
  - **Surgical instruments**  
  - **Phase-level tags** (injection, flap initiation, peeling, completion)  
- Incorporates **image enhancement and channel-separation techniques** (CLAHE, unsharp masking, gamma correction, color-channel ratios) to improve membrane visibility.  
- Provides an **end-to-end pipeline**: frame extraction → deduplication → preprocessing → annotation support → mask generation → training-ready datasets.  

---

### Novelty
- Most surgical video segmentation research emphasizes abdominal/robotic surgeries; **ERM segmentation from retinal surgery video is largely unexplored**.  
- Our pipeline establishes a **benchmark-style framework** for this underrepresented domain.  

**Potential Impact:**
- Quantitative evaluation of retinal surgery outcomes  
- Workflow and phase recognition in ophthalmic surgery  
- Clinical decision support and training for retinal surgeons  

---

### References

#### References (Surgical Video Segmentation)
1. Twinanda, A. P. et al. (2016). *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*. IEEE TPAMI. [arXiv link](https://arxiv.org/abs/1602.03012)  
2. Allan, M. et al. (2019). *2017 Robotic Instrument Segmentation Challenge*. [arXiv link](https://arxiv.org/abs/1902.06426)  
3. Bodenstedt, S. et al. (2018). *Comparative evaluation of instrument segmentation methods in minimally invasive surgery*. IEEE TMI. [arXiv link](https://arxiv.org/abs/1805.02475)  
4. Ayhan, M. et al. (2024). *Interpretable detection of epiretinal membrane from optical coherence tomography with deep neural networks*. [DOI link](https://doi.org/10.1038/s41598-024-57798-1)  
5. Rogeria. et al. (2022). *Feature Tracking and Segmentation in Real Time via Deep Learning in Vitreoretinal Surgery: A Platform for Artificial Intelligence-Mediated Surgical Guidance*. [Pubmed Link](https://pubmed.ncbi.nlm.nih.gov/36241132/)  
6. David. et al. (2025). *The Role of Artificial Intelligence in Epiretinal Membrane Care: A Scoping Review*. [Opthalmology Science Link](https://www.ophthalmologyscience.org/article/S2666-9145%2824%2900225-2/fulltext)  

7. Carlà. et al. (2025). *Smartphone Augmented En-Face Guided Epiretinal Membrane Peeling: A 3D Ngenuity Tool For Customized Treatment*. Retina 45(6):p 1225-1229, June 2025. [Retina Journal Link] (https://journals.lww.com/retinajournal/fulltext/2025/06000/smartphone_augmented_en_face_guided_epiretinal.26.aspx)
8. Run Zhou. et. al. (2025). *Intraoperative Augmented Reality for Vitreoretinal Surgery Using Edge Computing.* [MDPI Link] (https://www.mdpi.com/2075-4426/15/1/20)
---

#### References (Ophthalmology & Retinal Imaging)
1. Chinedu. et al. (2023). *CholecTrack20: A Dataset for Multi-Class Multiple Tool Tracking in Laparoscopic Surgery*. [Arxiv Link](https://arxiv.org/html/2312.07352v1)  
2. Charumathi. et al. (2020). *A deep learning algorithm to detect chronic kidney disease from retinal photographs in community-based populations*. [PubMed Link ](https://pubmed.ncbi.nlm.nih.gov/33328123/)
3. Guanrong. et al. (2024). *Association of retinal age gap with chronic kidney disease and subsequent cardiovascular disease sequelae: a cross-sectional and longitudinal study from the UK Biobank*. [PubMed Link ](https://pubmed.ncbi.nlm.nih.gov/38989278/)
4. Bjorn. et al. (2023). *Deep learning algorithms to detect diabetic kidney disease from retinal photographs in multiethnic populations with diabetes*. [PubMed Link ](https://pubmed.ncbi.nlm.nih.gov/37659103/)
5. Youngmin. et al. (2025). *Diagnosis of Chronic Kidney Disease Using Retinal Imaging and Urine Dipstick Data: Multimodal Deep Learning Approach*. [PubMed Link ](https://pubmed.ncbi.nlm.nih.gov/39924305/)
6. Yuhe. et al. (2024). *Performance of deep learning for detection of chronic kidney disease from retinal fundus photographs: A systematic review and meta-analysis*. [PubMed Link ](https://pubmed.ncbi.nlm.nih.gov/37671422/)
7. Onur. et al. (2025). *Automated Detection of Retinal Detachment Using Deep Learning-Based Segmentation on Ocular Ultrasonography Images*. [PubMed Link ](https://pubmed.ncbi.nlm.nih.gov/40014336/)
8. Murat. et al. (2024). *Interpretable detection of epiretinal membrane from optical coherence tomography with deep neural networks*. [Scientif Reports](https://www.nature.com/articles/s41598-024-57798-1)
9. Ming. et al. (2024). *OphNet: A Large-Scale Video Benchmark for Ophthalmic Surgical Workflow Understanding*. [Arxiv Link ](https://arxiv.org/html/2406.07471v2)

---


## Repository layout

```
code/
├─ pipeline.py                     # Orchestrates data-prep steps
├─ config.yaml                     # Configurations: Paths, cases, thresholds, splits
├─ data_utils/
│  ├─ extract_frames.py            # ffmpeg wrapper (+ metadata)
│  ├─ deduplicate_frames.py        # deduplicate and blur filtering
│  ├─ crop_using_masks.py          # Crop the black borders in color images & masks 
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
├─ tests/
│  ├── conftest.py
│  └── test_config_and_cli.py
│── .github/
    └── workflows/
        └── ci.yml
├─ requirements.txt
└─ README.md

```

### Data layout (per **run** ➜ per **case**)

```
{work_root}/{run_id}/
  case1/
    frames_raw/                    # Raw color Images captued from video using ffmpeg
    frames_dedup/                  # Deuplicated and de-blurred images
    frames_maskcrop/               # Cropped color images if cropping done using masks
    supervisely_export/            # raw Supervisely export (provenance)
      meta.json
      obj_class_to_machine_color.json
      ann/                         # JSON per frame (optional use)
      masks_machine/               # multi-class PNG masks from Supervisely
    masks_multiclass/              # copy of masks_machine/* for training
    masks_multiclass_crop/         # Cropped masks here (if cropping done  after annotations
    masks_binary/                  # derived by script (nonzero→255)
    annotator_previews/            # Color mask image enhancement to aid annotators.
    frames_resized                 # Resized color frames for training
    masks_resized                  # Resized masks for training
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

## Tests
See [tests/README_tests.md](tests/README_tests.md) for detailed testing documentation.


## Quickstart

### 0) Install


#### 1. Apps Install
```bash
python -m venv vret
source vret/bin/activate        # Windows: vret\Scripts\activate
pip install -r requirements.txt
# Also install ffmpeg:
#   macOS: brew install ffmpeg
#   Windows: choco install ffmpeg
```

#### 2. Supervisely Setup
[Supervisely](https://supervise.ly/) is a cloud platform that stores projects, templates, and datasets for collaborative work.  
```
Options:  
- Use **Webcatalog app** to install Supervisely locally  
- Or work directly on the **Supervisely web interface**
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


# Generate annotator previews for case1
python pipeline.py --config config.yaml --cmd previews --case case1


# If prefer to crop color images prior to annotations. This may not produce best results.
[//]: # (python pipeline.py --config config.yaml --cmd crop    --case case1)
```

### 3) Supervisely annotate

#### Annotation Workflow
1. Create a **new Supervisely project**  
2. Define **label schema** under *Definitions* tab:
   - **Classes**: Forceps, Light tool, Membrane  
   - **Tags**: Surgery phase (initially only one; later extended to *dye injection, flap initiation, peeling, completion*)  
3. Import dataset under *Data* tab  
4. Start annotating using **polygons/masks**  

---

#### Annotation Guidelines

- **Annotations intended**:  
  - Instruments (two forceps/tools)  
  - Epiretinal Membrane (ERM flap)  
  - Surgical phase tags  

- **Frame selection**: Only frames covering clinically relevant stages should be annotated:  
  - Blue dye injection  
  - Flap initiation  
  - Peeling progress  
  - Completion (clean macula)  

```
Export into:
{work_root}/{run_id}/case1/supervisely_export/
  meta.json
  obj_class_to_machine_color.json
  ann/*
  masks_machine/*
```

### 4) Preprocessing : 
#### 4a) Marks cropping, binary masks, metadata file.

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

#### 4b) Image enhancement for annotators

To aid annotators (not as direct model preprocessing), several image transformations are explored:  

- **Contrast / Color Enhancements**: CLAHE, Gamma correction, Retinex  
- **Edge / Texture Enhancements**: Unsharp masking, Gabor filters  
- **Channel Separation**: R/B ratios, G/R ratios, PCA channel projections  
- **Composite Views**: 2-channel (R+G, R+B) and pseudo-color composites  

These are integrated in the pipeline’s `annotator_previews` step, allowing annotators to preview multiple transformations of each frame.
```
# Run below.
python pipeline.py --config config.yaml --cmd previews --case case1
    it would write {work_root}/{run_id}/{case_id}/annotator_previews/
```


### 5) Splits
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

**Preprocessing (loader):**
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
- **Black-border crop** – Use of binary masks to determine regions of interest and compute bounding rectangles (OpenCV)  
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

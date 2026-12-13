# Epiretinal Membrane Segmentation in Retinal Surgery Video

[![ci](https://github.com/vsi-lab/retinal_erm_segmentation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vsi-lab/retinal_erm_segmentation/actions/workflows/ci.yml)

Pixel-level segmentation of the epiretinal membrane (ERM) and of the surgical
instruments (forceps and light tool) in surgical-microscope video of membrane
peeling, with optional surgical-phase classification. The repository covers the
path from raw video to a case-split, training-ready dataset annotated in
[Supervisely](https://supervisely.com/), and the training and evaluation of
segmentation baselines.

<table>
<tr>
  <th>Frame</th>
  <th>Supervisely annotation</th>
  <th>Single-channel mask</th>
</tr>
<tr>
  <td><img src="docs/images/frame_000024.jpg" height="150" width="250" alt="Surgical microscope frame"></td>
  <td><img src="docs/images/ann_000024.png" height="170" width="250" alt="Annotated frame"></td>
  <td><img src="docs/images/mask_000024.png" height="160" width="250" alt="Class-ID mask"></td>
</tr>
</table>

---

## Data

Surgical videos and annotations are not distributed with this repository. Put source
videos under `data/raw_videos/` (`data_root`); every step writes under `work_dir/`
(`work_root`). Both folders are git-ignored; do not commit frames, masks, or videos.

The current dataset has seven cases (one pilot video and six short clips), sampled at
1 fps after de-duplication and phase filtering:

<img src="docs/images/frame_inventory.png" width="100%" alt="Frame inventory: case, duration, frames, annotations, and phase boundaries per video">

Splits are by case, so all frames of one surgery fall in a single split
(`splits` in `config.yaml`); this prevents leakage between neighboring frames.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# ffmpeg is required for frame extraction (macOS: brew install ffmpeg)
```

`config.yaml` holds every setting: `data_root`, `work_root`, `run_id`, the list of
`cases` (video path and fps), the de-duplication and crop thresholds, the splits, and
the training options. Command-line overrides: `--data_root`, `--work_root`, `--run_id`,
`--case`, `--force`, `--dry_run`.

---

## Data preparation

Each step is idempotent and writes a JSON record under `metadata/`.

```bash
# 1. Frames: extract with ffmpeg, then drop near-duplicates (SSIM) and blurred frames
python pipeline.py --config config.yaml --cmd extract --case case1
python pipeline.py --config config.yaml --cmd dedup   --case case1

# 2. Enhanced views to help annotators see the membrane
python pipeline.py --config config.yaml --cmd previews --case case1
```

**Annotation (Supervisely).** Classes: *Membrane*, *Forceps*, *Light tool*, drawn as
masks. Tag: surgical phase (*dye injection*, *flap initiation*, *peeling progression*,
*completion*). Only frames from these phases are annotated. Export to
`{work_root}/{run_id}/<case>/supervisely_export/` and copy `masks_machine/*` to
`masks_multiclass/`.

```bash
# 3. Crop black borders using the masks, then resize image and mask pairs
python pipeline.py --config config.yaml --cmd maskcrop
python pipeline.py --config config.yaml --cmd resize

# 4. Per-frame tags, case-level splits, and dataset statistics
python pipeline.py --config config.yaml --cmd tags
python pipeline.py --config config.yaml --cmd split
python pipeline.py --config config.yaml --cmd stats
```

**Annotator previews.** Contrast and color enhancements (CLAHE, gamma, unsharp
masking), edge maps, and channel composites, to make the thin, semi-transparent
membrane easier to trace. They are aids for annotators, not model preprocessing.

<img src="docs/images/annotator_preview.jpg" width="100%" alt="Annotator previews: original, CLAHE, unsharp, gamma, two-channel composite, Scharr and Kirsch edge maps">

### Layout of one run

```
{work_root}/{run_id}/
  case1/
    frames_raw/              frames extracted by ffmpeg
    frames_dedup/            after de-duplication and blur filtering
    supervisely_export/      raw export, kept for provenance (meta.json, ann/, masks_machine/)
    masks_multiclass/        class-ID masks used for training
    frames_maskcrop/         frames cropped to the retina
    masks_multiclass_crop/   masks cropped the same way
    frames_resized/          training images (cropped and resized)
    masks_resized/           training masks
    annotator_previews/
    train_aug_samples/
    metadata/                per-step JSON logs and tags.csv
  case2/ ...
  splits/                    train.txt, val.txt, test.txt
  metadata/                  all_tags.csv, case_stats.csv, split_stats.csv
```

---

## Training

```bash
python pipeline.py --config config.yaml --cmd train
```

- **Models** (`train.model`): DeepLabV3+ or UNet++ with a ResNet encoder from
  [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch);
  SegFormer is wired in but experimental. An optional phase head adds surgical-phase
  classification to the segmentation loss (`train.phase_head`).
- **Loss.** Per-class weighted binary cross-entropy plus Dice over the three classes
  (ERM, forceps, light tool); ERM is weighted 3× by default, and frames containing
  membrane are oversampled.
- **Augmentation**, on the fly and training only, after an aspect-preserving resize to
  `resize.target_size`: rotation up to ±8°, scale 0.97–1.03, translation up to 2%, and
  color jitter. Flips and large rotations are off: following our clinical
  collaborators, augmentations must keep the surgical field in a realistic orientation.

```bash
python pipeline.py --config config.yaml --cmd preview_augs --case case1
```

writes panels of original and augmented image and mask pairs:

<img src="docs/images/Augment_2.png" width="100%" alt="Augmentation preview: original and augmented frame and mask">

Each run writes `config_snapshot.yaml`, CSV logs, checkpoints (`ckpts/best.pt`), and
`metrics.json` under `{work_root}/{run_id}/training/<experiment>_<timestamp>/`.

---

## Evaluation

```bash
python pipeline.py --config config.yaml --cmd eval --ckpt <path/to/best.pt>
```

| Metric | Meaning |
|---|---|
| Dice (all frames) | Soft Dice per class over every test frame, including frames without that class |
| Dice (present-only) | Soft Dice per class over frames where the class appears in the ground truth; the main number for ERM |
| Boundary F1 @ k px | F1 of mask boundaries within a tolerance of k pixels (`metrics.boundary_tol_px`) |
| False-positive rate | On frames without a class, the fraction where the prediction has at least N pixels of it (`metrics.fp_min_pixels`) |
| Dataset-level Dice / IoU | From hard masks with TP, FP, and FN summed over the whole split (mmseg style) |

Per-class thresholds (`metrics.thresholds`) and the boundary tolerance are reported with
the results. `tools/pick_challenging_frames.py` exports the hardest ERM frames of a split
(faint edges, overlap with instruments, blue dye, very small membranes) with prediction
overlays for review.

---

## Repository structure

```
pipeline.py                   entry point for every step (--cmd)
config.yaml                   paths, cases, thresholds, splits, training options
data_utils/                   frame extraction, de-duplication, crops, masks, splits, tags, statistics
models/models.py              segmentation models and the optional phase head
training/                     dataset, augmentations, training loop, evaluation, qualitative dumps
tools/pick_challenging_frames.py
notebooks/View_mask.ipynb     mask inspection
tests/                        tests for the data steps (dedup, crops, masks, splits, previews)
                              and a training/evaluation smoke test
```

Run the tests with `pytest` (see [tests/README_Tests.md](tests/README_Tests.md)). The
training and evaluation smoke tests download pretrained encoder weights, so they need
network access.

---

## References

**Methods used in the pipeline**
- Variance of the Laplacian for blur detection: J. L. Pech-Pacheco et al., *Diatom
  autofocusing in brightfield microscopy: a comparative study*, ICPR 2000.
- SSIM for de-duplication: Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, *Image
  quality assessment: from error visibility to structural similarity*, IEEE TIP, 2004.

**Related work**
- R. G. Nespolo et al., *Feature Tracking and Segmentation in Real Time via Deep Learning
  in Vitreoretinal Surgery*, Ophthalmology Retina, 2023.
  [doi:10.1016/j.oret.2022.10.002](https://doi.org/10.1016/j.oret.2022.10.002)
- D. Mikhail et al., *The Role of Artificial Intelligence in Epiretinal Membrane Care: A
  Scoping Review*, Ophthalmology Science, 2025.
  [doi:10.1016/j.xops.2024.100689](https://doi.org/10.1016/j.xops.2024.100689)
- M. S. Ayhan et al., *Interpretable detection of epiretinal membrane from optical
  coherence tomography with deep neural networks*, Scientific Reports, 2024.
  [doi:10.1038/s41598-024-57798-1](https://doi.org/10.1038/s41598-024-57798-1)
- M. Hu et al., *OphNet: A Large-Scale Video Benchmark for Ophthalmic Surgical Workflow
  Understanding*, ECCV 2024. [arXiv:2406.07471](https://arxiv.org/abs/2406.07471)
- A. P. Twinanda et al., *EndoNet: A Deep Architecture for Recognition Tasks on
  Laparoscopic Videos*, IEEE TMI, 2017. [arXiv:1602.03012](https://arxiv.org/abs/1602.03012)
- M. Allan et al., *2017 Robotic Instrument Segmentation Challenge*, 2019.
  [arXiv:1902.06426](https://arxiv.org/abs/1902.06426)

---

## Citation

This work was presented at ARVO 2026:

> A. M. Thompson, S. Verma, P. Sorge, F. Murati, A. Sears, I. Kozak, and E. Lee,
> *Establishing a Pilot Benchmark for Epiretinal Membrane and Instrument Segmentation in
> Intraoperative Retinal Surgery Video*, ARVO Annual Meeting, 2026 (abstract).

```bibtex
@inproceedings{thompson2026erm,
  title     = {Establishing a Pilot Benchmark for Epiretinal Membrane and Instrument
               Segmentation in Intraoperative Retinal Surgery Video},
  author    = {Thompson, Alexander M. and Verma, Saurav and Sorge, Parker and
               Murati, Felipe and Sears, Avery and Kozak, Igor and Lee, Eungjoo},
  booktitle = {ARVO Annual Meeting},
  year      = {2026},
  note      = {Abstract}
}
```

---

## License

[MIT](LICENSE). Annotation uses Supervisely; frame extraction uses ffmpeg.

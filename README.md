# Clinical Skin Lesion Support System

An offline-first Windows desktop research prototype for skin-lesion localization,
classification, out-of-distribution (OOD) rejection, clinician review, feature annotation,
and report/data export. The repository also contains the data-preparation, classifier
experiment, and YOLO evaluation scripts used during development.

> [!CAUTION]
> This is a research and workflow prototype, not a medical device or an autonomous
> diagnostic system. Its predictions, confidence values, and `UNK` decisions can be wrong.
> A qualified clinician must review every result. Do not use it for patient care without
> independent clinical validation, security review, regulatory approval, and local governance.

## Current repository status

- `app_main.py` and `app/` contain the latest synced desktop application.
- Runtime localization uses YOLO only. The former SAM/MedSAM evaluation and inference helpers
  were removed because they were stale and depended on unavailable checkpoints/packages.
- The large deployment checkpoints are intentionally not committed, so a clean checkout cannot
  run inference until the required model files are supplied.
- `figures/` is the canonical, correctly spelled directory for project images, and all README
  references use it.

## What the desktop application does

The current workflow is:

1. A user enters a doctor display name and patient metadata.
2. The user selects a `.jpg`, `.jpeg`, or `.png` image.
3. YOLO proposes one or more lesion boxes.
4. Each crop is classified into one of eight known classes by the EXP6 cross-layer-attention
   Vision Transformer.
5. ViM compares the feature/logit geometry with the training distribution. A score below the
   configured threshold changes the final label to `UNK`.
6. The user reviews each pending lesion and can approve it, correct its label, redraw its box,
   or add a missing box. A redrawn/new box is classified again in a background worker.
7. Approved lesions can receive structured shape and dermoscopic-feature annotations.
8. The user can export selected lesions to a PDF report or export reviewed data to a ZIP archive.

```text
JPG/JPEG/PNG
    -> YOLO lesion boxes
    -> box crops
    -> resize to 384 x 384 + ImageNet normalization
    -> ViT-Base cross-layer attention
    -> class logits + feature vector
    -> ViM threshold
    -> known class or UNK
    -> clinician review
    -> SQLite / PDF / dataset ZIP
```

### Runtime architecture

| Stage | Current implementation |
| --- | --- |
| Localization | Ultralytics YOLO detector loaded from `lesion_model_12_gpu-3/weights/best.pt` |
| Runtime crop preprocessing | Direct crop, `384 x 384` resize, ImageNet mean/std normalization |
| Classification | `vit_base_patch16_384` with deep block 10 attending to shallow block 3 |
| OOD rejection | ViM score: logit energy minus the scaled residual-feature norm |
| Compute device | CUDA when available; otherwise CPU |
| Review | Approve/correct labels, redraw boxes, or add manually detected lesions |
| Persistence | Local SQLite database plus copied raw images and approved crops |
| Outputs | Annotated PDF reports and ZIP datasets selected by date range |

The runtime does **not** call the dermatoscope-border removal and mean-color square-padding
function in `pipeline.py`. That function belongs to the offline research-data preparation
workflow described below.

### Label set

| Code | Meaning |
| --- | --- |
| `MEL` | Melanoma |
| `NV` | Melanocytic nevus |
| `BCC` | Basal cell carcinoma |
| `AK` | Actinic keratosis |
| `BKL` | Benign keratosis-like lesion |
| `DF` | Dermatofibroma |
| `VASC` | Vascular lesion |
| `SCC` | Squamous cell carcinoma |
| `UNK` | Unknown/out-of-distribution rejection label |

`UNK` is not a diagnosis. At runtime, softmax is evaluated over the first eight known classes;
ViM supplies the rejection decision. For a known class, the displayed confidence is the maximum
softmax value. For `UNK`, it is a sigmoid mapping of the ViM score's distance from the threshold.
Those two values have different meanings and neither is calibrated as a clinical probability.

### Human annotations and exports

After a lesion is approved, the application supports:

- lesion-level shape fields such as asymmetry and border irregularity;
- a manually drawn diameter line with a user-entered millimetre value;
- circularity/compactness and eccentricity choices;
- region-box annotations with notes for active Pigment, Vascular, Keratin/Surface, and
  Regression/White Structures features;
- annotation notes and deletion of saved annotations.

The PDF export contains patient/doctor metadata, annotated visual evidence, reviewed lesion
labels, descriptions, and saved feature annotations. A historical example is available at
[`reports/Lesion_Report.pdf`](reports/Lesion_Report.pdf).

The dataset exporter can select the last week, month, year, all records, or a custom date range.
Its ZIP contains:

```text
raw_images/
crop_images/
boxes/                  # final boxes as JSON
label.csv
metadata.csv
feature_annotations.csv
```

## Installation and source run

### Prerequisites

- Windows 10/11 is the primary desktop/build target.
- Python 3.10 or newer. The code-style target is Python 3.10; use a version supported by your
  selected PyTorch build.
- Enough disk and memory for the external detector and approximately 1 GB classifier checkpoint.
- A CUDA-capable PyTorch installation is optional; CPU fallback is implemented.

Create and activate an environment from the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` covers the desktop application, PyInstaller packaging, and most research
scripts. Ruff is installed separately. Some one-off research scripts have additional assumptions
not fully captured there: `class_dis.py` imports Seaborn,
`setup_data_yolo.py` imports PyYAML directly, and `gen_caption.py` assumes a local LLaVA-Med model
plus a compatible 4-bit `bitsandbytes`/`accelerate` environment.

### Required model artifacts

Supply this exact relative layout under either the repository root or an external model root:

```text
<model-root>/
|-- checkpoints/
|   |-- EXP6_ViT_384_CrossAtt_ViM_best.pth
|   |-- EXP6_ViT_384_CrossAtt_ViM_vim_params.pt
|   `-- vim_threshold.json                         # optional in code; strongly recommended
`-- lesion_model_12_gpu-3/
    `-- weights/
        `-- best.pt
```

The files are not present in this repository, and no download URL or checksum is currently
defined. The `YOLO/yolo12n.pt` file is a starter model, not the trained deployment detector.

To keep the large files outside the checkout, set `LESION_ANALYSIS_MODEL_DIR` to `<model-root>`:

```powershell
$env:LESION_ANALYSIS_MODEL_DIR = "D:\lesion-analysis-models"
python app_main.py
```

If the model tree is placed directly in the repository, no environment variable is needed:

```powershell
python app_main.py
```

The app loads models while creating the main window, so a missing/incompatible checkpoint stops
startup. `vim_threshold.json` is optional only for code compatibility; when absent, the app uses
the placeholder value `-5.0`. A deployment should use a threshold calibrated on its intended
validation population.

### Local writable data

On Windows, the app writes to `%LOCALAPPDATA%\LesionAnalysisApp`:

| Path | Content |
| --- | --- |
| `database.db` | Doctors, patients, records, approved lesions, boxes, and feature annotations |
| `images/` | Copies of imported source images |
| `crops/` | Crops saved when lesions are approved/corrected |
| `app_debug.log` | Application and inference log |

PDF and ZIP destinations are chosen by the user. On a non-Windows source run without
`LOCALAPPDATA`, the code falls back to `~/LesionAnalysisApp`.

## Windows build and installer

After installing `requirements.txt`, provide the model artifacts above and run:

```powershell
.\build.bat
```

`LesionAnalysisApp.spec` uses the repository root by default and honors
`LESION_ANALYSIS_MODEL_DIR`. It fails early when one of the three required model files is absent,
bundles `vim_threshold.json` when available, and writes:

```text
dist/LesionAnalysisApp/
```

After building, compile `setup_script.iss` with Inno Setup (from the IDE or with `ISCC.exe`):

```powershell
ISCC.exe setup_script.iss
```

The installer is written to `Output/Setup_LesionAnalysis_v2.exe`. The installer script requests
administrator privileges. Source/import/offscreen UI, temporary-database, PDF, asset, syntax, and
Ruff checks passed during the app sync; full model inference and a full packaged build were not
run because the external classifier checkpoint was not copied into this repository.

## Research data contract

The committed code was developed around ISIC 2018 data for lesion localization and ISIC 2019
plus Derm12345-oriented preparation for classification. The datasets themselves are not included,
and there is no committed final dataset manifest, license record, or checksum. Exact final sample
counts therefore cannot be established from a clean checkout.

`Config.BASE_DATA_DIR` currently points to a machine-specific external Linux path. Update it before
running classifier experiments. The standard loader expects:

```text
<BASE_DATA_DIR>/
|-- train/
|   |-- train.csv
|   `-- <image-id>.jpg
|-- val/
|   |-- val.csv
|   `-- <image-id>.jpg
`-- test/
    |-- test.csv
    `-- <image-id>.jpg
```

The label CSV format is one row per image, with the image identifier stored without `.jpg`:

```csv
image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK
ISIC_example,0,1,0,0,0,0,0,0,0
```

The loader treats every column other than `image` as a class column and chooses the maximum value,
so label files should be one-hot and use the class order above. Vision-language EXP3 additionally
expects `train/train_captions.csv` and `*_metadata.csv` files with `image`, `age_approx`, `sex`,
and `anatom_site_general`.

### Offline preprocessing

`pipeline.process_and_smart_resize` checks the four corners for a dark dermatoscope scope,
extracts the largest foreground contour when a scope is found, erodes and softly blends its border
with the mean skin color, square-pads with the mean color, and resizes to 384 pixels. When no scope
is detected, it square-pads the original image with its mean color before resizing.

`scripts/data_prep/preprocess_full_dataset.py` applies that transform to all splits. For training it
keeps 60% of `NV` rows and generates five augmentations per image for the configured minority set
`DF`, `VASC`, `SCC`, `AK`, and `UNK`.

Most data-preparation scripts are reproducibility utilities with hard-coded Windows or Linux paths,
not portable command-line programs. Review and change their constants before running them. In
particular, `preprocess_full_dataset.py` deletes an already existing computed destination with
`shutil.rmtree`; use a new/disposable output location and keep backups.

## Classifier experiments

Experiment numbers describe the research history rather than stable product versions:

| Experiment/scripts | Implemented approach |
| --- | --- |
| EXP1 | ConvNeXt-Base baseline with weighted, label-smoothed cross-entropy |
| MSP rejection (`train_exp2.py`) | Evaluates the EXP1 checkpoint with a fifth-percentile maximum-softmax threshold; despite its name, it does not train EXP2 |
| EXP2 metric helpers | ConvNeXt metric features with Euclidean/Mahalanobis rejection; included scripts assume pre-existing metric checkpoints/statistics |
| EXP3 | ConvNeXt/PubMedBERT contrastive vision-language model with LoRA and a cross-batch queue |
| EXP4 | DINO ViT Base at 224 pixels with ViM |
| EXP5 | ViT Base at 384 pixels with ViM |
| EXP6 | ViT Base 384 with cross-layer attention and ViM; this is the desktop runtime model |
| EXP7 | ViT 384 with multiclass and auxiliary multilabel heads plus ViM |
| EXP8 | ConvNeXt-Base at 384 pixels with ViM |

The repository does not contain a trainer that creates the
`EXP2_Metric_Margin_<margin>_best.pth` model or Euclidean centroid artifact expected by the EXP2
metric validators. The Mahalanobis extractor can create its statistics only after that model
checkpoint exists. EXP3 also requires captions and external pretrained
language/vision-language assets. Research model constructors may download pretrained weights
through torchvision, timm, or Hugging Face when a local cache is unavailable.

For the model used by the application:

```powershell
python scripts/experiments/train_exp6.py
python scripts/experiments/validate_exp6.py
```

With paths and data prepared, training writes checkpoints/logs relative to the repository root:

```text
checkpoints/EXP6_ViT_384_CrossAtt_ViM_last.pth
checkpoints/EXP6_ViT_384_CrossAtt_ViM_best.pth
checkpoints/EXP6_ViT_384_CrossAtt_ViM_vim_params.pt
checkpoints/vim_threshold.json
logs/EXP6_ViT_384_CrossAtt_ViM_training.log
```

`validate_exp6.py` derives the ViM threshold from the fifth percentile of validation scores, saves
it for the app, evaluates the test split, and prints balanced accuracy, per-class AUC/AP,
sensitivity, specificity, predictive values, Dice/F1, and a confusion matrix.

## YOLO localization workflow

The remaining `YOLO/` scripts support a YOLO-only workflow:

- `label_YOLO.py` converts the largest contour in an ISIC 2018 binary mask to a one-class YOLO box.
- `setup_data_yolo.py` assembles train/validation/test trees with symlinks and writes a dataset YAML.
- `train_yolo_cpu.py` trains the included nano starter variants.
- `test_yolo.py` and `test_yolo_4_models.py` evaluate detector checkpoints.
- `preprocess_yolo_crop.py` uses the best detected box to build cropped classifier images.
- `compare_yolo_paper.py` and `yolo_comparison.csv` preserve comparison artifacts.

These scripts also contain machine-specific paths. Run them from `YOLO/` only after updating the
source directories, detector paths, and `isic.yaml`. Despite its historical filename,
`train_yolo_cpu.py` currently sets `device=0`, enables AMP, and trains YOLOv8n, YOLO11n, YOLO12n,
and YOLO26n sequentially on the first GPU.

## Recorded result snapshots

The committed [`YOLO/yolo_comparison.csv`](YOLO/yolo_comparison.csv) contains this detector snapshot:

| Model | mAP50 | mAP50-95 | Precision | Recall | Inference (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO12 | 0.9852 | 0.7061 | 0.9633 | 0.9520 | 1.87 |
| YOLO11 | 0.9831 | 0.6843 | 0.9680 | 0.9379 | 1.78 |
| YOLOv8 | 0.9794 | 0.6661 | 0.9480 | 0.9220 | 1.45 |
| YOLO26 | 0.9755 | 0.6799 | 0.9645 | 0.9450 | 1.68 |

The classification/OOD figure script stores `0.555` balanced multiclass accuracy and `0.315` UNK
recall for the proposed CrossAtt+ViM series. The latency figure script stores `0.70 s` (GPU) and
`2.57 s` (CPU) for a YOLO+ViT-ViM example involving nine lesions. These are plotting inputs, not
automatically reproduced test results: the original hardware details, full logs, deployment
checkpoints, and dataset manifest are not committed. Rerun evaluation on the intended environment
before citing or comparing them, and do not treat the timings as an application guarantee.

## Code style

`.editorconfig`, `.gitattributes`, and `pyproject.toml` define UTF-8 text, line endings, four-space
Python indentation, a 100-character Python line length, double-quoted Python formatting, and the
Ruff lint rule set. Install Ruff separately and run from the repository root:

```powershell
python -m pip install ruff
ruff format .
ruff check .
```

There is no formal automated unit/integration test suite or CI workflow in this repository. Files
under `scripts/testing/` are plotting/manual diagnostic utilities and several require local assets.

## Repository layout

```text
app_main.py                 Desktop entry point
app/                        Current UI, inference, SQLite, annotation, and reporting package
app/assets/                 Application icon and institutional logo
app/runtime_model.py        Minimal EXP6 architecture used by the packaged app
models.py                   Research model architectures for EXP1-EXP8
pipeline.py                 Offline preprocessing and standard dataset/loaders
config.py                   Research paths, class order, device, and hyperparameters
utils.py                    Logging, checkpoints, class weights, and evaluation tables
scripts/data_prep/          Dataset conversion, balancing, metadata, and EDA utilities
scripts/experiments/        Classifier training, ViM extraction, and validation scripts
scripts/testing/            Manual visualization/diagnostic scripts
YOLO/                       YOLO data, training, evaluation, cropping, and result artifacts
figures/                    Correctly named project figure directory
reports/                    Example PDF report
LesionAnalysisApp.spec      PyInstaller bundle definition
build.bat                   Windows PyInstaller wrapper
setup_script.iss            Inno Setup installer definition
requirements.txt            Combined app/research dependencies
pyproject.toml              Ruff configuration
```

## Limitations, privacy, and safety

- The supported class set is narrow; many diseases and image domains are outside it.
- ViM rejection reduces forced known-class predictions but cannot guarantee detection of every OOD
  case. Its threshold must be validated after any model, preprocessing, camera, or population change.
- Input validation is limited to common image extensions; there is no DICOM workflow, calibration
  check, acquisition-quality gate, or prospective clinical validation.
- Images, crops, logs, and clinical metadata are stored locally but are not encrypted by this code.
  The doctor-name screen is not authentication, and there is no role-based access control,
  anonymization, retention policy, audit trail suitable for compliance, or secure deletion workflow.
- Local execution alone does not establish HIPAA, GDPR, or any other regulatory compliance. Use only
  de-identified test data until the application has passed the required privacy/security process.
- The repository does not include deployment checkpoint provenance, checksums, a final data manifest,
  or automated end-to-end reproducibility tests.
- No `LICENSE` file is committed. Confirm the licenses and redistribution terms for source,
  datasets, pretrained backbones, trained weights, and generated artifacts before distribution.

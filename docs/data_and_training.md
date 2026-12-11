# Dataset and training guide

## Dataset formats

### Binary folders (available locally)

The binary loader expects the following case-insensitive folder names:

```text
data\APTOS 2019 (Original) (Binary)\
  DR\
  No DR\
```

Supported image extensions include PNG, JPEG, BMP, and TIFF. The loader checks
decoding, hashes exact duplicates, and excludes duplicate image content assigned
to conflicting labels.

The local evaluation report records 3,662 candidate files; 3,654 were included
after eight conflicting-label duplicate copies were excluded. The labels are
binary, not five grades. The dataset has no patient IDs, so validation and test
splits are image-level; the split groups exact duplicate files but cannot
identify paired eyes from the same person.

### Five-grade APTOS-style CSV (not currently present)

The five-grade loader expects:

```text
data\aptos\
  train.csv
  train_images\
    <images referenced by id_code>
```

`train.csv` must include `id_code` and `diagnosis`. Diagnosis values must be
integers 0–4. Images can be in `train_images`, `images`, or the dataset
directory. Obtain the data under its original terms; do not assume the binary
folder dataset can substitute for these labels.

## Split and training procedure

Both training pipelines use a reproducible stratified 70/15/15
train/validation/test split. Exact matching image hashes are kept together.
Because there are no patient identifiers, these are not patient-level splits.

Training supports EfficientNet-B0 or ResNet50 transfer learning. It first trains
the classifier head and can then fine-tune the top backbone blocks. The
validation set is used for model selection and temperature calibration; the
held-out test set is used for final reported metrics. Do not tune against the
test set and then present it as an untouched final evaluation.

### Binary training command

```powershell
.\.venv\Scripts\python.exe -m models.train_binary `
  --data-dir "data\APTOS 2019 (Original) (Binary)" `
  --output-dir "saved_models\binary" `
  --architecture efficientnet_b0 `
  --batch-size 16 `
  --epochs-head 5 `
  --epochs-finetune 10
```

Optional arguments include `--architecture resnet50`, `--subset N`,
`--no-pretrained`, `--no-ben-graham`, `--resume`, and `--cpu`. The interactive
Model training page exposes the same main settings and streams progress after
completed epochs.

### Five-grade training command

Only run this after obtaining the five-grade CSV and image files:

```powershell
.\.venv\Scripts\python.exe -m models.train `
  --data-dir "data\aptos" `
  --output-dir "saved_models" `
  --architecture efficientnet_b0 `
  --batch-size 16 `
  --epochs-head 5 `
  --epochs-finetune 10
```

## Output artifacts

Each training pipeline writes a `best_model.pt`, a resumable checkpoint, an
`evaluation_report.json`, and available confusion-matrix, ROC, and calibration
plots. The report records task, dataset integrity counts, split details,
metrics, calibration, and limitations. The five-grade and binary outputs must
remain in separate directories.

For GPU-oriented Colab/Kaggle notes, see
[colab_training.md](colab_training.md). The app can also analyze actual local
class counts, image dimensions, splits, and a deterministic sample of technical
quality checks on the Dataset patterns page.

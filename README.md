[README.md](https://github.com/user-attachments/files/36200482/README.md)
# DrishtiAI

DrishtiAI is a local, offline-first research prototype for exploring supervised
learning on retinal fundus images. It combines model training and evaluation
with a consent-oriented screening workflow, technical image checks, Grad-CAM
visualizations, downloadable research reports, and an optional Gemini-powered
assistant for app navigation and terminology.

> **Research prototype only. Not a medical device or diagnosis.** A qualified
> clinician must make all care decisions. The included model was evaluated on
> an internal image-level split and has not been validated on rural cameras,
> patients, or clinical workflows.

## Current project status

- The local dataset is **binary** (`DR` and `No DR`), not five-grade severity data.
- A trained binary checkpoint and held-out evaluation report are available under
  `saved_models\binary\`.
- No compatible five-grade checkpoint or original APTOS five-grade dataset is
  currently present. Five-grade inference and training therefore remain
  unavailable until you supply the correct labeled data and train that task.
- Binary results are kept in a separate research demo and are never converted
  into severity grades or patient referrals.

## Run on Windows

Use Python 3.12 and PowerShell from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

Run the test suite with:

```powershell
python -m pytest -q
```

If PowerShell blocks activation, use the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Train a model

### Binary DR / No DR

The local binary dataset must contain these class folders:

```text
data\
  APTOS 2019 (Original) (Binary)\
    DR\
    No DR\
```

Train or retrain the separate binary classifier:

```powershell
.\.venv\Scripts\python.exe -m models.train_binary `
  --data-dir "data\APTOS 2019 (Original) (Binary)" `
  --output-dir "saved_models\binary"
```

The default run trains EfficientNet-B0 using all valid images. Add
`--architecture resnet50` to use ResNet50, or `--subset 256` for a small
pipeline smoke run (not for meaningful performance estimates). Training uses
CPU by default; optional pretrained weights may need to be downloaded once.

### Five-grade DR severity

The original APTOS-style dataset is **not included**. After obtaining it under
the dataset's terms, arrange it as follows:

```text
data\
  aptos\
    train.csv                 # id_code, diagnosis columns; diagnosis 0–4
    train_images\
      <image files>
```

Then train the independent five-grade model:

```powershell
.\.venv\Scripts\python.exe -m models.train `
  --data-dir "data\aptos" `
  --output-dir "saved_models"
```

Training saves the checkpoint and held-out report in the chosen output
directory. Five-grade screening inference is enabled only when
`saved_models\best_model.pt` is available and has the expected five outputs.
See [dataset and training notes](docs/data_and_training.md) before training.

## App areas

- **Dashboard:** local counts and camp summaries.
- **Patient registration:** pseudonymous IDs by default; identifiable fields are
  optional and should only be used when authorized and necessary.
- **Screening & referrals:** consented intake and clinician-directed follow-up;
  five-grade research inference appears only when a compatible checkpoint exists.
- **Model demo & explanation:** isolated binary inference, technical quality
  checks, class-specific Grad-CAM, and downloadable per-image research reports.
- **Model training / Model evaluation:** real local training controls and saved
  held-out metrics; missing reports are shown as missing, not fabricated.
- **Dataset patterns:** observed class counts, split counts, image dimensions,
  and sampled technical checks.
- **Screening history:** pseudonymous local records, review markers, and audit
  events.
- **About / research:** project methodology and limitations.
- **App assistant:** Gemini-powered help for app navigation and research terms.

## Data and privacy

Uploaded images are processed in memory and are not written to the project or
screening database. The local SQLite database is **not encrypted**, the app has
no user authentication or role-based access control, and its audit trail is not
tamper-proof. Use fictional or pseudonymous data for demonstrations, restrict
access to the computer, and do not treat deletion confirmation as authorization.

The optional App assistant sends recent chat text and a fixed, non-sensitive app
guide to Google Gemini to generate answers. It does not access or send uploaded images,
patient records, reports, source files, or database contents. Do not enter
identifiable, clinical, or other sensitive information in assistant chat.
Google processes the chat under its Gemini API terms; the assistant is not available
offline and does not provide medical advice.

To enable it, copy `.streamlit\secrets.toml.example` to
`.streamlit\secrets.toml` and add your Gemini API key, or set the
`GEMINI_API_KEY` environment variable. Keep the real secrets file private; it is
excluded from source control.

Read [architecture](docs/architecture.md),
[explainability](docs/explainability.md), and
[ethics and limitations](docs/ethics_and_limitations.md) before presenting or
using the prototype.

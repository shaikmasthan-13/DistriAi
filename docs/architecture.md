# Architecture

DrishtiAI is a local Streamlit application. Images and model inference stay on
the workstation; SQLite stores screening workflow metadata, not uploaded
fundus-image files. An optional Gemini assistant sends only recent chat text and
a fixed app-help guide to the external API. It does not receive source files,
images, reports, database contents, or patient records.

## Application flow

```text
Streamlit pages
  ├─ Dashboard and pseudonymous patient registration
  ├─ Screening intake, consent, image quality, optional five-grade inference
  ├─ Separate binary research demo and Grad-CAM
  ├─ Training, held-out evaluation, and dataset pattern exploration
  ├─ Optional Gemini assistant for app help (text only)
  └─ Local screening history and audit trail
        │
        ├─ database/db.py + database/schema.sql
        │     └─ data/drishti_ai.db (local SQLite)
        ├─ models/preprocessing.py + models/image_quality.py
        ├─ models/model_loader.py + models/predict.py
        ├─ models/binary_inference.py + models/explainability.py
        └─ models/train.py / models/train_binary.py
              └─ saved_models/ (five-grade) and saved_models/binary/
```

## Separate model tasks

The app has two distinct supervised-learning tasks:

1. **Five-grade severity:** class IDs 0–4 represent No DR, Mild NPDR, Moderate
   NPDR, Severe NPDR, and Proliferative DR. Its checkpoint belongs at
   `saved_models/best_model.pt`.
2. **Binary classification:** the local folder labels are No DR and DR. Its
   checkpoint belongs at `saved_models/binary/best_model.pt` and is used only
   by the research demo and binary evaluation page.

The binary checkpoint is never treated as a five-grade model. A compatible
five-grade checkpoint is required before that inference path becomes available.

## Screening data flow

1. An operator selects a local patient record and records the applicable
   consent/intake information.
2. Uploaded images are decoded and technically checked in memory. Image files
   are not persisted to disk or inserted into SQLite.
3. If a valid five-grade checkpoint exists, the model may produce a research
   estimate and uncertainty information. Otherwise, the page retains its
   no-model workflow.
4. The bilateral workflow combines image-level quality and model outputs into
   conservative screening states. A failed quality check or uncertain model
   output is not presented as a confident negative.
5. Clinician-directed follow-up is tracked separately from model output.

The workflow is not an autonomous diagnosis or treatment decision.

## Optional app assistant

The assistant answers app-navigation and general research-term questions using
a fixed page guide. Recent chat text is sent to Google Gemini; chat is not available
offline. The assistant has no access to uploaded images, database records,
reports, or project source files. Users must not submit patient identifiers,
clinical details, or other sensitive information.

## Storage and audit

SQLite contains patient and screening identifiers, workflow metadata,
referrals, review markers, and append-only-by-convention audit events. The app
does not provide authentication, encryption at rest, role authorization,
tamper-evident logging, or managed backup. See
[ethics and limitations](ethics_and_limitations.md).

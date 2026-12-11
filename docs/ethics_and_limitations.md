# Ethics, privacy, and limitations

## Intended use

This is a student research and demonstration project. It is not a medical
device, diagnostic system, or replacement for an eye-care professional. Model
outputs and generated reports must not be used alone to diagnose, triage, or
select treatment.

## Consent and data minimization

- Obtain appropriate informed consent and institutional approval before
  collecting or analyzing real patient data.
- The registration page defaults to a random pseudonymous participant ID and
  neutral values. Identifiable fields are optional; use them only when
  authorized and necessary.
- Keep any participant-ID re-identification key outside this application.
- Uploaded fundus images are session-only and are not stored in the screening
  database or project files.
- The local SQLite database may contain identifying information if an operator
  enters it. It is not encrypted, and this prototype has no authentication,
  role-based access, or secure remote storage.
- The optional app assistant sends recent chat text and a fixed app-help guide
  to Google Gemini. It does not access local patient records or uploaded images. Do not
  submit identifiers, clinical details, or other sensitive information; review
  Google's Gemini API terms before enabling the assistant.

## Model and dataset limits

- The currently available model is binary DR / No DR. It does not identify
  severity grades or provide a validated referral threshold.
- Its held-out metrics come from an internal image-level split of a public
  dataset. They are not external validation or clinical evidence.
- The dataset lacks patient identifiers. Hash grouping prevents exact duplicate
  images from crossing splits, but paired eyes from one patient may still cross
  splits.
- APTOS-style hospital images do not establish performance on rural or portable
  cameras, different populations, or different image acquisition conditions.
- Technical quality heuristics and Grad-CAM overlays are not clinically
  validated.
- No subgroup analysis is claimed unless the required consented source metadata
  actually exists.

## Before any real-world deployment

Prospective evaluation would be needed on representative cameras, sites, and
populations, with patient-level partitioning, external test data, subgroup
analysis where justified and consented, clinician-led workflow studies,
security/privacy review, and all required institutional and regulatory review.
This project does not perform those activities.

## Local operations

Restrict access to the workstation and protect backups. The audit trail is not
tamper-proof. A confirmation prompt for deleting a record is not an
authorization mechanism, and deletion may not remove independent backups.

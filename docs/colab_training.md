# Training DrishtiAI on Colab / Kaggle GPU

The training scripts support CPU and CUDA. You can run them on a compatible
Colab/Kaggle GPU environment, then copy the generated checkpoint and report
back to the matching output directory. Review the
[dataset and training guide](data_and_training.md) first.

## Command block (GPU)

```bash
python -m models.train \
  --data-dir data/aptos \
  --output-dir saved_models \
  --architecture efficientnet_b0 \
  --img-size 224 \
  --batch-size 16 \
  --epochs-head 5 \
  --epochs-finetune 10 \
  --export-onnx
```

The five-grade APTOS-style data must be downloaded and placed under
`data/aptos/` first. The current local dataset is binary and cannot be used with
this command.

## Copy back to Windows

Place these generated files into `saved_models/` on your Windows laptop:
- `saved_models/best_model.pt`
- `saved_models/evaluation_report.json`
- `saved_models/confusion_matrix.png`
- `saved_models/roc_curves.png`
- `saved_models/reliability_curve.png`

Once `saved_models/best_model.pt` is present, DrishtiAI automatically exits Demo Mode and runs offline CPU inference.

## Binary DR / No DR dataset

The separate class-folder dataset at `data/APTOS 2019 (Original) (Binary)` is a **binary** task, not the original five-grade APTOS task. It must contain `DR/` and `No DR/` folders. Train it without overwriting the five-grade model:

```powershell
.\.venv\Scripts\python.exe -m models.train_binary `
  --data-dir "data\APTOS 2019 (Original) (Binary)" `
  --output-dir "saved_models\binary"
```

The binary model and held-out report are saved under `saved_models/binary/`. The report includes accuracy, balanced accuracy, DR sensitivity, No DR specificity, ROC-AUC, calibration, and plots. These binary labels do not distinguish DR grades or define a clinical referral threshold; the results are for research/class-project demonstration only.

When that checkpoint is present, the **Model demo & explanation** page can run a
quality-gated binary prediction on one uploaded fundus image, show a Grad-CAM
visualization, and generate a per-image PDF/JSON report. This isolated page does not
create a patient screening result or referral. Grad-CAM is not a lesion map, and
neither the prediction nor the test metrics are clinical validation. Images are
processed in memory and are not saved to the database or project files.

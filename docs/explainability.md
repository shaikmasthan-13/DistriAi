# Model inference and explainability

## Image handling

Image preprocessing is shared between training and inference: RGB decoding,
consistent resizing and ImageNet normalization, with optional black-border
cropping and Ben Graham local-contrast enhancement. Inference also applies
technical image checks. A failed check leads to recapture/review rather than a
confident model interpretation.

## Grad-CAM

The app supports class-specific Grad-CAM for EfficientNet-B0 and ResNet50:

1. A forward hook captures activations from the final convolutional block.
2. Backpropagation obtains gradients for the selected output class.
3. Spatially averaged gradients weight the captured feature maps.
4. The weighted maps are summed, passed through ReLU, normalized, and overlaid
   on the input image.

The heatmap highlights regions that influenced a selected class score in this
model run. It is not a lesion segmentation, a causal explanation, or evidence
that a highlighted area is clinically meaningful.

## Research outputs

The binary demo produces DR and No DR scores, technical quality status,
uncertainty information, Grad-CAM maps, and a per-image PDF/JSON report. It does
not add a patient screening result, assign a DR grade, or create a referral.
Uploaded demo images are processed in memory.

Five-grade screening reports are available only when an independently trained
and compatible five-grade checkpoint is present. The binary checkpoint must
not be copied or relabeled to enable that path.

"""In-memory PDF report generation for the binary research demo."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from io import BytesIO
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def build_binary_case_report_pdf(
    case_code: str,
    result: dict[str, Any],
    source_preview_png: bytes,
) -> bytes:
    """Build a non-diagnostic case PDF in memory without saving uploaded images."""
    if result.get("class_name") not in {"DR", "No DR"}:
        raise ValueError("A successful binary model result is required for a case report.")
    if not result.get("gradcam_overlay_png"):
        raise ValueError("A Grad-CAM overlay is required for the case report.")

    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title="DrishtiAI research demo report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0B2545"),
        spaceAfter=8,
    )
    body_style = styles["BodyText"]
    elements: list[Any] = [
        Paragraph("DrishtiAI binary model research report", title_style),
        Paragraph(
            "<b>Educational prototype only.</b> This binary model output is not a "
            "medical diagnosis, does not identify DR severity, and must not be used "
            "to make referral or treatment decisions. A qualified eye-care "
            "professional must assess clinical concerns.",
            body_style,
        ),
        Spacer(1, 10),
        Paragraph(
            f"<b>Report ID:</b> {escape(case_code.strip()) if case_code.strip() else 'Not provided'}"
            f"&nbsp;&nbsp;&nbsp; <b>Generated:</b> "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            body_style,
        ),
        Spacer(1, 8),
    ]

    probabilities = result["probabilities"]
    result_table = Table(
        [
            ["Research model output", "Model probability"],
            [escape(str(result["class_name"])), f"{probabilities[result['class_name']]:.1%}"],
            [
                "DR",
                f"{probabilities['DR']:.1%}",
            ],
            [
                "No DR",
                f"{probabilities['No DR']:.1%}",
            ],
        ],
        colWidths=[3.2 * inch, 3.2 * inch],
    )
    result_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0B2545")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.extend([result_table, Spacer(1, 10)])

    def report_image(image_bytes: bytes) -> Image:
        with PILImage.open(BytesIO(image_bytes)) as source:
            source_width, source_height = source.size
        image = Image(BytesIO(image_bytes))
        scale = min(3.0 * inch / source_width, 2.45 * inch / source_height)
        image.drawWidth = source_width * scale
        image.drawHeight = source_height * scale
        return image

    image_table = Table(
        [
            [
                Paragraph("<b>Uploaded image preview</b>", body_style),
                Paragraph("<b>Grad-CAM overlay</b>", body_style),
            ],
            [
                report_image(source_preview_png),
                report_image(result["gradcam_overlay_png"]),
            ],
        ],
        colWidths=[3.2 * inch, 3.2 * inch],
    )
    image_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.extend(
        [
            image_table,
            Spacer(1, 8),
            Paragraph(
                "Grad-CAM highlights image regions that influenced this binary "
                "classification score. It is not a lesion map, proof of disease, "
                "or a clinically validated explanation.",
                body_style,
            ),
            Spacer(1, 6),
            Paragraph(
                "The experiment used binary DR/No DR labels from APTOS-derived data. "
                "The held-out split is image-level because patient identifiers were "
                "unavailable; external validation on rural cameras and populations "
                "has not been performed. Uploaded images and this report are generated "
                "in memory and are not written to the project database or disk.",
                body_style,
            ),
        ]
    )
    document.build(elements)
    return output.getvalue()


def build_five_grade_screening_report_pdf(
    screening_code: str,
    screening_tier: str,
    left_result: dict[str, Any],
    right_result: dict[str, Any],
    left_preview_png: bytes,
    right_preview_png: bytes,
    left_gradcam_png: bytes | None,
    right_gradcam_png: bytes | None,
    model_version: str,
    human_review_status: str,
) -> bytes:
    """Build a bilateral, non-diagnostic report for a five-grade model result."""
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=letter,
        rightMargin=0.5 * inch,
        leftMargin=0.5 * inch,
        topMargin=0.4 * inch,
        bottomMargin=0.4 * inch,
        title="DrishtiAI screening research report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ScreeningReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0B2545"),
        spaceAfter=8,
    )
    body_style = styles["BodyText"]
    elements: list[Any] = [
        Paragraph("DrishtiAI screening research report", title_style),
        Paragraph(
            "<b>Research prototype only; not a diagnosis.</b> Model outputs require "
            "qualified clinician review. Public-dataset metrics do not establish "
            "clinical accuracy or rural deployment readiness.",
            body_style,
        ),
        Spacer(1, 8),
        Paragraph(
            f"<b>Screening record:</b> {escape(screening_code)}&nbsp;&nbsp; "
            f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            body_style,
        ),
        Paragraph(
            f"<b>Screening tier:</b> {escape(screening_tier)}&nbsp;&nbsp; "
            f"<b>Image quality:</b> {escape(str(left_result['quality_report']['passed']) + ' / ' + str(right_result['quality_report']['passed']))}&nbsp;&nbsp; "
            f"<b>Human review:</b> {escape(human_review_status)}",
            body_style,
        ),
        Paragraph(f"<b>Model version:</b> {escape(model_version)}", body_style),
        Spacer(1, 8),
    ]

    def eye_summary(eye_name: str, result: dict[str, Any]) -> list[list[str]]:
        if result.get("probabilities") is None:
            grade_text = "Withheld: image quality gate failed"
            referral_probability = "Not available"
            probability_text = "No model output"
        else:
            grade_text = str(result["grade_name"])
            referral_probability = f"{result['referable_prob']:.1%}"
            probability_text = "; ".join(
                f"{escape(str(name))}: {float(value):.1%}"
                for name, value in result["probabilities"].items()
            )
        return [
            [eye_name, "Model result"],
            ["Predicted grade", grade_text],
            ["Referable probability", referral_probability],
            ["Class probabilities", probability_text],
        ]

    summary_rows = []
    for eye_rows in (
        eye_summary("Left eye", left_result),
        eye_summary("Right eye", right_result),
    ):
        summary_rows.extend(eye_rows)
        summary_rows.append(["", ""])
    summary = Table(summary_rows, colWidths=[2.5 * inch, 4.0 * inch])
    summary.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#E2E8F0")),
                ("GRID", (0, 0), (-1, -2), 0.35, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("SPAN", (0, 4), (-1, 4)),
                ("SPAN", (0, 9), (-1, 9)),
            ]
        )
    )
    elements.extend([summary, Spacer(1, 8)])

    def report_image(image_bytes: bytes | None) -> Any:
        if image_bytes is None:
            return Paragraph("Not generated for an ungradable image.", body_style)
        with PILImage.open(BytesIO(image_bytes)) as source:
            source_width, source_height = source.size
        image = Image(BytesIO(image_bytes))
        scale = min(3.0 * inch / source_width, 2.15 * inch / source_height)
        image.drawWidth = source_width * scale
        image.drawHeight = source_height * scale
        return image

    for eye_name, preview, gradcam in (
        ("Left eye", left_preview_png, left_gradcam_png),
        ("Right eye", right_preview_png, right_gradcam_png),
    ):
        elements.append(Paragraph(f"<b>{eye_name} image and explanation</b>", body_style))
        eye_images = Table(
            [
                [
                    Paragraph("Uploaded image", body_style),
                    Paragraph("Grad-CAM for predicted grade", body_style),
                ],
                [report_image(preview), report_image(gradcam)],
            ],
            colWidths=[3.2 * inch, 3.2 * inch],
        )
        eye_images.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.extend([eye_images, Spacer(1, 6)])

    elements.append(
        Paragraph(
            "Grad-CAM shows image regions that influenced a model score; it does not "
            "identify lesions or prove disease. A low-risk model result does not "
            "confirm that a person is disease-free. Possible referable, uncertain, "
            "or ungradable cases need professional assessment or recapture as "
            "appropriate. Uploaded images are session-only and are not saved.",
            body_style,
        )
    )
    document.build(elements)
    return output.getvalue()

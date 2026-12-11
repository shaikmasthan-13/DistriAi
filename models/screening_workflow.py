"""Conservative bilateral tiering for the five-grade research model."""

from typing import Any


def combine_bilateral_results(
    left_result: dict[str, Any],
    right_result: dict[str, Any],
) -> dict[str, Any]:
    """Combine two five-grade eye outputs into one conservative workflow tier."""
    eye_results = (left_result, right_result)
    quality_passed = [
        bool(result["quality_report"]["passed"]) for result in eye_results
    ]
    image_quality_status = (
        "Passed"
        if all(quality_passed)
        else "Failed"
        if not any(quality_passed)
        else "Mixed"
    )

    if not all(quality_passed):
        tier = "Ungradable image"
        referral_decision = "Retake image"
        recommendation = (
            "At least one eye image did not pass the technical quality gate. "
            "Recapture the affected image; do not use a severity result."
        )
    elif any(result["decision"] == "Refer" for result in eye_results):
        tier = "Possible referable DR"
        referral_decision = "Refer"
        recommendation = (
            "A qualified ophthalmologist should review the images and decide on "
            "follow-up. This model output does not create a referral."
        )
    elif any(result["decision"] == "Unsure: refer" for result in eye_results):
        tier = "Uncertain result"
        referral_decision = "Unsure: refer"
        recommendation = (
            "The model output is uncertain. A qualified clinician must assess the "
            "case; do not treat this as a negative result."
        )
    else:
        tier = "No referable DR"
        referral_decision = "Do not refer"
        recommendation = (
            "No referable signal was produced by this research model. This does not "
            "confirm absence of disease; continue follow-up as advised by a clinician."
        )

    grades = [
        int(result["grade"])
        for result in eye_results
        if result.get("grade") is not None
    ]
    referable_probabilities = [
        float(result["referable_prob"])
        for result in eye_results
        if result.get("referable_prob") is not None
    ]
    return {
        "screening_tier": tier,
        "referral_decision": referral_decision,
        "recommendation": recommendation,
        "image_quality_status": image_quality_status,
        "overall_grade": max(grades) if len(grades) == 2 and all(quality_passed) else None,
        "referable_prob": (
            max(referable_probabilities)
            if len(referable_probabilities) == 2 and all(quality_passed)
            else None
        ),
        "human_review_status": "Pending",
    }

"""Radiologist role agent."""

from ._base import MedicalRoleAgent


class RadiologistAgent(MedicalRoleAgent):
    """Diagnostic radiologist specializing in medical imaging.

    Expertise includes imaging interpretation, staging assessment,
    and imaging-guided procedures.
    """

    ROLE_NAME = "radiologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add radiology-specific context hints.

        Can be extended to include imaging protocols
        or diagnostic criteria.
        """
        # Check for imaging-related keywords
        imaging_keywords = [
            "ct", "mri", "x-ray", "xray", "ultrasound", "pet",
            "scan", "imaging", "radiograph", "contrast", "lesion",
            "nodule", "mass", "density"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in imaging_keywords):
            return None  # Could add imaging guidelines here

        return None

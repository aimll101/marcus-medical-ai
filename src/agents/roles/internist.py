"""Internist role agent."""

from ._base import MedicalRoleAgent


class InternistAgent(MedicalRoleAgent):
    """Internist specializing in general internal medicine.

    Expertise includes comorbidity management, systemic health
    considerations, and supportive care.
    """

    ROLE_NAME = "internist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add internal medicine-specific context hints.

        Can be extended to include comorbidity guidelines
        or drug interaction information.
        """
        # Check for internal medicine-related keywords
        internal_keywords = [
            "comorbidity", "diabetes", "hypertension", "cardiac",
            "renal", "hepatic", "pulmonary", "chronic", "medication",
            "drug interaction", "organ function"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in internal_keywords):
            return None  # Could add internal medicine guidelines here

        return None

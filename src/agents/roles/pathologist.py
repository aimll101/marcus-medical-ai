"""Pathologist role agent."""

from ._base import MedicalRoleAgent


class PathologistAgent(MedicalRoleAgent):
    """Pathologist specializing in histological analysis.

    Expertise includes molecular profiling, biomarker interpretation,
    and tissue diagnosis.
    """

    ROLE_NAME = "pathologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add pathology-specific context hints.

        Can be extended to include diagnostic criteria
        or biomarker guidelines.
        """
        # Check for pathology-related keywords
        pathology_keywords = [
            "pathology", "histology", "biopsy", "cytology", "marker",
            "biomarker", "staining", "immunohistochemistry", "grade",
            "differentiation", "morphology", "specimen"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in pathology_keywords):
            return None  # Could add pathology guidelines here

        return None

"""Oncologist role agent."""

from ._base import MedicalRoleAgent


class OncologistAgent(MedicalRoleAgent):
    """Medical oncologist specializing in cancer treatment.

    Expertise includes chemotherapy protocols, targeted therapy,
    immunotherapy, and cancer staging assessment.
    """

    ROLE_NAME = "oncologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add oncology-specific context hints.

        Can be extended to include cancer-specific guidelines
        or treatment protocols.
        """
        # Check for cancer-related keywords
        cancer_keywords = [
            "cancer", "tumor", "malignant", "metastasis", "chemotherapy",
            "radiation", "oncology", "carcinoma", "lymphoma", "leukemia",
            "staging", "biopsy", "marker"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in cancer_keywords):
            return None  # Could add specific guidelines here

        return None

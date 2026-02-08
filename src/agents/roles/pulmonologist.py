"""Pulmonologist role agent."""

from ._base import MedicalRoleAgent


class PulmonologistAgent(MedicalRoleAgent):
    """Pulmonologist specializing in respiratory diseases.

    Expertise includes COPD, asthma, pneumonia, interstitial lung disease,
    pulmonary embolism, and critical care medicine.
    """

    ROLE_NAME = "pulmonologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add pulmonology-specific context hints."""
        pulm_keywords = [
            "lung", "pulmonary", "respiratory", "breathing", "dyspnea",
            "cough", "sputum", "wheezing", "asthma", "copd", "emphysema",
            "pneumonia", "bronchitis", "tuberculosis", "tb", "chest x-ray",
            "ct chest", "pulmonary embolism", "pe", "oxygen", "hypoxia",
            "ventilator", "intubation", "bronchoscopy", "pft", "spirometry"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in pulm_keywords):
            return None  # Could add GOLD/GINA guidelines here

        return None

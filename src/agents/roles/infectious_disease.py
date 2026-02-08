"""Infectious Disease Specialist role agent."""

from ._base import MedicalRoleAgent


class InfectiousDiseaseAgent(MedicalRoleAgent):
    """Infectious disease specialist in infections and antimicrobials.

    Expertise includes bacterial, viral, fungal, and parasitic infections,
    antimicrobial stewardship, and infection control.
    """

    ROLE_NAME = "infectious_disease"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add infectious disease-specific context hints."""
        id_keywords = [
            "infection", "bacterial", "viral", "fungal", "parasitic",
            "antibiotic", "antimicrobial", "fever", "sepsis", "bacteremia",
            "pneumonia", "uti", "urinary tract", "meningitis", "endocarditis",
            "osteomyelitis", "cellulitis", "abscess", "hiv", "aids",
            "hepatitis", "tuberculosis", "covid", "influenza", "mrsa",
            "culture", "sensitivity", "resistant", "immunocompromised"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in id_keywords):
            return None  # Could add IDSA guidelines here

        return None

"""Nephrologist role agent."""

from ._base import MedicalRoleAgent


class NephrologistAgent(MedicalRoleAgent):
    """Nephrologist specializing in kidney diseases.

    Expertise includes acute kidney injury, chronic kidney disease,
    glomerulonephritis, dialysis, and electrolyte disorders.
    """

    ROLE_NAME = "nephrologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add nephrology-specific context hints."""
        renal_keywords = [
            "kidney", "renal", "creatinine", "gfr", "dialysis", "hemodialysis",
            "uremia", "proteinuria", "hematuria", "oliguria", "anuria",
            "electrolyte", "potassium", "sodium", "hyperkalemia", "hyponatremia",
            "acidosis", "alkalosis", "nephritis", "nephrotic", "ckd", "aki",
            "acute kidney", "chronic kidney", "transplant"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in renal_keywords):
            return None  # Could add KDIGO guidelines here

        return None

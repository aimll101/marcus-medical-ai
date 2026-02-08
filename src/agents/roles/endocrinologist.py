"""Endocrinologist role agent."""

from ._base import MedicalRoleAgent


class EndocrinologistAgent(MedicalRoleAgent):
    """Endocrinologist specializing in metabolic and hormonal disorders.

    Expertise includes diabetes mellitus, thyroid disorders, adrenal diseases,
    pituitary disorders, and metabolic bone disease.
    """

    ROLE_NAME = "endocrinologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add endocrinology-specific context hints."""
        endo_keywords = [
            "diabetes", "glucose", "insulin", "hba1c", "hyperglycemia",
            "hypoglycemia", "thyroid", "tsh", "hypothyroid", "hyperthyroid",
            "goiter", "nodule", "adrenal", "cortisol", "cushing", "addison",
            "pituitary", "prolactin", "growth hormone", "testosterone",
            "estrogen", "osteoporosis", "calcium", "parathyroid", "vitamin d",
            "metabolic", "obesity", "lipid", "cholesterol"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in endo_keywords):
            return None  # Could add ADA/Endocrine Society guidelines here

        return None

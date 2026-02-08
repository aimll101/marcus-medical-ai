"""Surgeon role agent."""

from ._base import MedicalRoleAgent


class SurgeonAgent(MedicalRoleAgent):
    """Surgical specialist for surgical candidacy evaluation.

    Expertise includes resectability assessment, surgical approaches,
    and perioperative care planning.
    """

    ROLE_NAME = "surgeon"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add surgery-specific context hints.

        Can be extended to include surgical guidelines
        or perioperative protocols.
        """
        # Check for surgery-related keywords
        surgery_keywords = [
            "surgery", "surgical", "resection", "excision", "operation",
            "procedure", "laparoscopic", "laparotomy", "biopsy",
            "incision", "anastomosis", "perioperative"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in surgery_keywords):
            return None  # Could add surgical guidelines here

        return None

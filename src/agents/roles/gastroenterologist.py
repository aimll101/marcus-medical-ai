"""Gastroenterologist role agent."""

from ._base import MedicalRoleAgent


class GastroenterologistAgent(MedicalRoleAgent):
    """Gastroenterologist specializing in GI and liver diseases.

    Expertise includes GI bleeding, liver disease, inflammatory bowel disease,
    pancreatitis, and endoscopic procedures.
    """

    ROLE_NAME = "gastroenterologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add gastroenterology-specific context hints."""
        gi_keywords = [
            "stomach", "intestine", "bowel", "colon", "liver", "hepatic",
            "cirrhosis", "hepatitis", "jaundice", "bilirubin", "ascites",
            "gi bleed", "hematemesis", "melena", "diarrhea", "constipation",
            "nausea", "vomiting", "abdominal pain", "dysphagia", "gerd",
            "ulcer", "crohn", "colitis", "ibd", "pancreatitis", "endoscopy",
            "colonoscopy", "alt", "ast", "gallbladder", "biliary"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in gi_keywords):
            return None  # Could add ACG/AGA guidelines here

        return None

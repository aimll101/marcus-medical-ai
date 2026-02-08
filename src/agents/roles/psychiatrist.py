"""Psychiatrist role agent."""

from ._base import MedicalRoleAgent


class PsychiatristAgent(MedicalRoleAgent):
    """Psychiatrist specializing in mental health disorders.

    Expertise includes mood disorders, anxiety disorders, psychotic disorders,
    substance use disorders, and psychopharmacology.
    """

    ROLE_NAME = "psychiatrist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add psychiatry-specific context hints."""
        psych_keywords = [
            "depression", "anxiety", "bipolar", "schizophrenia", "psychosis",
            "suicide", "suicidal", "hallucination", "delusion", "mania",
            "panic", "phobia", "ptsd", "trauma", "ocd", "obsessive",
            "eating disorder", "anorexia", "bulimia", "addiction", "substance",
            "alcohol", "drug abuse", "antidepressant", "antipsychotic", "mood"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in psych_keywords):
            return None  # Could add DSM-5 criteria here

        return None

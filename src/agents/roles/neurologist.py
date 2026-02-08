"""Neurologist role agent."""

from ._base import MedicalRoleAgent


class NeurologistAgent(MedicalRoleAgent):
    """Neurologist specializing in neurological disorders.

    Expertise includes stroke, epilepsy, movement disorders, dementia,
    headache, neuromuscular diseases, and multiple sclerosis.
    """

    ROLE_NAME = "neurologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add neurology-specific context hints."""
        neuro_keywords = [
            "brain", "stroke", "seizure", "epilepsy", "headache", "migraine",
            "dementia", "alzheimer", "parkinson", "tremor", "weakness",
            "numbness", "tingling", "paralysis", "coma", "consciousness",
            "meningitis", "encephalitis", "neuropathy", "multiple sclerosis",
            "mri brain", "ct head", "lumbar puncture", "csf"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in neuro_keywords):
            return None  # Could add AAN guidelines here

        return None

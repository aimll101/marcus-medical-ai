"""Cardiologist role agent."""

from ._base import MedicalRoleAgent


class CardiologistAgent(MedicalRoleAgent):
    """Cardiologist specializing in cardiovascular diseases.

    Expertise includes heart failure, arrhythmias, coronary artery disease,
    valvular heart disease, and interventional cardiology.
    """

    ROLE_NAME = "cardiologist"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add cardiology-specific context hints."""
        cardiac_keywords = [
            "heart", "cardiac", "coronary", "arrhythmia", "atrial", "ventricular",
            "myocardial", "infarction", "angina", "hypertension", "blood pressure",
            "ecg", "ekg", "echocardiogram", "murmur", "valve", "palpitation",
            "chest pain", "dyspnea", "edema", "heart failure", "chf"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in cardiac_keywords):
            return None  # Could add ACC/AHA guidelines here

        return None

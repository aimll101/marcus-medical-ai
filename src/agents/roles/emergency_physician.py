"""Emergency Physician role agent."""

from ._base import MedicalRoleAgent


class EmergencyPhysicianAgent(MedicalRoleAgent):
    """Emergency physician specializing in acute care.

    Expertise includes trauma, resuscitation, acute presentations,
    critical care stabilization, and emergency procedures.
    """

    ROLE_NAME = "emergency_physician"

    def _get_specialty_context(self, question: str) -> str | None:
        """Add emergency medicine-specific context hints."""
        em_keywords = [
            "emergency", "acute", "trauma", "resuscitation", "cardiac arrest",
            "cpr", "acls", "atls", "shock", "hemorrhage", "overdose",
            "poisoning", "anaphylaxis", "sepsis", "altered mental status",
            "unconscious", "syncope", "chest pain", "shortness of breath",
            "abdominal pain", "fracture", "laceration", "burn", "drowning",
            "triage", "stabilization", "intubation"
        ]

        question_lower = question.lower()
        if any(kw in question_lower for kw in em_keywords):
            return None  # Could add ACEP guidelines here

        return None

"""Base class for medical role agents with YAML-based prompts."""

from typing import Optional

from ..base import LLMClient
from ..role_agent import RoleAgent, AgentOpinion
from ..prompt_loader import get_role_config, RoleConfig


class MedicalRoleAgent(RoleAgent):
    """Base class for medical specialist agents.

    Loads system prompts from prompts.yaml and provides hooks for
    role-specific customization.

    Subclasses should define ROLE_NAME class variable.
    """

    ROLE_NAME: str = ""  # Override in subclasses

    def __init__(self, llm_client: LLMClient):
        """Initialize the medical role agent.

        Args:
            llm_client: LLM client for API calls
        """
        if not self.ROLE_NAME:
            raise ValueError(
                f"{self.__class__.__name__} must define ROLE_NAME class variable"
            )

        config = self._load_role_config()
        super().__init__(
            name=config.name,
            specialty=config.specialty,
            system_prompt=config.system_prompt,
            llm_client=llm_client
        )
        self.description = config.description

    def _load_role_config(self) -> RoleConfig:
        """Load role configuration from YAML.

        Can be overridden for custom loading behavior.
        """
        return get_role_config(self.ROLE_NAME)

    def _get_specialty_context(self, question: str) -> Optional[str]:
        """Hook for role-specific context enhancement.

        Override in subclasses to add specialty-specific context
        before evaluation.

        Args:
            question: The medical question being evaluated

        Returns:
            Additional context string or None
        """
        return None

    def evaluate_case(
        self,
        question: str,
        options: dict[str, str],
        context: Optional[str] = None
    ) -> AgentOpinion:
        """Evaluate a medical case with optional specialty context.

        Extends parent method to include specialty-specific context.
        """
        # Get any specialty-specific context
        specialty_context = self._get_specialty_context(question)

        # Combine contexts if both exist
        combined_context = context
        if specialty_context:
            if combined_context:
                combined_context = f"{specialty_context}\n\n{combined_context}"
            else:
                combined_context = specialty_context

        return super().evaluate_case(question, options, combined_context)

    @classmethod
    def get_role_name(cls) -> str:
        """Get the role name for this agent class."""
        return cls.ROLE_NAME

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(role={self.name}, specialty={self.specialty})"

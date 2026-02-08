"""Medical role agents package with registry and factory pattern."""

from typing import Type

from ..base import LLMClient
from ..prompt_loader import list_available_roles
from ._base import MedicalRoleAgent

from .oncologist import OncologistAgent
from .radiologist import RadiologistAgent
from .surgeon import SurgeonAgent
from .pathologist import PathologistAgent
from .internist import InternistAgent
from .cardiologist import CardiologistAgent
from .neurologist import NeurologistAgent
from .psychiatrist import PsychiatristAgent
from .nephrologist import NephrologistAgent
from .pulmonologist import PulmonologistAgent
from .gastroenterologist import GastroenterologistAgent
from .endocrinologist import EndocrinologistAgent
from .emergency_physician import EmergencyPhysicianAgent
from .infectious_disease import InfectiousDiseaseAgent


# Role registry mapping role names to agent classes
_ROLE_REGISTRY: dict[str, Type[MedicalRoleAgent]] = {}


def register_role(cls: Type[MedicalRoleAgent]) -> Type[MedicalRoleAgent]:
    """Decorator to register a role agent class.

    Usage:
        @register_role
        class MyRoleAgent(MedicalRoleAgent):
            ROLE_NAME = "my_role"
    """
    if not cls.ROLE_NAME:
        raise ValueError(f"{cls.__name__} must define ROLE_NAME")
    _ROLE_REGISTRY[cls.ROLE_NAME] = cls
    return cls


# Register all built-in role agents
for agent_class in [
    OncologistAgent,
    RadiologistAgent,
    SurgeonAgent,
    PathologistAgent,
    InternistAgent,
    CardiologistAgent,
    NeurologistAgent,
    PsychiatristAgent,
    NephrologistAgent,
    PulmonologistAgent,
    GastroenterologistAgent,
    EndocrinologistAgent,
    EmergencyPhysicianAgent,
    InfectiousDiseaseAgent,
]:
    register_role(agent_class)


class RoleAgentFactory:
    """Factory for creating medical role agents.

    Uses the registry to instantiate appropriate agent classes
    based on role name.
    """

    @staticmethod
    def create(role_name: str, llm_client: LLMClient) -> MedicalRoleAgent:
        """Create a role agent instance.

        Args:
            role_name: Name of the role (e.g., 'oncologist')
            llm_client: LLM client for API calls

        Returns:
            Instantiated role agent

        Raises:
            KeyError: If role not found in registry
        """
        if role_name not in _ROLE_REGISTRY:
            available = ", ".join(_ROLE_REGISTRY.keys())
            raise KeyError(
                f"Role '{role_name}' not registered. Available roles: {available}"
            )

        agent_class = _ROLE_REGISTRY[role_name]
        return agent_class(llm_client)

    @staticmethod
    def list_roles() -> list[str]:
        """List all registered role names."""
        return list(_ROLE_REGISTRY.keys())

    @staticmethod
    def get_agent_class(role_name: str) -> Type[MedicalRoleAgent]:
        """Get the agent class for a role name."""
        if role_name not in _ROLE_REGISTRY:
            raise KeyError(f"Role '{role_name}' not registered")
        return _ROLE_REGISTRY[role_name]


def get_registered_roles() -> list[str]:
    """Get list of all registered role names."""
    return RoleAgentFactory.list_roles()


def create_role_agent(role_name: str, llm_client: LLMClient) -> MedicalRoleAgent:
    """Convenience function to create a role agent."""
    return RoleAgentFactory.create(role_name, llm_client)


# Public exports
__all__ = [
    # Base class
    "MedicalRoleAgent",
    # Individual agents
    "OncologistAgent",
    "RadiologistAgent",
    "SurgeonAgent",
    "PathologistAgent",
    "InternistAgent",
    "CardiologistAgent",
    "NeurologistAgent",
    "PsychiatristAgent",
    "NephrologistAgent",
    "PulmonologistAgent",
    "GastroenterologistAgent",
    "EndocrinologistAgent",
    "EmergencyPhysicianAgent",
    "InfectiousDiseaseAgent",
    # Factory and registry
    "RoleAgentFactory",
    "register_role",
    "get_registered_roles",
    "create_role_agent",
]

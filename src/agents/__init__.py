"""Multi-agent MDT system components."""

from .base import BaseAgent, LLMClient
from .role_agent import AgentOpinion
from .mdt_leader import MDTLeader
from .consensus import ConsensusMatrix, calculate_icc
from .mdt_system import MDTSystem, SingleAgentSystem
from .prompt_loader import PromptLoader, get_role_config, list_available_roles

# Role agents (factory-based)
from .roles import (
    MedicalRoleAgent,
    RoleAgentFactory,
    OncologistAgent,
    RadiologistAgent,
    SurgeonAgent,
    PathologistAgent,
    InternistAgent,
    register_role,
    get_registered_roles,
    create_role_agent,
)

__all__ = [
    # Base components
    "BaseAgent",
    "LLMClient",
    "AgentOpinion",
    # Role agents
    "MedicalRoleAgent",
    "RoleAgentFactory",
    "OncologistAgent",
    "RadiologistAgent",
    "SurgeonAgent",
    "PathologistAgent",
    "InternistAgent",
    "register_role",
    "get_registered_roles",
    "create_role_agent",
    # Prompt management
    "PromptLoader",
    "get_role_config",
    "list_available_roles",
    # MDT components
    "MDTLeader",
    "ConsensusMatrix",
    "calculate_icc",
    "MDTSystem",
    "SingleAgentSystem",
]

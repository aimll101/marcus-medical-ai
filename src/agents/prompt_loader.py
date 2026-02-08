"""YAML-based prompt loader for medical role agents."""

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import yaml


@dataclass
class RoleConfig:
    """Configuration for a medical role."""
    name: str
    specialty: str
    description: str
    system_prompt: str


class PromptLoader:
    """Loads and manages role prompts from YAML configuration."""

    _instance: Optional["PromptLoader"] = None
    _prompts_file = "prompts.yaml"

    def __new__(cls):
        """Singleton pattern for caching."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._config: dict = {}
        self._templates: dict = {}
        self._load_config()

    def _get_prompts_path(self) -> str:
        """Get the path to prompts.yaml."""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(current_dir, self._prompts_file)

    def _load_config(self):
        """Load YAML configuration."""
        prompts_path = self._get_prompts_path()

        if not os.path.exists(prompts_path):
            raise FileNotFoundError(f"Prompts file not found: {prompts_path}")

        with open(prompts_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f)

        # Extract templates
        self._templates = self._config.get("_templates", {})

    def _render_template(self, text: str) -> str:
        """Render template variables in text.

        Supports {{ template_name }} syntax for template inclusion.
        """
        if not text:
            return text

        # Find all {{ template_name }} patterns
        pattern = r"\{\{\s*(\w+)\s*\}\}"

        def replace_template(match):
            template_name = match.group(1)
            template_content = self._templates.get(template_name, "")
            # Recursively render nested templates
            return self._render_template(template_content)

        return re.sub(pattern, replace_template, text)

    @lru_cache(maxsize=32)
    def get_role(self, name: str) -> RoleConfig:
        """Get configuration for a specific role.

        Args:
            name: Role name (e.g., 'oncologist', 'radiologist')

        Returns:
            RoleConfig with rendered system prompt

        Raises:
            KeyError: If role not found
        """
        roles = self._config.get("roles", {})

        if name not in roles:
            available = ", ".join(roles.keys())
            raise KeyError(f"Role '{name}' not found. Available roles: {available}")

        role_data = roles[name]

        # Render template variables in system prompt
        system_prompt = self._render_template(role_data.get("system_prompt", ""))

        return RoleConfig(
            name=role_data.get("name", name),
            specialty=role_data.get("specialty", ""),
            description=role_data.get("description", ""),
            system_prompt=system_prompt.strip()
        )

    def list_roles(self) -> list[str]:
        """List all available role names."""
        return list(self._config.get("roles", {}).keys())

    def reload(self):
        """Reload configuration from file (clears cache)."""
        self.get_role.cache_clear()
        self._load_config()

    @classmethod
    def reset(cls):
        """Reset singleton instance (useful for testing)."""
        cls._instance = None


# Module-level convenience functions
def get_prompt_loader() -> PromptLoader:
    """Get the singleton PromptLoader instance."""
    return PromptLoader()


def get_role_config(name: str) -> RoleConfig:
    """Get configuration for a specific role."""
    return get_prompt_loader().get_role(name)


def list_available_roles() -> list[str]:
    """List all available role names."""
    return get_prompt_loader().list_roles()

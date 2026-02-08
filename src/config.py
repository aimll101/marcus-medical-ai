"""Configuration for the Multi-Agent MDT Consensus System."""

from dataclasses import dataclass, field
from enum import Enum
import os


class LLMProvider(Enum):
    """LLM provider options."""
    OPENROUTER = "openrouter"  # Multi-model via OpenRouter
    QWEN = "qwen"              # Single model (Qwen)


@dataclass
class LLMConfig:
    """LLM configuration."""
    provider: LLMProvider = LLMProvider.OPENROUTER
    model: str = "anthropic/claude-sonnet-4.5"
    api_base: str = "https://openrouter.ai/api/v1"
    api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    temperature: float = 0.7  # Higher temperature for diverse responses
    max_tokens: int = 4096
    timeout: int = 120

    @classmethod
    def openrouter(cls) -> "LLMConfig":
        """Create OpenRouter config (multi-model)."""
        return cls(
            provider=LLMProvider.OPENROUTER,
            model="openai/gpt-5.2",
            api_base="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY", "")
        )

    @classmethod
    def qwen(cls) -> "LLMConfig":
        """Create Qwen config (single model, different prompts)."""
        return cls(
            provider=LLMProvider.QWEN,
            model=os.getenv("MODEL_NAME", "Qwen3-32B"),
            api_base=os.getenv("BASE_URL", "https://qwen3.yoo.la/v1"),
            api_key=os.getenv("QWEN_API_KEY", "")
        )


# Different models for different medical roles (OpenRouter only)
# Using Gemini 2.5 Flash for all roles (Dec 2025) - $0.30/M input, $2.50/M output
ROLE_MODELS = {
    # Core specialists
    "oncologist": "google/gemini-2.5-flash",
    "radiologist": "google/gemini-2.5-flash",
    "surgeon": "google/gemini-2.5-flash",
    "pathologist": "google/gemini-2.5-flash",
    "internist": "google/gemini-2.5-flash",
    # Extended specialists
    "cardiologist": "google/gemini-2.5-flash",
    "neurologist": "google/gemini-2.5-flash",
    "psychiatrist": "google/gemini-2.5-flash",
    "nephrologist": "google/gemini-2.5-flash",
    "pulmonologist": "google/gemini-2.5-flash",
    "gastroenterologist": "google/gemini-2.5-flash",
    "endocrinologist": "google/gemini-2.5-flash",
    "emergency_physician": "google/gemini-2.5-flash",
    "infectious_disease": "google/gemini-2.5-flash",
    # Coordinator
    "mdt_leader": "google/gemini-2.5-flash",
}


@dataclass
class RAGConfig:
    """RAG (Retrieval-Augmented Generation) configuration using Qdrant."""
    enabled: bool = True
    index_path: str = "data/knowledge/qdrant_storage"
    top_k: int = 5
    max_context_tokens: int = 2000
    include_source: bool = True
    role_specific_retrieval: bool = True
    min_score: float = 0.3
    use_gpu: bool = False
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    mode: str = "memory"  # "memory" (default), "local", or "remote"


class DecisionMode:
    """Decision mode for final answer selection."""
    LEADER = "leader"           # Leader interprets all reasoning (current)
    SCORE_BASED = "score"       # Use aggregated weighted scores (simpler, more reliable)
    MAJORITY_VOTE = "vote"      # Simple majority voting
    HYBRID = "hybrid"           # Score-based when ICC high, leader when ICC low


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    sample_size: int = 50
    min_agents: int = 3
    max_agents: int = 5
    max_rounds: int = 3
    icc_threshold: float = 0.75
    output_dir: str = "results"
    use_rag: bool = True  # Enabled by default (uses Qdrant)
    rag_config: RAGConfig = field(default_factory=RAGConfig)
    decision_mode: str = DecisionMode.SCORE_BASED  # Changed default to score-based
    hybrid_icc_threshold: float = 0.6  # For hybrid mode: use scores if ICC >= this


# Data directories
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))  # marcus-medical-ai/
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
KNOWLEDGE_DIR = os.path.join(DATA_DIR, "knowledge")
VALIDATION_DIR = os.path.join(DATA_DIR, "validation")

# Validation dataset paths (for testing/evaluation)
DATASET_PATHS = {
    "medqa": os.path.join(VALIDATION_DIR, "medqa/US/test.jsonl"),
    "pubmedqa": os.path.join(VALIDATION_DIR, "pubmedqa"),
    "ddxplus": os.path.join(VALIDATION_DIR, "ddxplus"),
    "symcat": os.path.join(VALIDATION_DIR, "symcat/symcat_style_dataset.jsonl"),
    "medbullets": os.path.join(VALIDATION_DIR, "medbullets/medbullets_op4.json"),
}

# Knowledge base paths (for RAG)
KNOWLEDGE_PATHS = {
    "textbooks": os.path.join(KNOWLEDGE_DIR, "textbooks"),
    "qdrant_storage": os.path.join(KNOWLEDGE_DIR, "qdrant_storage"),
}

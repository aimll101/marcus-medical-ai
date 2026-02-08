"""Usage tracking for LLM API calls."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import json


# Approximate costs per 1M tokens (OpenRouter pricing, Dec 2025)
MODEL_COSTS = {
    # Anthropic (latest)
    "anthropic/claude-sonnet-4": {"input": 3.0, "output": 15.0},
    "anthropic/claude-sonnet-4.5": {"input": 3.0, "output": 15.0},
    "anthropic/claude-3.5-sonnet": {"input": 3.0, "output": 15.0},
    "anthropic/claude-3-haiku": {"input": 0.25, "output": 1.25},
    # OpenAI
    "openai/gpt-5": {"input": 5.0, "output": 15.0},
    "openai/gpt-4o": {"input": 2.5, "output": 10.0},
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.6},
    "openai/gpt-4-turbo": {"input": 10.0, "output": 30.0},
    # Google (latest)
    "google/gemini-2.5-flash": {"input": 0.15, "output": 0.6},
    "google/gemini-2.5-pro": {"input": 1.25, "output": 5.0},
    "google/gemini-2.0-flash-001": {"input": 0.1, "output": 0.4},
    # Default fallback
    "default": {"input": 1.0, "output": 3.0},
}


@dataclass
class APICallRecord:
    """Record of a single API call."""
    timestamp: str
    model: str
    role: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    success: bool
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "model": self.model,
            "role": self.role,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "success": self.success,
            "error": self.error,
        }


@dataclass
class ModelUsage:
    """Usage statistics for a single model."""
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    errors: int = 0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.calls if self.calls > 0 else 0.0

    @property
    def estimated_cost(self) -> float:
        """Estimate cost in USD."""
        costs = MODEL_COSTS.get(self.model, MODEL_COSTS["default"])
        input_cost = (self.input_tokens / 1_000_000) * costs["input"]
        output_cost = (self.output_tokens / 1_000_000) * costs["output"]
        return input_cost + output_cost

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "errors": self.errors,
            "estimated_cost_usd": round(self.estimated_cost, 4),
        }


class UsageTracker:
    """Tracks API usage across all models and roles."""

    def __init__(self):
        self.call_records: list[APICallRecord] = []
        self.model_usage: dict[str, ModelUsage] = {}
        self.role_usage: dict[str, ModelUsage] = {}
        self.start_time = datetime.now()

    def record_call(
        self,
        model: str,
        role: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        success: bool = True,
        error: Optional[str] = None
    ):
        """Record an API call."""
        total_tokens = input_tokens + output_tokens

        # Create call record
        record = APICallRecord(
            timestamp=datetime.now().isoformat(),
            model=model,
            role=role,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            success=success,
            error=error
        )
        self.call_records.append(record)

        # Update model usage
        if model not in self.model_usage:
            self.model_usage[model] = ModelUsage(model=model)

        mu = self.model_usage[model]
        mu.calls += 1
        mu.input_tokens += input_tokens
        mu.output_tokens += output_tokens
        mu.total_tokens += total_tokens
        mu.total_latency_ms += latency_ms
        if not success:
            mu.errors += 1

        # Update role usage
        if role not in self.role_usage:
            self.role_usage[role] = ModelUsage(model=role)

        ru = self.role_usage[role]
        ru.calls += 1
        ru.input_tokens += input_tokens
        ru.output_tokens += output_tokens
        ru.total_tokens += total_tokens
        ru.total_latency_ms += latency_ms
        if not success:
            ru.errors += 1

    @property
    def total_calls(self) -> int:
        return len(self.call_records)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.call_records)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.call_records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.call_records)

    @property
    def total_cost(self) -> float:
        return sum(mu.estimated_cost for mu in self.model_usage.values())

    @property
    def total_errors(self) -> int:
        return sum(1 for r in self.call_records if not r.success)

    def get_summary(self) -> dict:
        """Get usage summary."""
        elapsed = (datetime.now() - self.start_time).total_seconds()

        return {
            "elapsed_seconds": round(elapsed, 2),
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_errors": self.total_errors,
            "estimated_total_cost_usd": round(self.total_cost, 4),
            "by_model": {
                model: usage.to_dict()
                for model, usage in self.model_usage.items()
            },
            "by_role": {
                role: usage.to_dict()
                for role, usage in self.role_usage.items()
            },
        }

    def print_summary(self):
        """Print formatted usage summary."""
        summary = self.get_summary()

        print("\n" + "=" * 70)
        print("API USAGE SUMMARY")
        print("=" * 70)

        print(f"\nDuration: {summary['elapsed_seconds']:.1f}s")
        print(f"Total API Calls: {summary['total_calls']}")
        print(f"Total Tokens: {summary['total_tokens']:,}")
        print(f"  - Input: {summary['total_input_tokens']:,}")
        print(f"  - Output: {summary['total_output_tokens']:,}")
        print(f"Errors: {summary['total_errors']}")
        print(f"Estimated Cost: ${summary['estimated_total_cost_usd']:.4f}")

        if self.model_usage:
            print("\n--- By Model ---")
            print(f"{'Model':<40} {'Calls':>6} {'Tokens':>10} {'Cost':>10}")
            print("-" * 70)
            for model, usage in sorted(self.model_usage.items()):
                print(f"{model:<40} {usage.calls:>6} {usage.total_tokens:>10,} ${usage.estimated_cost:>9.4f}")

        if self.role_usage:
            print("\n--- By Role ---")
            print(f"{'Role':<20} {'Calls':>6} {'Tokens':>10} {'Avg Latency':>12}")
            print("-" * 50)
            for role, usage in sorted(self.role_usage.items()):
                print(f"{role:<20} {usage.calls:>6} {usage.total_tokens:>10,} {usage.avg_latency_ms:>10.0f}ms")

        print("=" * 70)

    def save_to_file(self, filepath: str):
        """Save usage data to JSON file."""
        data = {
            "summary": self.get_summary(),
            "call_records": [r.to_dict() for r in self.call_records],
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def reset(self):
        """Reset all tracking data."""
        self.call_records = []
        self.model_usage = {}
        self.role_usage = {}
        self.start_time = datetime.now()


# Global tracker instance
_global_tracker: Optional[UsageTracker] = None


def get_tracker() -> UsageTracker:
    """Get the global usage tracker instance."""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = UsageTracker()
    return _global_tracker


def reset_tracker():
    """Reset the global tracker."""
    global _global_tracker
    _global_tracker = UsageTracker()

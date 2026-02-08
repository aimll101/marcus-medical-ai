"""Base agent and LLM client."""

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import httpx

from ..utils.usage_tracker import get_tracker


@dataclass
class LLMResponse:
    """Response from LLM."""
    content: str
    raw_response: dict


class LLMClient:
    """OpenAI-compatible LLM client."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str = "qwen3-32b",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout: int = 120,
        role: str = "default"
    ):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.role = role  # For usage tracking

    def chat(
        self,
        messages: list[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 5
    ) -> LLMResponse:
        """Send chat completion request with retry logic.

        Args:
            messages: List of message dicts with role and content
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            max_retries: Maximum number of retries for rate limits

        Returns:
            LLMResponse object
        """
        url = f"{self.api_base}/chat/completions"

        # Build headers - only add Authorization if API key is provided
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature or self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }

        tracker = get_tracker()
        last_error = None
        start_time = time.time()

        for attempt in range(max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, json=payload, headers=headers)
                    response.raise_for_status()
                    data = response.json()

                # Calculate latency
                latency_ms = (time.time() - start_time) * 1000

                # Extract token usage from response
                usage = data.get("usage", {})
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)

                # Track usage
                tracker.record_call(
                    model=self.model,
                    role=self.role,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    success=True
                )

                content = data["choices"][0]["message"]["content"]
                return LLMResponse(content=content, raw_response=data)

            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code == 429:
                    # Rate limited - exponential backoff
                    wait_time = (2 ** attempt) + 1
                    print(f"  Rate limited, waiting {wait_time}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                elif e.response.status_code >= 500:
                    # Server error - retry with backoff
                    wait_time = (2 ** attempt) + 1
                    print(f"  Server error, retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    # Track failed call
                    latency_ms = (time.time() - start_time) * 1000
                    tracker.record_call(
                        model=self.model,
                        role=self.role,
                        input_tokens=0,
                        output_tokens=0,
                        latency_ms=latency_ms,
                        success=False,
                        error=str(e)
                    )
                    raise

            except httpx.TimeoutException as e:
                last_error = e
                wait_time = 2 ** attempt
                print(f"  Timeout, retrying in {wait_time}s...")
                time.sleep(wait_time)

            except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError) as e:
                # Connection dropped or network error - retry with backoff
                last_error = e
                wait_time = (2 ** attempt) + 1
                print(f"  Connection error: {type(e).__name__}, retrying in {wait_time}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)

        # All retries exhausted - track as failed
        latency_ms = (time.time() - start_time) * 1000
        tracker.record_call(
            model=self.model,
            role=self.role,
            input_tokens=0,
            output_tokens=0,
            latency_ms=latency_ms,
            success=False,
            error=str(last_error)
        )
        raise last_error


class BaseAgent(ABC):
    """Base class for all agents."""

    def __init__(self, name: str, llm_client: LLMClient):
        self.name = name
        self.llm_client = llm_client
        self.conversation_history = []

    def reset(self):
        """Reset conversation history."""
        self.conversation_history = []

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this agent."""
        pass

    def chat(self, user_message: str) -> str:
        """Send a message and get response.

        Args:
            user_message: User message content

        Returns:
            Assistant response content
        """
        messages = [{"role": "system", "content": self.get_system_prompt()}]
        messages.extend(self.conversation_history)
        messages.append({"role": "user", "content": user_message})

        response = self.llm_client.chat(messages)

        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": response.content})

        return response.content

    def parse_json_response(self, response: str) -> dict:
        """Parse JSON from LLM response.

        Args:
            response: LLM response text

        Returns:
            Parsed JSON dict
        """
        # Try to find JSON in the response
        json_match = re.search(r'\{[^{}]*\}|\[[^\[\]]*\]', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # Try parsing the whole response
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            return {"raw_response": response}

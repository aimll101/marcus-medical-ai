"""Role-specific medical agent."""

import json
import re
from dataclasses import dataclass
from typing import Optional

from .base import BaseAgent, LLMClient


@dataclass
class AgentOpinion:
    """Agent's opinion on treatment options."""
    role: str
    scores: dict[str, float]
    reasoning: dict[str, str]
    evidence_strength: dict[str, str]
    selected_option: str
    confidence: float


class RoleAgent(BaseAgent):
    """Medical specialist role agent."""

    def __init__(
        self,
        name: str,
        specialty: str,
        system_prompt: str,
        llm_client: LLMClient
    ):
        super().__init__(name, llm_client)
        self.specialty = specialty
        self._system_prompt = system_prompt

    def get_system_prompt(self) -> str:
        return self._system_prompt

    def evaluate_case(
        self,
        question: str,
        options: dict[str, str],
        context: Optional[str] = None
    ) -> AgentOpinion:
        """Evaluate a medical case and provide opinion.

        Args:
            question: Medical question
            options: Dict of option letter -> option text
            context: Optional additional context (e.g., RAG knowledge or leader summary)

        Returns:
            AgentOpinion with scores and reasoning
        """
        options_text = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))

        # Build context section
        context_section = ""
        if context:
            # Check if this looks like RAG context (has source citations)
            if "[" in context and "]" in context:
                context_section = f"""Relevant Medical Knowledge:
{context}

Use the above reference material to inform your assessment. Cite sources when applicable.

"""
            else:
                context_section = f"""Context from MDT discussion:
{context}

"""

        prompt = f"""As a {self.specialty}, evaluate the following medical question and provide your assessment.

{context_section}Question:
{question}

Options:
{options_text}

Provide your response in the following JSON format:
{{
    "scores": {{
        "A": <score 0-1>,
        "B": <score 0-1>,
        ...
    }},
    "reasoning": {{
        "A": "<brief reasoning for this option>",
        "B": "<brief reasoning for this option>",
        ...
    }},
    "evidence_strength": {{
        "A": "<high/medium/low>",
        "B": "<high/medium/low>",
        ...
    }},
    "selected_option": "<letter of best option>",
    "confidence": <0-1>
}}

Focus on your specialty perspective. Be concise but thorough."""

        response = self.chat(prompt)
        return self._parse_opinion(response, options)

    def _parse_opinion(
        self,
        response: str,
        options: dict[str, str]
    ) -> AgentOpinion:
        """Parse LLM response into AgentOpinion."""
        # Try to extract JSON
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return AgentOpinion(
                    role=self.name,
                    scores=data.get("scores", {}),
                    reasoning=data.get("reasoning", {}),
                    evidence_strength=data.get("evidence_strength", {}),
                    selected_option=data.get("selected_option", ""),
                    confidence=data.get("confidence", 0.5)
                )
            except json.JSONDecodeError:
                pass

        # Fallback: try to extract answer from text
        selected = ""
        for opt in options.keys():
            if f"answer is {opt}" in response.lower() or f"select {opt}" in response.lower():
                selected = opt
                break

        # Create default scores
        scores = {opt: 0.25 for opt in options.keys()}
        if selected:
            scores[selected] = 0.8

        return AgentOpinion(
            role=self.name,
            scores=scores,
            reasoning={opt: "Unable to parse detailed reasoning" for opt in options.keys()},
            evidence_strength={opt: "medium" for opt in options.keys()},
            selected_option=selected,
            confidence=0.5
        )

    def update_opinion(
        self,
        question: str,
        options: dict[str, str],
        previous_opinion: AgentOpinion,
        leader_summary: str
    ) -> AgentOpinion:
        """Update opinion based on MDT discussion.

        Args:
            question: Original medical question
            options: Dict of option letter -> option text
            previous_opinion: Agent's previous opinion
            leader_summary: Summary from MDT leader

        Returns:
            Updated AgentOpinion
        """
        options_text = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))

        prompt = f"""Based on the MDT discussion, reconsider your assessment.

Question:
{question}

Options:
{options_text}

Your previous assessment:
- Selected option: {previous_opinion.selected_option}
- Scores: {json.dumps(previous_opinion.scores)}

MDT Leader Summary:
{leader_summary}

After considering the team's perspectives, provide your updated assessment in JSON format:
{{
    "scores": {{...}},
    "reasoning": {{...}},
    "evidence_strength": {{...}},
    "selected_option": "<letter>",
    "confidence": <0-1>,
    "changed": <true/false>,
    "change_reason": "<if changed, why>"
}}"""

        response = self.chat(prompt)
        return self._parse_opinion(response, options)

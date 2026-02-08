"""MDT Leader agent for coordinating multi-agent consultation."""

import json
import re
from typing import Optional

from .base import BaseAgent, LLMClient
from .consensus import ConsensusMatrix


class MDTLeader(BaseAgent):
    """MDT Leader agent that coordinates the consultation process."""

    def __init__(self, llm_client: LLMClient):
        super().__init__("MDT_Leader", llm_client)

    def get_system_prompt(self) -> str:
        return """You are the MDT (Multidisciplinary Team) Leader coordinating a medical consultation.

Your responsibilities:
1. Assess case complexity and recruit appropriate specialists
2. Facilitate structured discussion among team members
3. Summarize points of agreement and disagreement
4. Guide the team toward consensus
5. Make final recommendations based on team input

You should be objective, synthesize diverse perspectives, and ensure all relevant viewpoints are considered."""

    # All available specialist roles
    AVAILABLE_ROLES = [
        "oncologist",        # Cancer treatment
        "radiologist",       # Medical imaging
        "surgeon",           # Surgical considerations
        "pathologist",       # Histological analysis
        "internist",         # General internal medicine
        "cardiologist",      # Cardiovascular disease
        "neurologist",       # Neurological disorders
        "psychiatrist",      # Mental health
        "nephrologist",      # Kidney disease
        "pulmonologist",     # Respiratory disease
        "gastroenterologist", # GI and liver disease
        "endocrinologist",   # Metabolic/hormonal disorders
        "emergency_physician", # Acute care
        "infectious_disease", # Infections
    ]

    def assess_complexity(self, question: str, options: dict[str, str]) -> dict:
        """Assess case complexity to determine team composition.

        Args:
            question: Medical question
            options: Answer options

        Returns:
            Dict with complexity assessment and recommended roles
        """
        options_text = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
        roles_list = ", ".join(self.AVAILABLE_ROLES)

        prompt = f"""Assess the complexity of this medical case and recommend the MDT team composition.

Question:
{question}

Options:
{options_text}

Provide your assessment in JSON format:
{{
    "complexity": "<low/medium/high>",
    "primary_domain": "<main medical domain>",
    "recommended_roles": ["role1", "role2", ...],
    "key_considerations": ["consideration1", "consideration2", ...]
}}

Available specialist roles: {roles_list}

Select 3-5 roles MOST RELEVANT to this specific case. Consider:
- What medical domain does this question primarily address?
- Which specialists would typically be consulted for this type of case?
- Which specialties have expertise directly relevant to the answer options?

For example:
- Cardiac question → cardiologist, internist, maybe emergency_physician
- Cancer staging → oncologist, pathologist, radiologist
- Psychiatric symptoms → psychiatrist, neurologist, internist
- Kidney function → nephrologist, internist
- Infection management → infectious_disease, internist"""

        response = self.chat(prompt)
        return self._parse_assessment(response)

    def _parse_assessment(self, response: str) -> dict:
        """Parse complexity assessment response."""
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                result = json.loads(json_match.group())
                # Validate that recommended roles are in available roles
                if "recommended_roles" in result:
                    result["recommended_roles"] = [
                        role for role in result["recommended_roles"]
                        if role in self.AVAILABLE_ROLES
                    ]
                    # Ensure at least 3 roles
                    if len(result["recommended_roles"]) < 3:
                        result["recommended_roles"].extend(
                            ["internist", "pathologist", "surgeon"]
                        )
                        result["recommended_roles"] = list(
                            dict.fromkeys(result["recommended_roles"])
                        )[:5]
                return result
            except json.JSONDecodeError:
                pass

        # Default assessment - general medicine team
        return {
            "complexity": "medium",
            "primary_domain": "general medicine",
            "recommended_roles": ["internist", "pathologist", "surgeon"],
            "key_considerations": []
        }

    def summarize_round(
        self,
        question: str,
        options: dict[str, str],
        matrix: ConsensusMatrix,
        round_number: int
    ) -> str:
        """Summarize a discussion round and guide next steps.

        Args:
            question: Original medical question
            options: Answer options
            matrix: Current consensus matrix
            round_number: Current round number

        Returns:
            Summary text for agents
        """
        scores = matrix.get_aggregated_scores()
        scores_text = "\n".join(f"  {opt}: {score:.2f}" for opt, score in sorted(scores.items()))

        # Get individual agent selections
        agent_selections = {}
        for role in matrix.roles:
            best_score = 0
            best_opt = ""
            for opt in matrix.options:
                cell = matrix.cells.get((role, opt))
                if cell and cell.score > best_score:
                    best_score = cell.score
                    best_opt = opt
            agent_selections[role] = best_opt

        selections_text = "\n".join(f"  {role}: {opt}" for role, opt in agent_selections.items())

        prompt = f"""Summarize Round {round_number} of the MDT discussion.

Question:
{question}

Current aggregated scores:
{scores_text}

Individual agent selections:
{selections_text}

ICC (agreement level): {f'{matrix.icc_score:.3f}' if matrix.icc_score else 'N/A'}

Provide a summary that:
1. Highlights points of agreement
2. Identifies key disagreements
3. Suggests focus areas for the next round
4. Asks guiding questions to resolve disagreements

Be concise but comprehensive."""

        return self.chat(prompt)

    def make_final_decision(
        self,
        question: str,
        options: dict[str, str],
        matrix: ConsensusMatrix
    ) -> dict:
        """Make final decision based on all specialist reasoning.

        The leader evaluates all specialist opinions and their reasoning
        to make the final decision, rather than relying on aggregated scores.

        Args:
            question: Original medical question
            options: Answer options
            matrix: Final consensus matrix with all specialist opinions

        Returns:
            Dict with final decision and rationale
        """
        options_text = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))

        # Build comprehensive summary of ALL specialist reasoning for ALL options
        specialist_opinions = []
        for role in matrix.roles:
            role_opinion = {
                "specialist": role,
                "reasoning_by_option": {},
                "selected_option": None,
                "highest_score": 0
            }

            for opt in matrix.options:
                cell = matrix.cells.get((role, opt))
                if cell:
                    role_opinion["reasoning_by_option"][opt] = {
                        "reasoning": cell.reasoning,
                        "evidence_strength": cell.evidence_strength,
                        "score": cell.score
                    }
                    if cell.score > role_opinion["highest_score"]:
                        role_opinion["highest_score"] = cell.score
                        role_opinion["selected_option"] = opt

            specialist_opinions.append(role_opinion)

        # Format specialist opinions for the leader
        specialist_summary = []
        for opinion in specialist_opinions:
            specialist_text = f"\n### {opinion['specialist'].upper()}\n"
            specialist_text += f"Selected: Option {opinion['selected_option']}\n"

            for opt, details in opinion["reasoning_by_option"].items():
                if details["reasoning"]:
                    specialist_text += f"\nOption {opt} analysis:\n"
                    specialist_text += f"  - Evidence: {details['evidence_strength']}\n"
                    specialist_text += f"  - Reasoning: {details['reasoning']}\n"

            specialist_summary.append(specialist_text)

        prompt = f"""As the MDT Leader, make the final decision based on all specialist opinions.

Your role is to:
1. Carefully review each specialist's reasoning for all options
2. Consider the relevance and expertise of each specialist for this case
3. Weigh the quality and strength of their arguments
4. Choose the most appropriate option based on the collective medical reasoning

Question:
{question}

Options:
{options_text}

=== SPECIALIST OPINIONS ===
{"".join(specialist_summary)}
=== END OF SPECIALIST OPINIONS ===

Based on your analysis of all specialist reasoning:
- Which specialist's opinion is most relevant to this case?
- Which arguments are most compelling medically?
- Are there any critical considerations that some specialists may have missed?

Provide your final decision in JSON format:
{{
    "selected_option": "<letter>",
    "confidence": <0-1>,
    "rationale": "<your reasoning for the decision, referencing key specialist arguments>",
    "most_relevant_specialist": "<which specialist's opinion was most valuable>",
    "key_supporting_arguments": ["<main arguments that supported this decision>"],
    "dissenting_views": ["<any notable disagreements or alternative considerations>"]
}}"""

        response = self.chat(prompt)

        # Parse response
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                result = json.loads(json_match.group())
                # Ensure selected_option is valid
                if result.get("selected_option") in options:
                    return result
            except json.JSONDecodeError:
                pass

        # Fallback: use most common selection among specialists
        option_votes = {}
        for opinion in specialist_opinions:
            opt = opinion["selected_option"]
            if opt:
                option_votes[opt] = option_votes.get(opt, 0) + 1

        fallback_option = max(option_votes, key=option_votes.get) if option_votes else list(options.keys())[0]

        return {
            "selected_option": fallback_option,
            "confidence": 0.5,
            "rationale": "Based on majority specialist selection",
            "most_relevant_specialist": matrix.roles[0] if matrix.roles else "unknown",
            "key_supporting_arguments": [],
            "dissenting_views": []
        }

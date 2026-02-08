"""Main MDT System orchestrating multi-agent consultation."""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

from ..config import ROLE_MODELS, LLMConfig, ExperimentConfig, LLMProvider, DecisionMode
from ..data.loaders import DataSample
from .base import LLMClient
from .role_agent import AgentOpinion
from .mdt_leader import MDTLeader
from .consensus import ConsensusMatrix, interpret_icc
from .roles import RoleAgentFactory, MedicalRoleAgent, get_registered_roles

# Try to import RAG components
try:
    from ..knowledge.retriever import KnowledgeRetriever, create_retriever
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


@dataclass
class MDTResult:
    """Result of MDT consultation."""
    question_id: str
    selected_option: str
    correct_option: str
    is_correct: bool
    confidence: float
    icc_scores: list[float]
    num_rounds: int
    consensus_level: str
    agent_opinions: list[dict]
    final_matrix: dict
    leader_decision: Optional[dict] = None  # Leader's decision summary when using --decision leader


class MDTSystem:
    """Multi-agent MDT consultation system."""

    def __init__(
        self,
        llm_config: LLMConfig,
        experiment_config: ExperimentConfig
    ):
        """Initialize the MDT system.

        Args:
            llm_config: LLM configuration
            experiment_config: Experiment configuration
        """
        self.llm_config = llm_config
        self.experiment_config = experiment_config
        self.use_multi_model = llm_config.provider == LLMProvider.OPENROUTER

        # Initialize leader
        leader_model = self._get_model_for_role("mdt_leader")
        leader_client = LLMClient(
            api_base=llm_config.api_base,
            api_key=llm_config.api_key,
            model=leader_model,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
            timeout=llm_config.timeout,
            role="mdt_leader"
        )
        self.leader = MDTLeader(leader_client)

        # Initialize role agents using factory pattern
        self.role_agents: dict[str, MedicalRoleAgent] = {}
        for role_name in get_registered_roles():
            role_model = self._get_model_for_role(role_name)
            role_client = LLMClient(
                api_base=llm_config.api_base,
                api_key=llm_config.api_key,
                model=role_model,
                temperature=llm_config.temperature,
                max_tokens=llm_config.max_tokens,
                timeout=llm_config.timeout,
                role=role_name
            )
            self.role_agents[role_name] = RoleAgentFactory.create(role_name, role_client)

        # Log provider info
        if self.use_multi_model:
            print(f"Using OpenRouter multi-model configuration")
        else:
            print(f"Using single model: {llm_config.model}")

        # Initialize RAG retriever if enabled
        self.retriever = None
        self.use_rag = experiment_config.use_rag
        if self.use_rag and RAG_AVAILABLE:
            try:
                rag_config = experiment_config.rag_config
                self.retriever = create_retriever(
                    index_path=rag_config.index_path,
                    use_gpu=rag_config.use_gpu,
                    mode=rag_config.mode
                )
                info = self.retriever.get_collection_info()
                print(f"RAG enabled: {info.get('points_count', 0)} knowledge chunks (Qdrant {rag_config.mode} mode)")
            except Exception as e:
                print(f"Warning: Could not load RAG knowledge base: {e}")
                self.use_rag = False

    def _get_model_for_role(self, role_name: str) -> str:
        """Get model for a role based on provider configuration."""
        if self.use_multi_model:
            return ROLE_MODELS.get(role_name, self.llm_config.model)
        return self.llm_config.model

    def get_rag_context(
        self,
        question: str,
        options: dict[str, str],
        role: Optional[str] = None,
        verbose: bool = False
    ) -> str:
        """Get RAG context for a question.

        Args:
            question: Medical question
            options: Answer options
            role: Optional role for role-specific retrieval
            verbose: Log detailed RAG information

        Returns:
            Formatted context string
        """
        if not self.use_rag or self.retriever is None:
            return ""

        rag_config = self.experiment_config.rag_config

        # Get role-specific sources if configured
        source_filter = None
        if rag_config.role_specific_retrieval and role:
            source_filter = self.retriever.get_role_specific_sources(role.title())

        # Retrieve relevant chunks
        results = self.retriever.retrieve_for_question(
            question=question,
            options=options,
            top_k=rag_config.top_k
        )

        # Filter by source if specified
        if source_filter:
            results = [r for r in results if r.chunk.source in source_filter]

        # Filter by minimum score
        results = [r for r in results if r.score >= rag_config.min_score]

        # Log RAG retrieval details
        if results:
            sources = set(r.chunk.source for r in results if hasattr(r.chunk, 'source'))
            avg_score = sum(r.score for r in results) / len(results)
            if verbose:
                logger.info(f"    RAG for {role}: {len(results)} chunks, sources: {', '.join(sources)}, avg_score: {avg_score:.3f}")
        elif verbose:
            logger.info(f"    RAG for {role}: no chunks retrieved (min_score={rag_config.min_score})")

        # Format as context
        return self.retriever.format_context(
            results,
            max_tokens=rag_config.max_context_tokens,
            include_source=rag_config.include_source
        )

    def reset_agents(self):
        """Reset all agent conversation histories."""
        self.leader.reset()
        for agent in self.role_agents.values():
            agent.reset()

    def recruit_team(self, assessment: dict) -> list[MedicalRoleAgent]:
        """Recruit team based on complexity assessment.

        Args:
            assessment: Complexity assessment from leader

        Returns:
            List of recruited MedicalRoleAgent instances
        """
        recommended = assessment.get("recommended_roles", [])
        team = []

        for role_name in recommended:
            if role_name in self.role_agents:
                team.append(self.role_agents[role_name])

        # Ensure minimum team size
        if len(team) < self.experiment_config.min_agents:
            for role_name, agent in self.role_agents.items():
                if agent not in team:
                    team.append(agent)
                if len(team) >= self.experiment_config.min_agents:
                    break

        # Limit to max agents
        return team[:self.experiment_config.max_agents]

    def run_consultation(
        self,
        sample: DataSample,
        verbose: bool = False
    ) -> MDTResult:
        """Run full MDT consultation for a sample.

        Args:
            sample: DataSample to evaluate
            verbose: Print progress information

        Returns:
            MDTResult with consultation outcome
        """
        self.reset_agents()

        question = sample.question
        options = sample.options

        if verbose:
            print(f"\n--- MDT Consultation ---")
            print(f"Q: {question[:80]}...")

        # Step 1: Assess complexity and recruit team
        assessment = self.leader.assess_complexity(question, options)
        team = self.recruit_team(assessment)

        if verbose:
            print(f"Team: {', '.join(a.name for a in team)}")

        # Step 2: Multi-round consultation
        icc_scores = []
        all_opinions = []

        for round_num in range(1, self.experiment_config.max_rounds + 1):

            # Create consensus matrix for this round
            matrix = ConsensusMatrix(
                roles=[],
                options=list(options.keys()),
                round_number=round_num
            )

            # Get context from previous round
            context = None
            if round_num > 1 and all_opinions:
                context = self.leader.summarize_round(
                    question, options, prev_matrix, round_num - 1
                )

            # Collect opinions from all agents
            round_opinions = []
            for agent in team:
                # Get RAG context for this agent (role-specific)
                rag_context = ""
                if self.use_rag and round_num == 1:
                    rag_context = self.get_rag_context(question, options, agent.name, verbose=verbose)

                if round_num == 1:
                    opinion = agent.evaluate_case(question, options, context=rag_context)
                else:
                    prev_opinion = next(
                        (o for o in all_opinions[-len(team):]
                         if o.role == agent.name),
                        None
                    )
                    opinion = agent.update_opinion(
                        question, options, prev_opinion, context
                    )

                matrix.add_opinion(opinion)
                round_opinions.append(opinion)

                # Log specialist choice
                if verbose:
                    logger.info(f"    {agent.name}: {opinion.selected_option} (conf: {opinion.confidence:.2f})")

            all_opinions.extend(round_opinions)

            # Check for groupthink (all specialists picked the same answer)
            if verbose and round_opinions:
                choices = [o.selected_option for o in round_opinions]
                if len(set(choices)) == 1:
                    logger.warning(f"  ⚠️ GROUPTHINK: All {len(choices)} specialists selected {choices[0]}")

            # Calculate ICC
            icc = matrix.calculate_icc()
            icc_scores.append(icc)

            prev_matrix = matrix

            # Check for early termination
            if icc >= self.experiment_config.icc_threshold:
                break

        # Step 3: Make final decision based on decision mode
        decision_mode = self.experiment_config.decision_mode
        final_icc = icc_scores[-1] if icc_scores else 0

        if decision_mode == DecisionMode.SCORE_BASED:
            # Use evidence-weighted aggregated scores (most reliable)
            selected = matrix.get_best_option()
            confidence = final_icc
            final_decision = {
                "selected_option": selected,
                "confidence": confidence,
                "rationale": "Selected based on evidence-weighted aggregated scores",
                "method": "score_based"
            }

        elif decision_mode == DecisionMode.MAJORITY_VOTE:
            # Simple majority voting
            selected, vote_count, total = matrix.get_majority_vote()
            confidence = vote_count / total if total > 0 else 0.5
            final_decision = {
                "selected_option": selected,
                "confidence": confidence,
                "rationale": f"Majority vote: {vote_count}/{total} specialists",
                "method": "majority_vote"
            }

        elif decision_mode == DecisionMode.HYBRID:
            # Use scores if ICC is high enough, otherwise let leader decide
            if final_icc >= self.experiment_config.hybrid_icc_threshold:
                selected = matrix.get_best_option()
                confidence = final_icc
                final_decision = {
                    "selected_option": selected,
                    "confidence": confidence,
                    "rationale": f"High consensus (ICC={final_icc:.2f}), using aggregated scores",
                    "method": "hybrid_score"
                }
            else:
                final_decision = self.leader.make_final_decision(question, options, matrix)
                selected = final_decision.get("selected_option", matrix.get_best_option())
                confidence = final_decision.get("confidence", 0.5)
                final_decision["method"] = "hybrid_leader"

        else:  # DecisionMode.LEADER (original method)
            final_decision = self.leader.make_final_decision(question, options, matrix)
            selected = final_decision.get("selected_option", matrix.get_best_option())
            confidence = final_decision.get("confidence", 0.5)
            final_decision["method"] = "leader"

        # Compile result
        is_correct = selected == sample.answer_idx

        if verbose:
            method = final_decision.get("method", "unknown")
            scores = matrix.get_aggregated_scores()
            top_score = max(scores.values()) if scores else 0
            print(f"\nFinal: {selected} | Method: {method} | ICC: {final_icc:.2f} | Top Score: {top_score:.2f}")

        # Build detailed agent opinions with full reasoning
        detailed_opinions = []
        for round_num in range(1, len(icc_scores) + 1):
            round_start = (round_num - 1) * len(team)
            round_end = round_num * len(team)
            round_opinions = all_opinions[round_start:round_end] if round_end <= len(all_opinions) else []

            round_data = {
                "round": round_num,
                "icc": icc_scores[round_num - 1] if round_num <= len(icc_scores) else 0,
                "specialists": []
            }

            for o in round_opinions:
                specialist_data = {
                    "role": o.role,
                    "specialty": self.role_agents.get(o.role, None).specialty if o.role in self.role_agents else o.role,
                    "selected_option": o.selected_option,
                    "confidence": o.confidence,
                    "scores": o.scores,
                    "reasoning": o.reasoning,
                    "evidence_strength": o.evidence_strength
                }
                round_data["specialists"].append(specialist_data)

            detailed_opinions.append(round_data)

        # Include leader decision details when using leader or hybrid_leader mode
        leader_decision_data = None
        method = final_decision.get("method", "")
        if method in ["leader", "hybrid_leader"]:
            leader_decision_data = final_decision

        return MDTResult(
            question_id=sample.id,
            selected_option=selected,
            correct_option=sample.answer_idx,
            is_correct=is_correct,
            confidence=confidence,
            icc_scores=icc_scores,
            num_rounds=len(icc_scores),
            consensus_level=interpret_icc(icc_scores[-1]) if icc_scores else "unknown",
            agent_opinions=detailed_opinions,
            final_matrix=matrix.to_dict(),
            leader_decision=leader_decision_data
        )


class SingleAgentSystem:
    """Single agent baseline for comparison."""

    def __init__(
        self,
        llm_config: LLMConfig,
        experiment_config: Optional[ExperimentConfig] = None
    ):
        self.llm_client = LLMClient(
            api_base=llm_config.api_base,
            api_key=llm_config.api_key,
            model=llm_config.model,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
            timeout=llm_config.timeout,
            role="single_agent"
        )

        # Initialize RAG retriever if enabled
        self.retriever = None
        self.use_rag = False
        self.experiment_config = experiment_config

        if experiment_config and experiment_config.use_rag and RAG_AVAILABLE:
            try:
                rag_config = experiment_config.rag_config
                self.retriever = create_retriever(
                    index_path=rag_config.index_path,
                    use_gpu=rag_config.use_gpu,
                    mode=rag_config.mode
                )
                self.use_rag = True
                info = self.retriever.get_collection_info()
                print(f"Single agent RAG enabled: {info.get('points_count', 0)} chunks")
            except Exception as e:
                print(f"Warning: Could not load RAG for single agent: {e}")

    def get_rag_context(
        self,
        question: str,
        options: dict[str, str]
    ) -> str:
        """Get RAG context for a question."""
        if not self.use_rag or self.retriever is None:
            return ""

        rag_config = self.experiment_config.rag_config

        results = self.retriever.retrieve_for_question(
            question=question,
            options=options,
            top_k=rag_config.top_k
        )

        results = [r for r in results if r.score >= rag_config.min_score]

        return self.retriever.format_context(
            results,
            max_tokens=rag_config.max_context_tokens,
            include_source=rag_config.include_source
        )

    def run_evaluation(
        self,
        sample: DataSample,
        verbose: bool = False
    ) -> MDTResult:
        """Run single agent evaluation.

        Args:
            sample: DataSample to evaluate
            verbose: Print progress

        Returns:
            MDTResult (simplified for single agent)
        """
        question = sample.format_question()

        # Get RAG context if enabled
        rag_context = self.get_rag_context(sample.question, sample.options)

        if rag_context:
            prompt = f"""Answer the following medical question using the provided reference material.

Relevant Medical Knowledge:
{rag_context}

---

{question}

After your reasoning, provide your final answer in the format:
ANSWER: <letter>"""
        else:
#             prompt = f"""Answer the following medical question. Think step by step.

# {question}

# After your reasoning, provide your final answer in the format:
# ANSWER: <letter>"""
            prompt = f"""
Answer the following medical question using internal reasoning.

{question}

Output only the final answer.
Format must be exactly:

ANSWER: <letter>"""

        messages = [
            {"role": "system", "content": "You are a medical expert. Answer questions accurately."},
            {"role": "user", "content": prompt}
        ]

        response = self.llm_client.chat(messages)

        # Extract answer
        selected = ""
        content = response.content.upper()
        for opt in sample.options.keys():
            if f"ANSWER: {opt}" in content or f"ANSWER:{opt}" in content:
                selected = opt
                break

        # Fallback: look for any option mentioned last
        if not selected:
            for opt in sample.options.keys():
                if opt in content:
                    selected = opt

        is_correct = selected == sample.answer_idx

        if verbose:
            rag_note = " (with RAG)" if self.use_rag else ""
            print(f"Single agent{rag_note}: {selected} (correct: {sample.answer_idx}) - "
                  f"{'CORRECT' if is_correct else 'INCORRECT'}")

        return MDTResult(
            question_id=sample.id,
            selected_option=selected,
            correct_option=sample.answer_idx,
            is_correct=is_correct,
            confidence=0.5,
            icc_scores=[],
            num_rounds=1,
            consensus_level="N/A",
            agent_opinions=[],
            final_matrix={}
        )

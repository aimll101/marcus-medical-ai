"""Consensus Matrix and ICC calculation."""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from .role_agent import AgentOpinion


@dataclass
class ConsensusCell:
    """Single cell in the consensus matrix."""
    score: float
    reasoning: str
    evidence_strength: str  # high, medium, low


@dataclass
class ConsensusMatrix:
    """Matrix capturing multi-agent consensus on treatment options."""
    roles: list[str]
    options: list[str]
    cells: dict[tuple[str, str], ConsensusCell] = field(default_factory=dict)
    round_number: int = 1
    icc_score: Optional[float] = None

    def add_opinion(self, opinion: AgentOpinion):
        """Add an agent's opinion to the matrix.

        Args:
            opinion: AgentOpinion from a role agent
        """
        role = opinion.role
        if role not in self.roles:
            self.roles.append(role)

        for opt in self.options:
            cell = ConsensusCell(
                score=opinion.scores.get(opt, 0.0),
                reasoning=opinion.reasoning.get(opt, ""),
                evidence_strength=opinion.evidence_strength.get(opt, "medium")
            )
            self.cells[(role, opt)] = cell

    def get_scores_matrix(self) -> np.ndarray:
        """Get scores as numpy array.

        Returns:
            Array of shape (n_roles, n_options)
        """
        matrix = np.zeros((len(self.roles), len(self.options)))
        for i, role in enumerate(self.roles):
            for j, opt in enumerate(self.options):
                cell = self.cells.get((role, opt))
                if cell:
                    matrix[i, j] = cell.score
        return matrix

    def get_aggregated_scores(self) -> dict[str, float]:
        """Get evidence-weighted aggregated scores for each option.

        Returns:
            Dict of option -> weighted average score
        """
        weight_map = {"high": 1.0, "medium": 0.7, "low": 0.4}
        aggregated = {}

        for opt in self.options:
            total_weight = 0
            weighted_sum = 0
            for role in self.roles:
                cell = self.cells.get((role, opt))
                if cell:
                    weight = weight_map.get(cell.evidence_strength, 0.5)
                    weighted_sum += cell.score * weight
                    total_weight += weight

            aggregated[opt] = weighted_sum / total_weight if total_weight > 0 else 0

        return aggregated

    def get_best_option(self) -> str:
        """Get the option with highest aggregated score.

        Returns:
            Option letter with highest score
        """
        scores = self.get_aggregated_scores()
        return max(scores, key=scores.get) if scores else ""

    def get_majority_vote(self) -> tuple[str, int, int]:
        """Get the option selected by majority of agents.

        Returns:
            Tuple of (winning option, vote count, total agents)
        """
        votes = {}
        for role in self.roles:
            # Find the option this agent selected (highest score)
            best_score = 0
            best_opt = ""
            for opt in self.options:
                cell = self.cells.get((role, opt))
                if cell and cell.score > best_score:
                    best_score = cell.score
                    best_opt = opt
            if best_opt:
                votes[best_opt] = votes.get(best_opt, 0) + 1

        if not votes:
            return self.options[0] if self.options else "", 0, len(self.roles)

        winner = max(votes, key=votes.get)
        return winner, votes[winner], len(self.roles)

    def calculate_icc(self) -> float:
        """Calculate ICC(3,k) for the matrix.

        Returns:
            ICC value
        """
        self.icc_score = calculate_icc(self.get_scores_matrix())
        return self.icc_score

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "roles": self.roles,
            "options": self.options,
            "round_number": self.round_number,
            "icc_score": self.icc_score,
            "scores": {
                f"{role}_{opt}": {
                    "score": cell.score,
                    "reasoning": cell.reasoning,
                    "evidence_strength": cell.evidence_strength
                }
                for (role, opt), cell in self.cells.items()
            },
            "aggregated_scores": self.get_aggregated_scores(),
            "best_option": self.get_best_option()
        }


def calculate_icc(
    ratings: np.ndarray,
    icc_type: str = "ICC(3,k)"
) -> float:
    """Calculate Intraclass Correlation Coefficient.

    Implements ICC(3,k) - two-way mixed, consistency, average measures.

    Args:
        ratings: Array of shape (n_raters, n_subjects)
        icc_type: ICC variant (currently only ICC(3,k) supported)

    Returns:
        ICC value between 0 and 1
    """
    n_raters, n_subjects = ratings.shape

    if n_raters < 2 or n_subjects < 2:
        return 0.0

    # Calculate means
    rater_means = ratings.mean(axis=1)
    subject_means = ratings.mean(axis=0)
    grand_mean = ratings.mean()

    # Calculate sum of squares
    # SS_total = sum((x_ij - grand_mean)^2)
    ss_total = np.sum((ratings - grand_mean) ** 2)

    # SS_rows (between raters)
    ss_rows = n_subjects * np.sum((rater_means - grand_mean) ** 2)

    # SS_columns (between subjects)
    ss_cols = n_raters * np.sum((subject_means - grand_mean) ** 2)

    # SS_error (residual)
    ss_error = ss_total - ss_rows - ss_cols

    # Mean squares
    df_rows = n_raters - 1
    df_cols = n_subjects - 1
    df_error = df_rows * df_cols

    ms_rows = ss_rows / df_rows if df_rows > 0 else 0
    ms_cols = ss_cols / df_cols if df_cols > 0 else 0
    ms_error = ss_error / df_error if df_error > 0 else 0

    # ICC(3,k) = (MS_R - MS_E) / MS_R
    # where MS_R is mean square for rows (subjects/options)
    # and MS_E is mean square for error

    if ms_cols <= 0:
        return 0.0

    icc = (ms_cols - ms_error) / ms_cols

    # Clamp to [0, 1]
    return max(0.0, min(1.0, icc))


def interpret_icc(icc_value: float) -> str:
    """Interpret ICC value according to standard thresholds.

    Args:
        icc_value: ICC value

    Returns:
        Interpretation string
    """
    if icc_value < 0.40:
        return "poor"
    elif icc_value < 0.60:
        return "fair"
    elif icc_value < 0.75:
        return "good"
    else:
        return "excellent"

#!/usr/bin/env python3
"""
Marcus MDT Medical AI - Evaluation Runner
Run multi-agent MDT consultation on medical QA datasets.
"""

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import LLMConfig, LLMProvider, ExperimentConfig, DATASET_PATHS, ROLE_MODELS, DecisionMode
from src.agents.mdt_system import MDTSystem, SingleAgentSystem
from src.data.loaders import load_dataset
from src.utils import get_tracker, reset_tracker


def setup_logging(verbose: bool = False):
    """Setup logging."""
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"logs/eval_{timestamp}.log", encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def run_evaluation(
    dataset: str = "medqa",
    sample_size: int = None,
    max_rounds: int = 3,
    verbose: bool = False,
    compare_single: bool = False,
    use_rag: bool = True,
    provider: str = "openrouter",
    decision_mode: str = DecisionMode.SCORE_BASED
):
    """Run MDT evaluation.

    Args:
        dataset: Dataset name
        sample_size: Number of samples (None = all samples)
        max_rounds: Max MDT rounds
        verbose: Verbose output
        compare_single: Also run single agent baseline
        use_rag: Enable RAG knowledge retrieval
        provider: LLM provider ('openrouter' for multi-model, 'qwen' for single model)
        decision_mode: Decision method ('score', 'vote', 'hybrid', 'leader')
    """
    logger = setup_logging(verbose)

    logger.info("=" * 60)
    logger.info("Marcus MDT Medical AI Evaluation")
    logger.info("=" * 60)

    # Check API key based on provider
    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            logger.error("OPENROUTER_API_KEY not found in environment!")
            return
        llm_config = LLMConfig.openrouter()
    else:  # qwen
        api_key = os.getenv("QWEN_API_KEY", "")
        if not api_key:
            logger.error("QWEN_API_KEY not found in environment!")
            return
        llm_config = LLMConfig.qwen()

    # Reset usage tracker
    reset_tracker()

    # Config (sample_size=0 means all)
    experiment_config = ExperimentConfig(
        sample_size=sample_size if sample_size else 0,
        max_rounds=max_rounds,
        use_rag=use_rag,
        decision_mode=decision_mode
    )

    logger.info(f"Provider: {provider}")
    logger.info(f"Model: {llm_config.model}")
    logger.info(f"API: {llm_config.api_base}")
    logger.info(f"Dataset: {dataset}")
    logger.info(f"Samples: {'ALL' if sample_size is None else sample_size}")
    logger.info(f"Max Rounds: {max_rounds}")
    logger.info(f"RAG: {'enabled' if use_rag else 'disabled'}")
    logger.info(f"Decision Mode: {decision_mode}")
    if provider == "openrouter":
        logger.info("Role-specific models (multi-model mode):")
        for role, model in ROLE_MODELS.items():
            logger.info(f"  {role}: {model}")
    else:
        logger.info(f"Single model mode: all agents use {llm_config.model} with role-specific prompts")

    # Load data
    data_path = DATASET_PATHS.get(dataset)
    if not data_path:
        logger.error(f"Unknown dataset: {dataset}")
        return

    logger.info(f"Loading data from: {data_path}")
    try:
        samples = load_dataset(dataset, data_path, sample_size=sample_size)
        logger.info(f"Loaded {len(samples)} samples")
    except FileNotFoundError as e:
        logger.error(f"Data not found: {e}")
        return

    # Initialize MDT system
    logger.info("Initializing MDT system...")
    mdt_system = MDTSystem(llm_config, experiment_config)

    # Single agent for comparison
    single_system = None
    if compare_single:
        single_system = SingleAgentSystem(llm_config, experiment_config)

    # Run evaluation
    mdt_results = []
    single_results = []
    mdt_correct = 0
    single_correct = 0

    for idx, sample in enumerate(samples, 1):
        if verbose:
            logger.info(f"\n{'='*50}")
            logger.info(f"Question {idx}/{len(samples)}")
            logger.info(f"{'='*50}")
            logger.info(f"Q: {sample.question[:100]}...")

        # MDT consultation
        try:
            result = mdt_system.run_consultation(sample, verbose=verbose)
            mdt_results.append(result)

            if result.is_correct:
                mdt_correct += 1

            # Compact output: one line per question
            status = "✓" if result.is_correct else "✗"
            logger.info(f"[{idx}/{len(samples)}] {status} MDT: {result.selected_option} | Correct: {sample.answer_idx} | ICC: {result.icc_scores[-1]:.2f} | Rounds: {result.num_rounds}")

        except Exception as e:
            logger.error(f"[{idx}/{len(samples)}] ERROR: {e}")
            if verbose:
                import traceback
                logger.error(traceback.format_exc())

        # Single agent comparison
        if single_system:
            try:
                single_result = single_system.run_evaluation(sample, verbose=verbose)
                single_results.append(single_result)
                if single_result.is_correct:
                    single_correct += 1
                if verbose:
                    single_status = "✓" if single_result.is_correct else "✗"
                    logger.info(f"    Single: {single_status} {single_result.selected_option}")
            except Exception as e:
                logger.error(f"Single agent error: {e}")

    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("FINAL RESULTS")
    logger.info("=" * 60)
    logger.info(f"MDT Accuracy: {mdt_correct}/{len(samples)} ({mdt_correct/len(samples):.1%})")

    if compare_single:
        logger.info(f"Single Agent: {single_correct}/{len(samples)} ({single_correct/len(samples):.1%})")
        improvement = (mdt_correct - single_correct) / len(samples)
        logger.info(f"Improvement: {improvement:+.1%}")

    # Calculate average metrics
    if mdt_results:
        avg_rounds = sum(r.num_rounds for r in mdt_results) / len(mdt_results)
        avg_confidence = sum(r.confidence for r in mdt_results) / len(mdt_results)

        # Average final ICC
        final_iccs = [r.icc_scores[-1] for r in mdt_results if r.icc_scores]
        avg_icc = sum(final_iccs) / len(final_iccs) if final_iccs else 0

        logger.info(f"Avg Rounds: {avg_rounds:.2f}")
        logger.info(f"Avg Confidence: {avg_confidence:.2f}")
        logger.info(f"Avg Final ICC: {avg_icc:.3f}")

    # Save results
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"results/{dataset}_{timestamp}.json"

    # Build detailed results with question content
    detailed_results = []
    for idx, r in enumerate(mdt_results):
        sample = samples[idx] if idx < len(samples) else None
        result_entry = {
            "id": r.question_id,
            "question": sample.question if sample else "",
            "options": sample.options if sample else {},
            "correct_answer": {
                "option": r.correct_option,
                "text": sample.options.get(r.correct_option, "") if sample else ""
            },
            "mdt_answer": {
                "option": r.selected_option,
                "text": sample.options.get(r.selected_option, "") if sample else "",
                "confidence": r.confidence
            },
            "is_correct": r.is_correct,
            "consensus": {
                "level": r.consensus_level,
                "icc_scores": r.icc_scores,
                "final_icc": r.icc_scores[-1] if r.icc_scores else 0
            },
            "discussion": {
                "num_rounds": r.num_rounds,
                "rounds": r.agent_opinions,  # Now contains full specialist reasoning per round
                "final_matrix": r.final_matrix
            },
            "leader_decision": r.leader_decision,  # Leader's reasoning when using --decision leader
            "metadata": sample.metadata if sample else {}
        }
        detailed_results.append(result_entry)

    # Calculate detailed statistics
    icc_stats = {
        "mean": sum(r.icc_scores[-1] for r in mdt_results if r.icc_scores) / len(mdt_results) if mdt_results else 0,
        "min": min((r.icc_scores[-1] for r in mdt_results if r.icc_scores), default=0),
        "max": max((r.icc_scores[-1] for r in mdt_results if r.icc_scores), default=0)
    }

    consensus_distribution = {}
    for r in mdt_results:
        level = r.consensus_level
        consensus_distribution[level] = consensus_distribution.get(level, 0) + 1

    rounds_distribution = {}
    for r in mdt_results:
        rounds = r.num_rounds
        rounds_distribution[str(rounds)] = rounds_distribution.get(str(rounds), 0) + 1

    output = {
        "config": {
            "dataset": dataset,
            "sample_size": sample_size,
            "max_rounds": max_rounds,
            "provider": provider,
            "model": llm_config.model,
            "api_base": llm_config.api_base,
            "multi_model": provider == "openrouter",
            "use_rag": use_rag,
            "timestamp": timestamp
        },
        "summary": {
            "mdt_accuracy": mdt_correct / len(samples) if samples else 0,
            "mdt_correct": mdt_correct,
            "mdt_incorrect": len(samples) - mdt_correct,
            "total": len(samples),
            "avg_rounds": avg_rounds if mdt_results else 0,
            "avg_confidence": avg_confidence if mdt_results else 0,
            "icc_statistics": icc_stats,
            "consensus_distribution": consensus_distribution,
            "rounds_distribution": rounds_distribution
        },
        "results": detailed_results
    }

    # Add comparison results if available
    if compare_single and single_results:
        single_detailed = []
        for idx, r in enumerate(single_results):
            sample = samples[idx] if idx < len(samples) else None
            single_detailed.append({
                "id": r.question_id,
                "selected": r.selected_option,
                "correct": r.correct_option,
                "is_correct": r.is_correct
            })
        output["single_agent_comparison"] = {
            "accuracy": single_correct / len(samples) if samples else 0,
            "correct": single_correct,
            "total": len(samples),
            "improvement_over_single": (mdt_correct - single_correct) / len(samples) if samples else 0,
            "results": single_detailed
        }

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"\nResults saved to: {results_file}")

    # Save CSV results
    csv_file = f"results/{dataset}_{timestamp}.csv"
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Header row
        writer.writerow([
            'question_id',
            'question',
            'correct_answer',
            'correct_text',
            'mdt_answer',
            'mdt_text',
            'is_correct',
            'confidence',
            'final_icc',
            'consensus_level',
            'num_rounds',
            'specialists'
        ])
        # Data rows
        for idx, r in enumerate(mdt_results):
            sample = samples[idx] if idx < len(samples) else None
            # Get specialists from final matrix if available
            specialists = ""
            if r.final_matrix:
                specialists = ";".join(r.final_matrix.get("roles", []))

            writer.writerow([
                r.question_id,
                (sample.question[:200] + "...") if sample and len(sample.question) > 200 else (sample.question if sample else ""),
                r.correct_option,
                sample.options.get(r.correct_option, "") if sample else "",
                r.selected_option,
                sample.options.get(r.selected_option, "") if sample else "",
                r.is_correct,
                f"{r.confidence:.3f}",
                f"{r.icc_scores[-1]:.3f}" if r.icc_scores else "0.000",
                r.consensus_level,
                r.num_rounds,
                specialists
            ])

    logger.info(f"CSV results saved to: {csv_file}")

    # Append to aggregate summary CSV (for comparing across runs)
    summary_csv = "results/evaluation_summary.csv"
    summary_exists = os.path.exists(summary_csv)

    with open(summary_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Write header if file is new
        if not summary_exists:
            writer.writerow([
                'timestamp',
                'dataset',
                'provider',
                'model',
                'sample_size',
                'mdt_correct',
                'mdt_accuracy',
                'avg_rounds',
                'avg_confidence',
                'avg_icc',
                'use_rag',
                'single_correct',
                'single_accuracy',
                'improvement'
            ])

        # Write summary row
        single_acc = single_correct / len(samples) if compare_single and samples else None
        improvement = (mdt_correct - single_correct) / len(samples) if compare_single and samples else None

        writer.writerow([
            timestamp,
            dataset,
            provider,
            llm_config.model,
            len(samples),
            mdt_correct,
            f"{mdt_correct / len(samples):.4f}" if samples else "0.0000",
            f"{avg_rounds:.2f}" if mdt_results else "0.00",
            f"{avg_confidence:.3f}" if mdt_results else "0.000",
            f"{avg_icc:.3f}" if mdt_results else "0.000",
            use_rag,
            single_correct if compare_single else "",
            f"{single_acc:.4f}" if single_acc is not None else "",
            f"{improvement:+.4f}" if improvement is not None else ""
        ])

    logger.info(f"Summary appended to: {summary_csv}")

    # Print and save usage tracking
    tracker = get_tracker()
    tracker.print_summary()

    usage_file = f"results/{dataset}_{timestamp}_usage.json"
    tracker.save_to_file(usage_file)
    logger.info(f"Usage saved to: {usage_file}")

    # Add usage summary to output
    output["usage"] = tracker.get_summary()

    return output


def main():
    parser = argparse.ArgumentParser(description="Marcus MDT Medical AI Evaluation")
    parser.add_argument("--dataset", "-d", default="medqa",
                        choices=["medqa", "pubmedqa", "ddxplus", "symcat", "medbullets"],
                        help="Dataset to evaluate")
    parser.add_argument("--samples", "-n", type=int, default=0,
                        help="Number of samples (0 = all samples)")
    parser.add_argument("--all", "-a", action="store_true",
                        help="Run all samples from dataset")
    parser.add_argument("--rounds", "-r", type=int, default=3,
                        help="Max MDT rounds")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Verbose output")
    parser.add_argument("--compare", "-c", action="store_true",
                        help="Compare with single agent")
    parser.add_argument("--rag", action="store_true", default=True,
                        help="Enable RAG knowledge retrieval (default: enabled)")
    parser.add_argument("--no-rag", dest="rag", action="store_false",
                        help="Disable RAG knowledge retrieval")
    parser.add_argument("--provider", "-p", default="openrouter",
                        choices=["openrouter", "qwen"],
                        help="LLM provider: 'openrouter' (multi-model) or 'qwen' (single model)")
    parser.add_argument("--decision", "-m", default="score",
                        choices=["score", "vote", "hybrid", "leader"],
                        help="Decision mode: 'score' (aggregated scores, default), 'vote' (majority), 'hybrid', 'leader'")

    args = parser.parse_args()

    # Handle --all flag (0 or None means all samples)
    sample_size = None if args.all or args.samples == 0 else args.samples

    # Map decision mode argument to DecisionMode
    decision_mode_map = {
        "score": DecisionMode.SCORE_BASED,
        "vote": DecisionMode.MAJORITY_VOTE,
        "hybrid": DecisionMode.HYBRID,
        "leader": DecisionMode.LEADER
    }

    run_evaluation(
        dataset=args.dataset,
        sample_size=sample_size,
        max_rounds=args.rounds,
        verbose=args.verbose,
        compare_single=args.compare,
        use_rag=args.rag,
        provider=args.provider,
        decision_mode=decision_mode_map[args.decision]
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Marcus MDT Medical AI - Batch Evaluation Runner
Run evaluation across all datasets and generate comprehensive statistics.
"""

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import LLMConfig, ExperimentConfig, DATASET_PATHS, DecisionMode
from src.agents.mdt_system import MDTSystem, SingleAgentSystem
from src.data.loaders import load_dataset
from src.utils import get_tracker, reset_tracker


# Dataset descriptions for documentation
DATASET_INFO = {
    "medqa": {
        "name": "MedQA",
        "description": "USMLE-style medical questions",
        "format": "Multiple choice (A-E)",
        "source": "US Medical Licensing Examination"
    },
    "pubmedqa": {
        "name": "PubMedQA",
        "description": "Biomedical research question answering",
        "format": "Yes/No/Maybe",
        "source": "PubMed abstracts"
    },
    "ddxplus": {
        "name": "DDXPlus",
        "description": "Differential diagnosis from symptoms",
        "format": "Multiple choice diagnosis",
        "source": "Synthetic patient data"
    },
    "symcat": {
        "name": "SymCat",
        "description": "Symptom-based diagnosis",
        "format": "Multiple choice (A-D)",
        "source": "Symptom-condition database"
    },
    "medbullets": {
        "name": "MedBullets",
        "description": "Step 2 CK clinical questions",
        "format": "Multiple choice (A-D)",
        "source": "Medical education platform"
    }
}


def setup_logging(verbose: bool = False):
    """Setup logging."""
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"logs/batch_eval_{timestamp}.log", encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def run_single_dataset(
    dataset: str,
    sample_size: int,
    max_rounds: int,
    use_rag: bool,
    provider: str,
    llm_config: LLMConfig,
    experiment_config: ExperimentConfig,
    verbose: bool = False,
    compare_single: bool = False
) -> dict:
    """Run evaluation on a single dataset and return results."""

    logger = logging.getLogger(__name__)

    # Check if dataset exists
    data_path = DATASET_PATHS.get(dataset)
    if not data_path:
        logger.warning(f"Unknown dataset: {dataset}")
        return None

    # Try to load data (sample_size=0 or None means all samples)
    try:
        load_size = None if sample_size == 0 else sample_size
        
        samples = load_dataset(dataset, data_path, sample_size=load_size)
        if not samples:
            logger.warning(f"No samples loaded for {dataset}")
            return None
        logger.info(f"Loaded {len(samples)} samples from {dataset}" +
                   (" (ALL)" if load_size is None else ""))
    except FileNotFoundError as e:
        logger.warning(f"Dataset {dataset} not found: {e}")
        return None
    except Exception as e:
        logger.error(f"Error loading {dataset}: {e}")
        return None

    # Initialize MDT system
    mdt_system = MDTSystem(llm_config, experiment_config)

    # Initialize single agent system if comparing
    single_system = None
    if compare_single:
        single_system = SingleAgentSystem(llm_config, experiment_config)
        logger.info("  Single agent baseline enabled for comparison")

    # Run evaluation
    results = []
    correct = 0
    total_rounds = 0
    total_confidence = 0
    total_icc = 0
    icc_count = 0

    # Single agent tracking
    single_results = []
    single_correct = 0

    for idx, sample in enumerate(samples, 1):
        try:
            # MDT evaluation
            result = mdt_system.run_consultation(sample, verbose=verbose)
            results.append(result)

            if result.is_correct:
                correct += 1

            total_rounds += result.num_rounds
            total_confidence += result.confidence

            if result.icc_scores:
                total_icc += result.icc_scores[-1]
                icc_count += 1

            status = "correct" if result.is_correct else "wrong"

            # Single agent evaluation if comparing
            single_status = ""
            if single_system:
                single_result = single_system.run_evaluation(sample, verbose=False)
                single_results.append(single_result)
                if single_result.is_correct:
                    single_correct += 1
                single_status = f" | Single: {'correct' if single_result.is_correct else 'wrong'}"

            logger.info(f"  [{dataset}] {idx}/{len(samples)}: MDT {status} (ICC: {result.icc_scores[-1]:.2f}){single_status}")

        except Exception as e:
            logger.error(f"  [{dataset}] {idx}/{len(samples)}: ERROR - {e}")

    # Calculate statistics
    n = len(results)
    if n == 0:
        return None

    accuracy = correct / n
    avg_rounds = total_rounds / n
    avg_confidence = total_confidence / n
    avg_icc = total_icc / icc_count if icc_count > 0 else 0

    result_data = {
        "dataset": dataset,
        "dataset_info": DATASET_INFO.get(dataset, {}),
        "samples_evaluated": n,
        "correct": correct,
        "incorrect": n - correct,
        "accuracy": accuracy,
        "avg_rounds": avg_rounds,
        "avg_confidence": avg_confidence,
        "avg_icc": avg_icc,
        "results": results
    }

    # Add single agent results if comparing
    if compare_single and single_results:
        single_accuracy = single_correct / len(single_results)
        result_data["single_agent"] = {
            "correct": single_correct,
            "accuracy": single_accuracy,
            "results": single_results
        }
        improvement = accuracy - single_accuracy
        logger.info(f"  {dataset} comparison: MDT {accuracy:.1%} vs Single {single_accuracy:.1%} (Δ {improvement:+.1%})")

    return result_data


def run_batch_evaluation(
    datasets: list[str] = None,
    sample_size: int = 10,
    max_rounds: int = 3,
    verbose: bool = False,
    use_rag: bool = True,
    provider: str = "openrouter",
    output_prefix: str = None,
    decision_mode: str = DecisionMode.SCORE_BASED,
    compare_single: bool = False
):
    """Run evaluation across multiple datasets.

    Args:
        datasets: List of datasets to evaluate (None for all available)
        sample_size: Number of samples per dataset
        max_rounds: Max MDT rounds
        verbose: Verbose output
        use_rag: Enable RAG knowledge retrieval
        provider: LLM provider
        output_prefix: Prefix for output files
        decision_mode: Decision method ('score', 'vote', 'hybrid', 'leader')
        compare_single: Compare with single agent baseline
    """
    logger = setup_logging(verbose)

    logger.info("=" * 70)
    logger.info("Marcus MDT Medical AI - Batch Evaluation")
    logger.info("=" * 70)

    # Check API key based on provider
    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            logger.error("OPENROUTER_API_KEY not found!")
            return
        llm_config = LLMConfig.openrouter()
    else:
        api_key = os.getenv("QWEN_API_KEY", "")
        if not api_key:
            logger.error("QWEN_API_KEY not found!")
            return
        llm_config = LLMConfig.qwen()

    # Experiment config
    experiment_config = ExperimentConfig(
        sample_size=sample_size,
        max_rounds=max_rounds,
        use_rag=use_rag,
        decision_mode=decision_mode
    )

    # Determine datasets to evaluate
    if datasets is None:
        datasets = list(DATASET_PATHS.keys())

    logger.info(f"Provider: {provider}")
    logger.info(f"Datasets: {', '.join(datasets)}")
    logger.info(f"Samples per dataset: {'ALL' if sample_size == 0 else sample_size}")
    logger.info(f"Max rounds: {max_rounds}")
    logger.info(f"RAG: {'enabled' if use_rag else 'disabled'}")
    logger.info(f"Decision Mode: {decision_mode}")
    logger.info(f"Compare with single agent: {'yes' if compare_single else 'no'}")
    logger.info("-" * 70)

    # Reset usage tracker
    reset_tracker()

    # Run evaluation on each dataset
    all_results = {}

    for dataset in datasets:
        logger.info(f"\nEvaluating {dataset.upper()}...")
        logger.info("-" * 40)

        result = run_single_dataset(
            dataset=dataset,
            sample_size=sample_size,
            max_rounds=max_rounds,
            use_rag=use_rag,
            provider=provider,
            llm_config=llm_config,
            experiment_config=experiment_config,
            verbose=verbose,
            compare_single=compare_single
        )

        if result:
            all_results[dataset] = result
            logger.info(f"  {dataset}: {result['accuracy']:.1%} ({result['correct']}/{result['samples_evaluated']})")

    # Generate summary statistics
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = output_prefix or f"batch_{timestamp}"

    # Create output directory
    os.makedirs("results", exist_ok=True)

    # 1. Generate summary CSV (per-dataset accuracy)
    summary_csv = f"results/{prefix}_summary.csv"
    with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # Header row - include single agent columns if comparing
        header = [
            'Dataset',
            'Full Name',
            'Description',
            'Samples',
            'MDT Correct',
            'MDT Accuracy',
            'Avg Rounds',
            'Avg Confidence',
            'Avg ICC'
        ]
        if compare_single:
            header.extend(['Single Correct', 'Single Accuracy', 'Improvement'])
        writer.writerow(header)

        total_samples = 0
        total_correct = 0
        total_single_correct = 0

        for dataset, result in all_results.items():
            info = result['dataset_info']
            row = [
                dataset,
                info.get('name', dataset),
                info.get('description', ''),
                result['samples_evaluated'],
                result['correct'],
                f"{result['accuracy']:.4f}",
                f"{result['avg_rounds']:.2f}",
                f"{result['avg_confidence']:.3f}",
                f"{result['avg_icc']:.3f}"
            ]

            # Add single agent columns if comparing
            if compare_single and 'single_agent' in result:
                single = result['single_agent']
                improvement = result['accuracy'] - single['accuracy']
                row.extend([
                    single['correct'],
                    f"{single['accuracy']:.4f}",
                    f"{improvement:+.4f}"
                ])
                total_single_correct += single['correct']
            elif compare_single:
                row.extend(['', '', ''])

            writer.writerow(row)
            total_samples += result['samples_evaluated']
            total_correct += result['correct']

        # Overall row
        overall_accuracy = total_correct / total_samples if total_samples > 0 else 0
        overall_row = [
            'OVERALL',
            'All Datasets',
            'Combined results',
            total_samples,
            total_correct,
            f"{overall_accuracy:.4f}",
            '',
            '',
            ''
        ]
        if compare_single:
            overall_single_accuracy = total_single_correct / total_samples if total_samples > 0 else 0
            overall_improvement = overall_accuracy - overall_single_accuracy
            overall_row.extend([
                total_single_correct,
                f"{overall_single_accuracy:.4f}",
                f"{overall_improvement:+.4f}"
            ])
        writer.writerow(overall_row)

    logger.info(f"\nSummary CSV saved: {summary_csv}")

    # 2. Generate detailed results JSON
    detailed_json = f"results/{prefix}_detailed.json"
    output_data = {
        "config": {
            "timestamp": timestamp,
            "provider": provider,
            "model": llm_config.model,
            "sample_size_per_dataset": sample_size,
            "max_rounds": max_rounds,
            "use_rag": use_rag,
            "decision_mode": decision_mode,  # Shows which decision method was used
            "datasets_evaluated": list(all_results.keys())
        },
        "summary": {
            "total_samples": total_samples,
            "total_correct": total_correct,
            "overall_accuracy": overall_accuracy,
            "per_dataset": {}
        },
        "detailed_results": {}
    }

    for dataset, result in all_results.items():
        output_data["summary"]["per_dataset"][dataset] = {
            "accuracy": result["accuracy"],
            "correct": result["correct"],
            "total": result["samples_evaluated"]
        }

        # Store individual question results
        output_data["detailed_results"][dataset] = []
        for r in result["results"]:
            output_data["detailed_results"][dataset].append({
                "question_id": r.question_id,
                "selected": r.selected_option,
                "correct": r.correct_option,
                "is_correct": r.is_correct,
                "confidence": r.confidence,
                "num_rounds": r.num_rounds,
                "final_icc": r.icc_scores[-1] if r.icc_scores else 0,
                "leader_decision": r.leader_decision  # Leader's reasoning when using --decision leader
            })

    with open(detailed_json, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Detailed JSON saved: {detailed_json}")

    # 3. Generate per-question CSV (all datasets combined)
    questions_csv = f"results/{prefix}_all_questions.csv"
    with open(questions_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Dataset',
            'Question ID',
            'MDT Answer',
            'Correct Answer',
            'Is Correct',
            'Confidence',
            'Num Rounds',
            'Final ICC'
        ])

        for dataset, result in all_results.items():
            for r in result["results"]:
                writer.writerow([
                    dataset,
                    r.question_id,
                    r.selected_option,
                    r.correct_option,
                    r.is_correct,
                    f"{r.confidence:.3f}",
                    r.num_rounds,
                    f"{r.icc_scores[-1]:.3f}" if r.icc_scores else "0.000"
                ])

    logger.info(f"All questions CSV saved: {questions_csv}")

    # 4. Generate statistics table
    logger.info("\n" + "=" * 70)
    logger.info("FINAL RESULTS SUMMARY")
    logger.info("=" * 70)
    logger.info(f"{'Dataset':<15} {'Accuracy':>10} {'Correct':>10} {'Total':>8} {'Avg ICC':>10}")
    logger.info("-" * 70)

    for dataset, result in all_results.items():
        logger.info(
            f"{dataset:<15} {result['accuracy']:>10.1%} "
            f"{result['correct']:>10} {result['samples_evaluated']:>8} "
            f"{result['avg_icc']:>10.3f}"
        )

    logger.info("-" * 70)
    logger.info(
        f"{'OVERALL':<15} {overall_accuracy:>10.1%} "
        f"{total_correct:>10} {total_samples:>8}"
    )
    logger.info("=" * 70)

    # Print usage summary
    tracker = get_tracker()
    tracker.print_summary()

    # Save usage
    usage_file = f"results/{prefix}_usage.json"
    tracker.save_to_file(usage_file)
    logger.info(f"Usage saved: {usage_file}")

    return output_data


def main():
    parser = argparse.ArgumentParser(
        description="Marcus MDT Medical AI - Batch Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all samples from all datasets (full evaluation)
  python run_batch_evaluation.py --all

  # Run all samples from specific datasets
  python run_batch_evaluation.py --datasets medqa pubmedqa --all

  # Run limited samples for  testing
  python run_batch_evaluation.py --samples 10

  # Run with verbose output
  python run_batch_evaluation.py --all --verbose

  # Disable RAG for baseline comparison
  python run_batch_evaluation.py --all --no-rag
"""
    )

    parser.add_argument("--datasets", "-d", nargs="+",
                        choices=["medqa", "pubmedqa", "ddxplus", "symcat", "medbullets"],
                        help="Specific datasets to evaluate (default: all)")
    parser.add_argument("--samples", "-n", type=int, default=0,
                        help="Number of samples per dataset (0 = all samples, default: 0)")
    parser.add_argument("--all", "-a", action="store_true",
                        help="Run all samples from each dataset (same as --samples 0)")
    parser.add_argument("--rounds", "-r", type=int, default=3,
                        help="Max MDT rounds (default: 3)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Verbose output")
    parser.add_argument("--rag", action="store_true", default=True,
                        help="Enable RAG (default: enabled)")
    parser.add_argument("--no-rag", dest="rag", action="store_false",
                        help="Disable RAG")
    parser.add_argument("--provider", "-p", default="openrouter",
                        choices=["openrouter", "qwen"],
                        help="LLM provider (default: openrouter)")
    parser.add_argument("--decision", "-m", default="score",
                        choices=["score", "vote", "hybrid", "leader"],
                        help="Decision mode: 'score' (default), 'vote', 'hybrid', 'leader'")
    parser.add_argument("--compare", "-c", action="store_true",
                        help="Compare MDT with single agent baseline")
    parser.add_argument("--output", "-o", type=str,
                        help="Output file prefix")

    args = parser.parse_args()

    # Handle --all flag
    sample_size = 0 if args.all else args.samples

    # Map decision mode argument to DecisionMode
    decision_mode_map = {
        "score": DecisionMode.SCORE_BASED,
        "vote": DecisionMode.MAJORITY_VOTE,
        "hybrid": DecisionMode.HYBRID,
        "leader": DecisionMode.LEADER
    }

    run_batch_evaluation(
        datasets=args.datasets,
        sample_size=sample_size,
        max_rounds=args.rounds,
        verbose=args.verbose,
        use_rag=args.rag,
        provider=args.provider,
        output_prefix=args.output,
        decision_mode=decision_mode_map[args.decision],
        compare_single=args.compare
    )


if __name__ == "__main__":
    main()

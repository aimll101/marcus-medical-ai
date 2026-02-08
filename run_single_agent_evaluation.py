#!/usr/bin/env python3
"""
Single Agent Evaluation Runner
Test single agent performance without MDT system.
"""
import os
import sys
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import LLMConfig, ExperimentConfig, DATASET_PATHS
from src.agents.mdt_system import SingleAgentSystem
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
            logging.FileHandler(f"logs/single_agent_{timestamp}.log", encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def run_single_agent_evaluation(
    datasets: list[str],
    sample_size: int = 10,
    use_rag: bool = False,
    provider: str = "openrouter",
    output_prefix: str = None,
    verbose: bool = False
):
    """Run single agent evaluation."""
    
    logger = setup_logging(verbose)
    logger.info("=" * 80)
    logger.info("SINGLE AGENT EVALUATION")
    logger.info("=" * 80)
    
    # Setup configurations
    if provider == "openrouter":
        llm_config = LLMConfig.openrouter()
    elif provider == "qwen":
        llm_config = LLMConfig.qwen()
    else:
        raise ValueError(f"Unknown provider: {provider}")
    
    experiment_config = ExperimentConfig(
        sample_size=sample_size,
        use_rag=use_rag
    )
    
    logger.info(f"Provider: {provider}")
    logger.info(f"Model: {llm_config.model}")
    logger.info(f"Use RAG: {use_rag}")
    logger.info(f"Sample size: {sample_size}")
    logger.info(f"Datasets: {', '.join(datasets)}")
    logger.info("-" * 80)
    
    # Initialize single agent system
    single_system = SingleAgentSystem(llm_config, experiment_config)
    
    # Results storage
    all_results = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Evaluate each dataset
    for dataset in datasets:
        logger.info(f"\n{'=' * 80}")
        logger.info(f"Evaluating {dataset.upper()}")
        logger.info(f"{'=' * 80}")
        
        # Load dataset
        data_path = DATASET_PATHS.get(dataset)
        if not data_path:
            logger.error(f"Unknown dataset: {dataset}")
            continue
        
        try:
            samples = load_dataset(dataset, data_path, sample_size)
            logger.info(f"Loaded {len(samples)} samples from {dataset}")
        except FileNotFoundError as e:
            logger.error(f"Dataset not found: {e}")
            continue
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            continue
        
        # Reset tracker for this dataset
        reset_tracker()
        
        # Evaluate samples
        results = []
        correct = 0
        
        for idx, sample in enumerate(samples, 1):
            try:
                result = single_system.run_evaluation(sample, verbose=verbose)
                results.append({
                    "question_id": f"{dataset}_{idx}",
                    "selected": result.selected_option,
                    "correct": result.correct_option,
                    "is_correct": result.is_correct,
                    "confidence": result.confidence,
                    # "reasoning": result.reasoning
                })
                
                if result.is_correct:
                    correct += 1
                
                status = "✓" if result.is_correct else "✗"
                logger.info(f"  [{idx}/{len(samples)}] {status} Answer: {result.selected_option} (Confidence: {result.confidence:.2f})")
                
            except Exception as e:
                logger.error(f"  [{idx}/{len(samples)}] Error: {e}")
                continue
        
        # Calculate statistics
        accuracy = correct / len(results) if results else 0
        
        all_results[dataset] = {
            "total": len(results),
            "correct": correct,
            "accuracy": accuracy,
            "results": results
        }
        
        logger.info(f"\n{dataset.upper()} Results:")
        logger.info(f"  Accuracy: {accuracy:.1%} ({correct}/{len(results)})")
    
    # Save results
    output_dir = Path("results")
    if output_prefix:
        output_dir = output_dir / output_prefix
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save detailed JSON
    detailed_file = output_dir / f"single_agent_{timestamp}_detailed.json"
    with open(detailed_file, 'w', encoding='utf-8') as f:
        json.dump({
            "config": {
                "timestamp": timestamp,
                "provider": provider,
                "model": llm_config.model,
                "use_rag": use_rag,
                "sample_size": sample_size,
                "datasets": datasets
            },
            "results": all_results
        }, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\nResults saved to: {detailed_file}")
    
    # Save usage statistics
    tracker = get_tracker()
    usage_file = output_dir / f"single_agent_{timestamp}_usage.json"
    with open(usage_file, 'w', encoding='utf-8') as f:
        json.dump(tracker.get_summary(), f, indent=2)
    
    logger.info(f"Usage stats saved to: {usage_file}")
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("OVERALL SUMMARY")
    logger.info("=" * 80)
    
    total_samples = sum(r["total"] for r in all_results.values())
    total_correct = sum(r["correct"] for r in all_results.values())
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0
    
    logger.info(f"Total samples: {total_samples}")
    logger.info(f"Overall accuracy: {overall_accuracy:.1%} ({total_correct}/{total_samples})")
    logger.info("\nPer-dataset accuracy:")
    for dataset, result in all_results.items():
        logger.info(f"  {dataset}: {result['accuracy']:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Single Agent Evaluation")
    
    parser.add_argument("--datasets", "-d", nargs="+", 
                       choices=["medqa", "pubmedqa", "ddxplus", "symcat", "medbullets"],
                       help="Datasets to evaluate")
    parser.add_argument("--all", "-a", action="store_true",
                       help="Evaluate all datasets")
    parser.add_argument("--samples", "-s", type=int, default=10,
                       help="Number of samples per dataset (default: 10, 0=all)")
    parser.add_argument("--rag", action="store_true",
                       help="Enable RAG (default: disabled)")
    parser.add_argument("--provider", "-p", choices=["openrouter", "qwen"],
                       default="openrouter", help="LLM provider")
    parser.add_argument("--output", "-o", type=str,
                       help="Output directory prefix")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Verbose output")
    
    args = parser.parse_args()
    
    # Determine datasets
    if args.all:
        datasets = ["medqa", "pubmedqa", "symcat", "medbullets"]
    elif args.datasets:
        datasets = args.datasets
    else:
        parser.print_help()
        return
    
    run_single_agent_evaluation(
        datasets=datasets,
        sample_size=args.samples,
        use_rag=args.rag,
        provider=args.provider,
        output_prefix=args.output,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()
import asyncio
import argparse
import json
import numpy as np
import os
from typing import Dict, List, Any
from langchain_core.language_models import BaseLanguageModel
from langchain_core.embeddings import Embeddings
from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas.embeddings import LangchainEmbeddingsWrapper
from Evaluation.metrics.evidence_recall_v2 import (
    aggregate_any,
    aggregate_corrob,
    compute_evidence_recall_detailed,
)
from Evaluation.metrics.context_relevance_v2 import (
    aggregate_max,
    aggregate_topk,
    compute_context_relevance_detailed,
)
from langchain_ollama import OllamaEmbeddings
from Evaluation.llm import OllamaClient,OllamaWrapper

SEED = 42

async def evaluate_dataset(
    dataset: Dataset,
    llm: Any,
    embeddings: Embeddings,
    max_concurrent: int = 1,
    detailed_output: bool = False
) -> Dict[str, Any]:
    """Evaluate context relevance and recall for a dataset"""
    results = {
        "context_relevancy": [],
        "context_relevancy_top3": [],
        "context_relevancy_max": [],
        "evidence_recall": [],
        "evidence_recall_full": [],
        "evidence_recall_corrob": []
    }
    detailed_results = [] if detailed_output else None
    chunk_records = []
    
    ids = dataset["id"]
    questions = dataset["question"]
    contexts_list = dataset["contexts"]
    evidences = dataset["evidences"]

    total_samples = len(questions)
    print(f"\nStarting evaluation of {total_samples} samples...")
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def evaluate_with_semaphore(i):
        async with semaphore:
            sample_metrics, pieces, recall_matrix = await evaluate_sample(
                question=questions[i],
                contexts=contexts_list[i],
                evidences=evidences[i],
                llm=llm,
                embeddings=embeddings
            )
            chunk_record = {
                "id": ids[i],
                "pieces": pieces,
                "context_relevancy": sample_metrics["context_relevancy"],
                "context_relevancy_top3": sample_metrics["context_relevancy_top3"],
                "context_relevancy_max": sample_metrics["context_relevancy_max"],
                "evidence_recall_matrix": recall_matrix,
            }
            return {
                "id": ids[i],
                "question": questions[i],
                "contexts": contexts_list[i],
                "evidences": evidences[i],
                "metrics": sample_metrics,
                "_chunk_record": chunk_record,
            }

    tasks = [evaluate_with_semaphore(i) for i in range(total_samples)]
    completed = 0
    
    for future in asyncio.as_completed(tasks):
        try:
            result = await future
            metrics_dict = result["metrics"]
            for metric, score in metrics_dict.items():
                if isinstance(score, (int, float)) and not np.isnan(score):
                    results[metric].append(score)
            chunk_records.append(result["_chunk_record"])
            if detailed_output and detailed_results is not None:
                detailed_results.append({
                    "id": result["id"],
                    "question": result["question"],
                    "contexts": result["contexts"],
                    "evidences": result["evidences"],
                    "metrics": metrics_dict,
                })
            completed += 1
            print(f"✅ Completed sample {completed}/{total_samples} - {(completed/total_samples)*100:.1f}%")
        except Exception as e:
            print(f"❌ Sample failed: {e}")
            completed += 1

    avg_results = {
        "context_relevancy": np.nanmean(results["context_relevancy"]),
        "context_relevancy_top3": np.nanmean(results["context_relevancy_top3"]),
        "context_relevancy_max": np.nanmean(results["context_relevancy_max"]),
        "evidence_recall": np.nanmean(results["evidence_recall"]),
        "evidence_recall_full": np.nanmean(results["evidence_recall_full"]),
        "evidence_recall_corrob": np.nanmean(results["evidence_recall_corrob"])
    }

    output = {"average_scores": avg_results, "chunks": chunk_records}
    if detailed_output:
        output["detailed"] = detailed_results
    return output


async def evaluate_sample(
    question: str,
    contexts: List[str],
    evidences: List[str],
    llm: Any,
    embeddings: Embeddings
) -> tuple[Dict[str, float], List[List[float]], List[List[Any]]]:
    """Evaluate retrieval metrics for a single sample, returning metrics, per-piece chunk scores, and the recall verdict matrix."""
    relevance_task = compute_context_relevance_detailed(question, contexts, evidences, llm)
    recall_task = compute_evidence_recall_detailed(question, contexts, evidences, llm)

    (relevance_score, pieces), (recall_score, recall_matrix) = await asyncio.gather(relevance_task, recall_task)

    print(f"Relevance Score: {relevance_score}, Recall Score: {recall_score}")

    return {
        "context_relevancy": relevance_score,
        "context_relevancy_top3": aggregate_topk(pieces),
        "context_relevancy_max": aggregate_max(pieces),
        "evidence_recall": recall_score,
        "evidence_recall_full": aggregate_any(recall_matrix),
        "evidence_recall_corrob": aggregate_corrob(recall_matrix)
    }, pieces, recall_matrix

async def main(args: argparse.Namespace):
    """Main retrieval evaluation function"""
    if args.mode == "API":
        # Check API key
        if not os.getenv("LLM_API_KEY"):
            raise ValueError("LLM_API_KEY environment variable is not set")
        
        # Initialize models
        # Wrap API key in SecretStr to satisfy type hints
        from pydantic import SecretStr
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_API_KEY environment variable is not set")
        llm = ChatOpenAI(
            model=args.model,
            base_url=args.base_url,
            api_key=SecretStr(api_key),
            temperature=0.0,
            max_retries=3,
            timeout=args.timeout,
            model_kwargs={
                "top_p": 1,
                "seed": SEED,
                "presence_penalty": 0,
                "frequency_penalty": 0
            }
        )
        
        embedding = None

    elif args.mode == "ollama":
        ollama_client = OllamaClient(base_url=args.base_url)
        llm = OllamaWrapper(
            ollama_client,
            args.model,
            default_options={
                "temperature": 0.0,
                "top_p": 1,
                "num_ctx": 32768,
                "seed": SEED
            }
        )
        ollama_embeddings = OllamaEmbeddings(
            model=args.embedding_model,
            base_url=args.base_url
        )
        embedding = LangchainEmbeddingsWrapper(embeddings=ollama_embeddings)
        
    else:
        raise ValueError(f"Invalid mode: {args.mode}")

    # Load evaluation data
    print(f"Loading evaluation data from {args.data_file}...")
    with open(args.data_file, 'r') as f:
        file_data = json.load(f)  # List of question items
    
    # Group data by question type
    grouped_data = {}
    for item in file_data:
        q_type = item.get("question_type", "Uncategorized")
        if q_type not in grouped_data:
            grouped_data[q_type] = []
        grouped_data[q_type].append(item)
    
    all_results = {}
    all_chunk_records = []
    
    # Evaluate each question type
    for question_type in list(grouped_data.keys()):
        print(f"\n{'='*50}")
        print(f"Evaluating question type: {question_type}")
        print(f"{'='*50}")
        
        # Prepare data from grouped items
        group_items = grouped_data[question_type]

        ids = [item['id'] for item in group_items]
        questions = [item['question'] for item in group_items]
        evidences = [item['evidence'] for item in group_items]
        contexts = [item['context'] for item in group_items]
        
        # Create dataset
        data = {
            "id": ids,
            "question": questions,
            "contexts": contexts,
            "evidences": evidences
        }
        dataset = Dataset.from_dict(data)
        
        # If sample
        if args.num_samples:
            dataset = dataset.select([i for i in list(range(args.num_samples))])
        
        # Perform evaluation
        results = await evaluate_dataset(
            dataset=dataset,
            llm=llm,
            embeddings=embedding,
            detailed_output=args.detailed_output,
            max_concurrent=args.max_concurrent
        )
        
        if args.detailed_output:
            all_results[question_type] = {
                "average_scores": results["average_scores"],
                "detailed": results["detailed"],
            }
        else:
            all_results[question_type] = results["average_scores"]
        for chunk_record in results["chunks"]:
            chunk_record["question_type"] = question_type
            all_chunk_records.append(chunk_record)
        print(f"\nResults for {question_type}:")
        for metric, score in results["average_scores"].items():
            print(f"  {metric}: {score:.4f}")
            
    # Save final results
    if args.output_file:
        print(f"\nSaving results to {args.output_file}...")
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
        with open(args.output_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        chunks_path = os.path.join(
            os.path.dirname(args.output_file),
            os.path.splitext(os.path.basename(args.output_file))[0] + "_chunks.jsonl",
        )
        with open(chunks_path, "w") as f:
            f.writelines(json.dumps(record) + "\n" for record in all_chunk_records)
        print(f"\nSaved chunk scores to {chunks_path}...")

    await llm.close() if args.mode == "ollama" else None
    print('\nEvaluation complete.')

if __name__ == "__main__":
    # Create argument parser
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval performance",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Add command-line arguments
    parser.add_argument(
        "--mode", 
        required=True,
        choices=["API", "ollama"],
        type=str,
        default="API",
        help="Use API or ollama for LLM"
    )

    parser.add_argument(
        "--model", 
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model to use for evaluation"
    )
    
    parser.add_argument(
        "--base_url", 
        type=str,
        default="https://api.openai.com/v1",
        help="Base URL for the OpenAI API"
    )
    
    parser.add_argument(
        "--embedding_model", 
        type=str,
        default="BAAI/bge-large-en-v1.5",
        help="HuggingFace model for embeddings"
    )
    
    parser.add_argument(
        "--data_file", 
        type=str,
        required=True,
        help="Path to JSON file containing evaluation data"
    )
    
    parser.add_argument(
        "--output_file", 
        type=str,
        default="retrieval_results.json",
        help="Path to save evaluation results"
    )
    
    parser.add_argument(
        "--num_samples", 
        type=int,
        default=None,
        help="Number of samples per question type to evaluate (optional)"
    )

    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=16,
        help="Maximum concurrent samples to evaluate"
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--detailed_output",
        action="store_true",
        help="Whether to include detailed output"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Run the main function
    asyncio.run(main(args))

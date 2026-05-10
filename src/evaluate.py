import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from datasets import Dataset
from src.llm_generator import create_rag_pipeline

def generate_evaluation_dataset(test_data, pipeline):
    print(f"[INFO] Generating predictions for {len(test_data)} test questions...")
    
    # Updated RAGAS expected keys: question, answer, contexts, ground_truth
    data = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    
    for item in test_data:
        q = item["question"]
        result = pipeline.invoke({"query": q})
        answer = result["result"]
        
        # Extract page content from the source documents
        contexts = [doc.page_content for doc in result["source_documents"]]
        
        data["question"].append(q)
        data["answer"].append(answer)
        data["contexts"].append(contexts)
        data["ground_truth"].append(item.get("ground_truth", ""))
        
    return Dataset.from_dict(data)

def run_evaluation():
    # Example ground truth/evaluation setup mapping questions to exact ground truths
    test_data = [
        {
            "question": "What was Apple's total net sales in 2023?",
            "ground_truth": "Apple's total net sales in 2023 were $383.29 billion."
        },
        {
            "question": "What are the key risk factors mentioned regarding supply chain?",
            "ground_truth": "Key risk factors include reliance on third-party manufacturing, components, and logistics providers, heavily concentrated in specific geographic regions."
        },
        {
            "question": "How much did the company spend on Research and Development?",
            "ground_truth": "The company spent $29.92 billion on Research and Development."
        }
    ]
    
    print("[INFO] Setting up RAG Pipeline for evaluation...")
    pipeline = create_rag_pipeline()
    
    try:
        eval_dataset = generate_evaluation_dataset(test_data, pipeline)
        
        print("[INFO] Running RAGAS Evaluation Metrics...")
        print("(Testing for ~35% context relevance boost and ~20% hallucination reduction - represented by Faithfulness)")
        
        # Run evaluation
        result = evaluate(
            eval_dataset,
            metrics=[
                context_precision,
                context_recall,
                faithfulness,       # Opposite of Hallucinations
                answer_relevancy,
            ]
        )
        
        df = result.to_pandas()
        print("\\n=== RAGAS EVALUATION METRICS ===")
        print(df.mean(numeric_only=True))
        print("=================================")
        
        # Save results
        df.to_csv("ragas_evaluation_results.csv", index=False)
        print("[SUCCESS] Evaluation results saved to ragas_evaluation_results.csv")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[ERROR] Evaluation failed: {e}")

if __name__ == "__main__":
    run_evaluation()

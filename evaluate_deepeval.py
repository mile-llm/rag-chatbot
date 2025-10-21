# evaluate_deepeval.py
from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    HallucinationMetric
)
from deepeval.test_case import LLMTestCase
from rag_pipeline import ResearchPaperRAG
import json
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def evaluate_with_deepeval(rag_system: ResearchPaperRAG, ground_truth_path="ground_truth.json"):
    """Evaluate RAG system using DeepEval"""
    
    # Load ground truth
    with open(ground_truth_path, 'r') as f:
        ground_truth = json.load(f)
    
    # Initialize metrics
    answer_relevancy = AnswerRelevancyMetric(threshold=0.7)
    faithfulness = FaithfulnessMetric(threshold=0.7)
    contextual_precision = ContextualPrecisionMetric(threshold=0.7)
    contextual_recall = ContextualRecallMetric(threshold=0.7)
    hallucination = HallucinationMetric(threshold=0.5)
    
    test_cases = []
    
    # Generate test cases
    for item in ground_truth:
        question = item['question']
        result = rag_system.query(question)
        
        retrieval_context = [doc.page_content for doc in result['source_documents']]
        
        test_case = LLMTestCase(
            input=question,
            actual_output=result['answer'],
            expected_output=item['ground_truth'],
            retrieval_context=retrieval_context
        )
        
        test_cases.append(test_case)
        print(f"Created test case: {question[:50]}...")
    
    # Evaluate each test case
    results = []
    
    for i, test_case in enumerate(test_cases):
        print(f"\n=== Evaluating Test Case {i+1}/{len(test_cases)} ===")
        
        metrics_results = {}
        
        # Answer Relevancy
        answer_relevancy.measure(test_case)
        metrics_results['answer_relevancy'] = answer_relevancy.score
        print(f"Answer Relevancy: {answer_relevancy.score:.4f}")
        
        # Faithfulness
        faithfulness.measure(test_case)
        metrics_results['faithfulness'] = faithfulness.score
        print(f"Faithfulness: {faithfulness.score:.4f}")
        
        # Contextual Precision
        contextual_precision.measure(test_case)
        metrics_results['contextual_precision'] = contextual_precision.score
        print(f"Contextual Precision: {contextual_precision.score:.4f}")
        
        # Contextual Recall
        contextual_recall.measure(test_case)
        metrics_results['contextual_recall'] = contextual_recall.score
        print(f"Contextual Recall: {contextual_recall.score:.4f}")
        
        # Hallucination
        hallucination.measure(test_case)
        metrics_results['hallucination'] = hallucination.score
        print(f"Hallucination Score: {hallucination.score:.4f}")
        
        results.append({
            'question': test_case.input,
            'metrics': metrics_results
        })
    
    # Calculate averages
    avg_results = {
        'answer_relevancy': sum(r['metrics']['answer_relevancy'] for r in results) / len(results),
        'faithfulness': sum(r['metrics']['faithfulness'] for r in results) / len(results),
        'contextual_precision': sum(r['metrics']['contextual_precision'] for r in results) / len(results),
        'contextual_recall': sum(r['metrics']['contextual_recall'] for r in results) / len(results),
        'hallucination': sum(r['metrics']['hallucination'] for r in results) / len(results),
    }
    
    print("\n=== DeepEval Average Results ===")
    for metric, score in avg_results.items():
        print(f"{metric}: {score:.4f}")
    
    # Save results
    with open('deepeval_results.json', 'w') as f:
        json.dump({'individual': results, 'averages': avg_results}, f, indent=2)
    
    return results, avg_results

if __name__ == "__main__":
    rag = ResearchPaperRAG()
    rag.load_vectorstore()
    rag.setup_qa_chain()
    
    results, avg_results = evaluate_with_deepeval(rag)
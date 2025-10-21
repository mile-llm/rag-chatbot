# main.py
import os
from collect_papers import collect_papers
from rag_pipeline import ResearchPaperRAG
from generate_ground_truth import create_ground_truth_qa
from evaluate_ragas import evaluate_with_ragas
from evaluate_deepeval import evaluate_with_deepeval

def main():
    # Set API key
    os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY")

    # Step 1: Collect papers
    print("=== Step 1: Collecting Papers ===")
    papers = collect_papers(
        query="Large Language Models OR Transformers OR BERT OR GPT",
        max_results=15
    )
    
    # Step 2: Process papers and create vector store
    print("\n=== Step 2: Processing Papers ===")
    rag = ResearchPaperRAG()
    pdf_paths = [p['pdf_path'] for p in papers]
    rag.process_pdfs(pdf_paths)
    
    # Step 3: Setup QA chain
    print("\n=== Step 3: Setting up QA Chain ===")
    rag.setup_qa_chain()
    
    # Step 4: Create ground truth
    print("\n=== Step 4: Creating Ground Truth ===")
    ground_truth = create_ground_truth_qa()
    
    # Step 5: Test queries
    print("\n=== Step 5: Testing Queries ===")
    test_questions = [
        "What RAG system would you recommend for a finance project??",
        " what is agentic rag?",
        "What is BERT?"
    ]
    
    for q in test_questions:
        result = rag.query(q)
        print(f"\nQ: {q}")
        print(f"A: {result['answer'][:200]}...")
    
    # Step 6: Evaluate with RAGAS
    print("\n=== Step 6: RAGAS Evaluation ===")
    ragas_results = evaluate_with_ragas(rag)
    
    # Step 7: Evaluate with DeepEval
    print("\n=== Step 7: DeepEval Evaluation ===")
    deepeval_results, avg_results = evaluate_with_deepeval(rag)
    
    print("\n=== Pipeline Complete! ===")
    print("Run 'python demo.py' to launch the Gradio interface")

if __name__ == "__main__":
    main()
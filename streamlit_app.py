import os
import json
from typing import List

import streamlit as st
import importlib.util
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Import the pipeline (file is named rag_pipline.py in this project). If direct import
# doesn't expose the class due to environment/import quirks, fall back to loading by path.
try:
    from rag_pipline import ResearchPaperRAG  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001 - fall back to path-based import
    _path = os.path.join(os.path.dirname(__file__), "rag_pipline.py")
    _spec = importlib.util.spec_from_file_location("rag_pipline", _path)
    if _spec and _spec.loader:
        _module = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_module)  # type: ignore[arg-type]
        ResearchPaperRAG = getattr(_module, "ResearchPaperRAG")  # type: ignore[assignment]
    else:
        raise ImportError("Unable to load ResearchPaperRAG from rag_pipline.py")


def list_pdf_paths(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    return [
        os.path.join(directory, filename)
        for filename in sorted(os.listdir(directory))
        if filename.lower().endswith(".pdf")
    ]


def initialize_rag(pdf_dir: str, force_rebuild: bool = False) -> ResearchPaperRAG:
    pdf_paths = list_pdf_paths(pdf_dir)
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in '{pdf_dir}'.")

    rag = ResearchPaperRAG(persist_directory="./chroma_db")

    # Force rebuild if requested or if no persisted DB exists
    if force_rebuild or not (os.path.isdir(rag.persist_directory) and os.listdir(rag.persist_directory)):
        # Remove old database
        if os.path.isdir(rag.persist_directory):
            import shutil
            shutil.rmtree(rag.persist_directory)
        
        # Show progress for PDF processing
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(current, total, filename):
            progress = current / total
            progress_bar.progress(progress)
            status_text.text(f"Processing {filename}... ({current}/{total})")
        
        # Process PDFs with progress updates
        rag.process_pdfs_with_progress(pdf_paths, update_progress)
        
        # Clear progress indicators
        progress_bar.empty()
        status_text.empty()
    else:
        rag.load_vectorstore()

    rag.setup_qa_chain()
    return rag


def format_sources(source_documents: List) -> str:
    parts: List[str] = []
    for idx, doc in enumerate(source_documents):
        filename = doc.metadata.get("filename", os.path.basename(doc.metadata.get("source", "unknown")))
        snippet = doc.page_content[:400].replace("\n", " ")
        parts.append(f"Source {idx + 1}: {filename}\n{snippet}...")
    return "\n\n".join(parts)


def load_ground_truth():
    """Load ground truth Q&A pairs"""
    try:
        with open('ground_truth.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        st.warning("Ground truth file not found. Please run the evaluation first.")
        return []

def calculate_simple_accuracy(generated_answer, ground_truth_answer):
    """Calculate accuracy using multiple similarity metrics"""
    import re
    from difflib import SequenceMatcher
    
    # Clean and normalize text
    def clean_text(text):
        return re.sub(r'[^\w\s]', '', text.lower())
    
    gen_clean = clean_text(generated_answer)
    gt_clean = clean_text(ground_truth_answer)
    
    if len(gt_clean) == 0:
        return 0.0
    
    # Method 1: Word overlap with stemming
    gen_words = set(gen_clean.split())
    gt_words = set(gt_clean.split())
    word_overlap = len(gen_words.intersection(gt_words)) / len(gt_words) if len(gt_words) > 0 else 0
    
    # Method 2: Sequence similarity
    sequence_similarity = SequenceMatcher(None, gen_clean, gt_clean).ratio()
    
    # Method 3: Key phrase matching (expanded list)
    key_phrases = [
        'rag', 'retrieval', 'augmented', 'generation', 'transformer', 'attention', 
        'bert', 'gpt', 'llm', 'language model', 'neural network', 'deep learning',
        'machine learning', 'artificial intelligence', 'nlp', 'natural language',
        'encoder', 'decoder', 'embedding', 'vector', 'similarity', 'search',
        'query', 'context', 'document', 'knowledge', 'fine-tuning', 'pre-training'
    ]
    gen_has_key_phrases = sum(1 for phrase in key_phrases if phrase in gen_clean)
    gt_has_key_phrases = sum(1 for phrase in key_phrases if phrase in gt_clean)
    key_phrase_score = gen_has_key_phrases / gt_has_key_phrases if gt_has_key_phrases > 0 else 0
    
    # Method 4: Length similarity (answers should be similar length)
    length_ratio = min(len(gen_clean), len(gt_clean)) / max(len(gen_clean), len(gt_clean)) if max(len(gen_clean), len(gt_clean)) > 0 else 0
    
    # Method 5: Technical term matching
    technical_terms = ['architecture', 'mechanism', 'algorithm', 'framework', 'model', 'system', 'approach', 'method', 'technique']
    gen_tech_terms = sum(1 for term in technical_terms if term in gen_clean)
    gt_tech_terms = sum(1 for term in technical_terms if term in gt_clean)
    tech_term_score = gen_tech_terms / gt_tech_terms if gt_tech_terms > 0 else 0
    
    # Weighted combination with more emphasis on sequence similarity
    final_score = (
        word_overlap * 0.25 + 
        sequence_similarity * 0.35 + 
        key_phrase_score * 0.20 + 
        length_ratio * 0.10 + 
        tech_term_score * 0.10
    )
    
    # Bonus for high sequence similarity
    if sequence_similarity > 0.7:
        final_score = min(final_score * 1.2, 1.0)
    
    return min(final_score, 1.0)  # Cap at 1.0

def evaluate_accuracy():
    """Evaluate accuracy by comparing generated answers with ground truth"""
    if st.session_state.rag is None:
        st.error("Please initialize the RAG system first.")
        return
    
    ground_truth = load_ground_truth()
    if not ground_truth:
        return
    
    st.subheader("Accuracy Evaluation")
    st.write(f"Evaluating {len(ground_truth)} questions...")
    
    results = []
    progress_bar = st.progress(0)
    
    for i, item in enumerate(ground_truth):
        question = item['question']
        expected_answer = item['answer']
        
        try:
            # Generate answer using RAG
            result = st.session_state.rag.query(question)
            generated_answer = result['answer']
            
            # Calculate accuracy
            accuracy = calculate_simple_accuracy(generated_answer, expected_answer)
            
            results.append({
                'question': question,
                'expected': expected_answer,
                'generated': generated_answer,
                'accuracy': accuracy
            })
            
            progress_bar.progress((i + 1) / len(ground_truth))
            
        except Exception as e:
            st.error(f"Error processing question {i+1}: {str(e)}")
            continue
    
    # Display results
    if results:
        avg_accuracy = sum(r['accuracy'] for r in results) / len(results)
        
        # Additional metrics
        high_accuracy = sum(1 for r in results if r['accuracy'] > 0.7)
        medium_accuracy = sum(1 for r in results if 0.4 <= r['accuracy'] <= 0.7)
        low_accuracy = sum(1 for r in results if r['accuracy'] < 0.4)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Average Accuracy", f"{avg_accuracy:.2%}")
        with col2:
            st.metric("Total Questions", len(results))
        with col3:
            st.metric("High Accuracy (>70%)", high_accuracy)
        with col4:
            st.metric("Low Accuracy (<40%)", low_accuracy)
        
        # Accuracy distribution
        # st.subheader("Accuracy Distribution")
        # accuracy_scores = [r['accuracy'] for r in results]
        # st.bar_chart({f"Q{i+1}": score for i, score in enumerate(accuracy_scores)})
        
        # Detailed results table
        st.subheader("Detailed Results")
        
        for i, result in enumerate(results):
            with st.expander(f"Question {i+1}: {result['question'][:50]}... (Accuracy: {result['accuracy']:.2%})"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Expected Answer:**")
                    st.write(result['expected'])
                
                with col2:
                    st.write("**Generated Answer:**")
                    st.write(result['generated'])
                
                st.write(f"**Accuracy Score:** {result['accuracy']:.2%}")

def main() -> None:
    st.set_page_config(page_title="RAG Chatbot (rag_papers)", page_icon="", layout="wide")
    st.title(" RAG Chatbot")
    st.caption("Using PDFs from the 'rag_papers' folder")

    # Ensure API key is set (Streamlit cloud-safe pattern)
    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        st.error("OPENAI_API_KEY not found in environment. Please check your .env file or set the environment variable.")
        st.stop()

    pdf_dir = "rag_papers"

    with st.sidebar:
        st.header("Index")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Build / Load Index", type="primary"):
                try:
                    st.session_state.rag = initialize_rag(pdf_dir)
                    st.success("Vector index is ready.")
                except Exception as exc:  # noqa: BLE001 - show to user
                    st.error(f"Database error: {str(exc)}")
        with col2:
            if st.button(" Rebuild", help="Force rebuild with improved settings"):
                try:
                    st.session_state.rag = initialize_rag(pdf_dir, force_rebuild=True)
                    st.success("Vector index rebuilt with improved settings!")
                except Exception as exc:  # noqa: BLE001 - show to user
                    st.error(f"Database error: {str(exc)}")

        with st.expander("Available PDFs", expanded=True):
            pdfs = list_pdf_paths(pdf_dir)
            if not pdfs:
                st.write("No PDFs found.")
            else:
                for p in pdfs:
                    st.write(os.path.basename(p))

    # Lazy init: try loading on first query if not already initialized
    if "rag" not in st.session_state:
        st.session_state.rag = None

    # Create tabs for different functionalities
    tab1, tab2 = st.tabs(["🤖 Chat", " Accuracy Evaluation"])
    
    with tab1:
        question = st.text_input("Ask a question about the papers:", placeholder="What is the transformer architecture?")
        ask = st.button("Ask")

        if ask:
            if st.session_state.rag is None:
                try:
                    st.session_state.rag = initialize_rag(pdf_dir)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                    return

            if not question.strip():
                st.info("Please enter a question.")
                return

            with st.spinner("Retrieving and generating answer..."):
                try:
                    result = st.session_state.rag.query(question)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                    return

            st.subheader("Answer")
            st.write(result["answer"])  # model-formatted answer

            with st.expander("Sources"):
                st.code(format_sources(result["source_documents"]))
    
    with tab2:
        if st.button("Run Accuracy Evaluation", type="primary"):
            evaluate_accuracy()


if __name__ == "__main__":
    main()



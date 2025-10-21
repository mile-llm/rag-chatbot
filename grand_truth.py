# generate_ground_truth.py
import json
from typing import List, Dict

def create_ground_truth_qa() -> List[Dict]:
    """Create ground truth Q&A pairs for evaluation"""
    
    GROUND_TRUTH_QA = [
    {
        "question": "What are the key limitations of existing RAG systems that LightRAG aims to address?",
        "answer": "Existing RAG systems have limitations such as a reliance on flat data representations, which restricts their ability to understand intricate relationships, and a lack of contextual awareness, which can result in fragmented answers."
    },
    {
        "question": "Describe the dual-level retrieval strategy employed by the LightRAG framework.",
        "answer": "LightRAG's dual-level retrieval strategy consists of low-level retrieval and high-level retrieval. Low-level retrieval focuses on precise information about specific entities and their relationships, while high-level retrieval encompasses broader topics and themes."
    },
    {
        "question": "What modalities are included in the scope of multimodal retrieval-augmented generation according to the survey 'Retrieving Multimodal Information for Augmented Generation'?",
        "answer": "The survey includes all modalities with formats different from natural language, such as image, code, structured knowledge (like tables and knowledge graphs), audio, and video."
    },
    {
        "question": "What is the primary purpose of the RAG-based preference fine-tuning (RAG-PT) component in the MMED-RAG system?",
        "answer": "The RAG-based preference fine-tuning (RAG-PT) approach is designed to mitigate two types of misalignment in Medical Large Vision-Language Models: cross-modality misalignment and overall misalignment with the ground truth."
    },
    {
        "question": "What two primary metrics are used to evaluate system performance on the 'Summary of a Haystack' (SummHay) task?",
        "answer": "The evaluation protocol for the SummHay task scores system outputs based on two main aspects: Coverage and Citation."
    },
    {
        "question": "What is the core concept of the Speculative RAG framework?",
        "answer": "Speculative RAG is a framework that uses a smaller, specialist Language Model to produce multiple draft answers in parallel from different subsets of retrieved documents. A larger, generalist Language Model then efficiently assesses these drafts to select the best one."
    }
]
    
    with open('ground_truth.json', 'w') as f:
        json.dump(GROUND_TRUTH_QA, f, indent=2)
    
    return GROUND_TRUTH_QA

if __name__ == "__main__":
    gt = create_ground_truth_qa()
    print(f"Created {len(gt)} ground truth Q&A pairs")
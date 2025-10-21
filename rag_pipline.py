from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import os
from typing import List
import json


class ResearchPaperRAG:
    def __init__(self,
                 persist_directory: str = "./chroma_db",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
        )
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.llm = None

    def process_pdfs(self, pdf_paths: List[str], chunk_size: int = 800, chunk_overlap: int = 150):
        documents = []
        for pdf_path in pdf_paths:
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = pdf_path
                doc.metadata["filename"] = os.path.basename(pdf_path)
            documents.extend(docs)
            print(f"Processed: {pdf_path}")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        splits = text_splitter.split_documents(documents)
        print(f"Created {len(splits)} chunks from {len(documents)} pages")

        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
        )
        print(f"Vector store created and persisted to {self.persist_directory}")
        return splits

    def process_pdfs_with_progress(self, pdf_paths: List[str], progress_callback=None, chunk_size: int = 800, chunk_overlap: int = 150):
        """Process PDFs with progress callback for Streamlit"""
        documents = []
        total_files = len(pdf_paths)
        
        for i, pdf_path in enumerate(pdf_paths):
            if progress_callback:
                progress_callback(i, total_files, os.path.basename(pdf_path))
            
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = pdf_path
                doc.metadata["filename"] = os.path.basename(pdf_path)
            documents.extend(docs)
            print(f"Processed: {pdf_path}")

        if progress_callback:
            progress_callback(total_files, total_files, "Creating chunks...")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        splits = text_splitter.split_documents(documents)
        print(f"Created {len(splits)} chunks from {len(documents)} pages")

        if progress_callback:
            progress_callback(total_files, total_files, "Creating vector store...")

        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
        )
        print(f"Vector store created and persisted to {self.persist_directory}")
        return splits

    def load_vectorstore(self) -> None:
        if not os.path.exists(self.persist_directory):
            raise FileNotFoundError(f"Vector store directory '{self.persist_directory}' not found")
        
        try:
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
            )
            print("Vector store loaded")
        except Exception as e:
            print(f"Error loading vector store: {e}")
            raise Exception(f"Failed to load vector store: {e}")

    def setup_qa_chain(self, llm_model: str = "gpt-3.5-turbo", temperature: float = 0):
        self.llm = ChatOpenAI(model_name=llm_model, temperature=temperature)
        print("QA chain setup complete")

    def expand_query(self, question: str):
        """Expand query with synonyms and related terms"""
        # Simple query expansion with domain-specific terms
        expansions = {
            'rag': ['retrieval augmented generation', 'retrieval-augmented generation'],
            'transformer': ['attention mechanism', 'self-attention', 'neural network'],
            'bert': ['bidirectional encoder', 'pre-trained model'],
            'gpt': ['generative pre-trained transformer', 'language model'],
            'llm': ['large language model', 'language model'],
            'attention': ['self-attention', 'multi-head attention'],
            'embedding': ['vector representation', 'word embedding'],
            'retrieval': ['search', 'finding', 'locating'],
            'generation': ['text generation', 'language generation']
        }
        
        expanded_terms = []
        question_lower = question.lower()
        
        for term, synonyms in expansions.items():
            if term in question_lower:
                expanded_terms.extend(synonyms)
        
        if expanded_terms:
            expanded_query = f"{question} {' '.join(expanded_terms)}"
            return expanded_query
        return question

    def query(self, question: str):
        if self.llm is None:
            raise ValueError("QA chain not setup. Call setup_qa_chain() first")
        if self.vectorstore is None:
            raise ValueError("Vector store not loaded. Call process_pdfs() or load_vectorstore() first")
        
        # Expand query for better retrieval
        expanded_question = self.expand_query(question)
        
        # Hybrid search: semantic + keyword search
        # First, get semantic results
        semantic_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        semantic_docs = semantic_retriever.invoke(expanded_question)
        
        # Then, get keyword-based results using similarity search
        keyword_docs = self.vectorstore.similarity_search(expanded_question, k=4)
        
        # Combine and deduplicate results
        all_docs = semantic_docs + keyword_docs
        seen_content = set()
        docs = []
        for doc in all_docs:
            if doc.page_content not in seen_content:
                docs.append(doc)
                seen_content.add(doc.page_content)
        
        # Limit to top 8 most relevant
        docs = docs[:8]
        
        # Create context from retrieved documents
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create prompt with few-shot examples
        prompt_template = (
            """You are an expert research assistant specializing in AI and machine learning research. Use the following context from research papers to provide a comprehensive and accurate answer to the question.

        # Instructions:
        # - Base your answer strictly on the provided context
        # - Be specific and detailed in your response
        # - Use technical terminology when appropriate
        # - If the context doesn't contain enough information, say "I cannot provide a complete answer"
        # - Structure your answer clearly and logically
        # - Focus on the most relevant information from the context
        # - Use precise technical language from the research papers
        # - Do not start your answer with phrases like 'Based on the provided context' or 'According to the context'
        # - Provide direct, clear answers without unnecessary prefacing

        Example:
        Question: What is the transformer architecture?
        Answer: The transformer architecture is a neural network architecture based on the attention mechanism, introduced in "Attention Is All You Need". It consists of an encoder-decoder structure where the encoder processes input sequences and the decoder generates output sequences. The key innovation is the self-attention mechanism that allows the model to focus on different parts of the input sequence when processing each element.

        Context: {context}

        Question: {question}

        Answer:"""
        )
        
        prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        formatted_prompt = prompt.format(context=context, question=question)
        
        # Get response from LLM
        response = self.llm.invoke(formatted_prompt)
        answer = response.content if hasattr(response, 'content') else str(response)
        
        return {
            "question": question,
            "answer": answer,
            "source_documents": docs,
        }
"""
RAG Engine - Core logic for PDF ingestion and Q&A
Uses: LangChain + ChromaDB + Groq LLM (modern LCEL approach)
"""
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Where ChromaDB will persist the vector index
CHROMA_DIR = str(PROJECT_ROOT / "data" / "chroma_db")


def get_embeddings():
    """Load a local HuggingFace embedding model (no API key needed)."""
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )


def ingest_pdf(pdf_path: str) -> dict:
    """
    Load a PDF, split into chunks, embed and store in ChromaDB.
    Returns a status dict with chunk count.
    """
    # 1. Load PDF pages
    loader = PyPDFLoader(pdf_path)
    pages  = loader.load()

    # 2. Split into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(pages)

    # 3. Embed and store in ChromaDB
    embeddings = get_embeddings()
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )

    return {
        "pages":  len(pages),
        "chunks": len(chunks),
        "status": "ingested"
    }


def answer_question(question: str) -> dict:
    """
    Retrieve relevant chunks from ChromaDB and answer using Groq LLM.
    Returns answer + source page numbers.
    """
    # 1. Load existing vector store
    embeddings = get_embeddings()
    vectordb   = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    # 2. Build retriever (top 4 most relevant chunks)
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # 3. Define prompt template
    prompt = PromptTemplate.from_template("""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough information in the document to answer that."

Context:
{context}

Question: {question}

Answer:""")

    # 4. Load Groq LLM
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL,
        temperature=0.0
    )

    # 5. Helper to format retrieved docs
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 6. Build LCEL chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 7. Run chain
    answer = chain.invoke(question)

    # 8. Get source pages separately
    source_docs = retriever.invoke(question)
    sources = sorted(set(
        doc.metadata.get("page", 0) + 1
        for doc in source_docs
    ))

    return {
        "answer":  answer,
        "sources": sources
    }

import argparse
import hashlib
import os
import sys
import tkinter as tk
from tkinter import filedialog

import pyttsx3
import speech_recognition as sr
from dotenv import load_dotenv
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import pipeline

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "./chroma_db"


def select_pdf() -> str:
    """Open a file dialog to choose a PDF file."""
    root = tk.Tk()
    root.withdraw()
    try:
        pdf_path = filedialog.askopenfilename(
            title="Select your PDF file",
            filetypes=[("PDF Files", "*.pdf")],
        )
    finally:
        root.destroy()

    if not pdf_path:
        print("No file selected. Exiting.")
        sys.exit(0)
    return pdf_path


def hash_file(path: str) -> str:
    """Return a short SHA-256 hash of a file for deduplicated indexing."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()[:16]


def load_and_chunk_pdf(pdf_path: str):
    """Load a PDF, validate extractable text, and split into overlapping chunks."""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    non_empty_docs = [doc for doc in documents if doc.page_content.strip()]

    if not non_empty_docs:
        raise ValueError(
            "No extractable text found in PDF (it may be scanned/image-only)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
    )
    return splitter.split_documents(non_empty_docs)


def get_vector_store(docs, doc_id: str):
    """Create or load a persistent vector store (Pinecone if configured, else Chroma)."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    pinecone_key = os.getenv("PINECONE_API_KEY")

    if pinecone_key:
        from langchain_pinecone import PineconeVectorStore
        from pinecone import Pinecone, ServerlessSpec

        index_name = os.getenv("PINECONE_INDEX", "pdf-voice-chatbot")
        pc = Pinecone(api_key=pinecone_key)

        if not pc.has_index(index_name):
            pc.create_index(
                name=index_name,
                dimension=384,  # all-MiniLM-L6-v2 output dimension
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=os.getenv("PINECONE_CLOUD", "aws"),
                    region=os.getenv("PINECONE_REGION", "us-east-1"),
                ),
            )

        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        namespace_exists = doc_id in stats.get("namespaces", {})

        if namespace_exists:
            print(f"Loaded existing Pinecone namespace '{doc_id}'.")
            return PineconeVectorStore(
                index=index, embedding=embeddings, namespace=doc_id
            )

        print(f"Indexing {len(docs)} chunks into Pinecone namespace '{doc_id}'...")
        return PineconeVectorStore.from_documents(
            docs, embeddings, index_name=index_name, namespace=doc_id
        )

    # Local persistent fallback: Chroma
    collection_name = f"pdf_{doc_id}"
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    if not vector_store.get(limit=1)["ids"]:
        print(f"Indexing {len(docs)} chunks into local Chroma ({collection_name})...")
        vector_store.add_documents(docs)
    else:
        print(f"Loaded existing Chroma index ({collection_name}).")
    return vector_store


def get_llm():
    """Return an Ollama chat model if OLLAMA_MODEL is set, else local Flan-T5."""
    ollama_model = os.getenv("OLLAMA_MODEL")
    if ollama_model:
        from langchain_ollama import ChatOllama

        print(f"Using Ollama model: {ollama_model}")
        return ChatOllama(model=ollama_model, temperature=0)

    print("Using local HuggingFace model: google/flan-t5-base")
    hf_pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=200,
    )
    return HuggingFacePipeline(pipeline=hf_pipe)


def build_rag_chain(vector_store):
    """Build a history-aware retrieval chain with grounded answering."""
    llm = get_llm()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    contextualize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the chat history and latest user question, rewrite the question "
            "so it is standalone. Do not answer it.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer the user's question using ONLY the context below. "
            "If the answer is not in the context, say you don't know.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, qa_chain)


def listen() -> str:
    """Capture a spoken question from the microphone."""
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            print("Listening... speak your question:")
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=15)
        query = recognizer.recognize_google(audio)
        print(f"You said: {query}")
        return query.strip()
    except sr.WaitTimeoutError:
        print("No speech detected (timed out).")
    except sr.UnknownValueError:
        print("Could not understand audio.")
    except sr.RequestError as e:
        print(f"Speech recognition service error: {e}")
    except OSError as e:
        print(f"Microphone error: {e}")
    return ""


def init_tts():
    """Initialize pyttsx3 safely; return None if unavailable."""
    try:
        return pyttsx3.init()
    except Exception as e:
        print(f"TTS unavailable ({e}); continuing in text-only output mode.")
        return None


def speak_text(engine, text: str):
    """Speak text aloud if TTS engine is initialized."""
    if engine is None or not text:
        return
    engine.say(text)
    engine.runAndWait()


def format_sources(context_docs) -> str:
    """Return sorted 1-based page numbers from retrieved chunks."""
    pages = sorted({
        doc.metadata.get("page", 0) + 1
        for doc in context_docs
        if "page" in doc.metadata
    })
    return ", ".join(str(p) for p in pages) if pages else "N/A"


def main():
    parser = argparse.ArgumentParser(description="PDF Voice RAG Chatbot")
    parser.add_argument("--pdf", help="Path to a PDF file (opens file picker if omitted)")
    parser.add_argument("--no-voice", action="store_true", help="Disable TTS output")
    args = parser.parse_args()

    pdf_path = args.pdf or select_pdf()
    doc_id = hash_file(pdf_path)

    docs = load_and_chunk_pdf(pdf_path)
    vector_store = get_vector_store(docs, doc_id)
    rag_chain = build_rag_chain(vector_store)
    tts_engine = None if args.no_voice else init_tts()

    chat_history = []
    print("\nPDF Chatbot Ready! Type a question, press Enter to speak, or type 'exit'.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input == "":
            if args.no_voice:
                continue
            user_input = listen()
            if not user_input:
                continue

        if user_input.lower() in {"exit", "quit"}:
            break

        result = rag_chain.invoke({"input": user_input, "chat_history": chat_history})
        answer = result["answer"].strip()
        sources = format_sources(result.get("context", []))

        print(f"Bot: {answer}")
        print(f"[Sources: pages {sources}]\n")

        chat_history.extend([
            HumanMessage(content=user_input),
            AIMessage(content=answer),
        ])
        chat_history = chat_history[-6:]

        speak_text(tts_engine, answer)


if __name__ == "__main__":
    main()

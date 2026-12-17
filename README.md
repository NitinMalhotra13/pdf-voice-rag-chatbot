# PDF Voice RAG Chatbot

Ask questions about any PDF by **typing or speaking**, and get **spoken answers with exact page citations**.

Built with **LangChain**, **HuggingFace**, **Chroma / Pinecone**, and **Python SpeechRecognition + pyttsx3**, this project implements a complete local Retrieval-Augmented Generation (RAG) pipeline.

---

## How It Works (In Plain English)

Instead of sending a whole PDF to an AI model at once, the chatbot finds only the most relevant paragraphs and answers strictly from them:

```mermaid
flowchart LR
    A["1. Pick a PDF"] --> B["2. Split into 400-char chunks"]
    B --> C["3. Turn chunks into vectors (all-MiniLM-L6-v2)"]
    C --> D["4. Store in Chroma or Pinecone (hashed by SHA-256)"]
    E["5. Ask a question (Voice or Text)"] --> F["6. Rewrite follow-ups using chat history"]
    F --> D
    D --> G["7. Fetch top 2 matching chunks"]
    G --> H["8. Generate grounded answer + page numbers"]
    H --> I["9. Print & speak reply aloud"]
```

1. **Read & Split (`PyPDFLoader` + `RecursiveCharacterTextSplitter`):** Extracts text page-by-page and splits it into 400-character chunks with an 80-character overlap so sentences aren't cut in half mid-thought. Blank or image-only PDFs are caught immediately.
2. **Embed & Store (`all-MiniLM-L6-v2` + Chroma / Pinecone):** Converts each chunk into a 384-dimension vector and saves it in **Chroma** locally (or **Pinecone** if you add an API key).
3. **Skip Re-indexing (SHA-256 Hash):** Hashes the PDF file first. If you open the same PDF again, it loads the existing vector index instead of re-embedding everything.
4. **Understand Follow-Ups (`create_history_aware_retriever`):** Uses the last few turns of chat history to turn follow-up questions (like *"Who built it?"*) into standalone search queries before searching the database.
5. **Grounded Answers & Citations:** Tells the LLM (`google/flan-t5-base` by default, or an **Ollama** model) to answer **only** from the retrieved chunks and prints the exact PDF page numbers used.

---

## Tech Stack

| Part | Tool Used | Why |
| --- | --- | --- |
| **RAG Framework** | LangChain (`create_retrieval_chain`) | Connects retrieval, chat history, and LLM prompts cleanly |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Fast, free, local 384-dim text embeddings |
| **Vector Database** | Chroma (local) / Pinecone (optional cloud) | Stores and searches document vectors persistently |
| **LLM** | `google/flan-t5-base` / Ollama (optional) | Generates answers locally without needing paid API keys |
| **PDF Loader** | `pypdf` (`PyPDFLoader`) | Extracts text and page metadata from PDFs |
| **Voice I/O** | `SpeechRecognition` + `pyttsx3` | Microphone speech-to-text and offline text-to-speech |

---

## Quick Start

### 1. Create a virtual environment & install packages

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Note: The very first run downloads `all-MiniLM-L6-v2` (~90 MB) and `google/flan-t5-base` (~990 MB) from HuggingFace and caches them locally.)*

### 2. Run the chatbot

**Default (file picker + voice enabled):**
```bash
python app.py
```

**Text-only mode with a specific PDF (great for demos on calls):**
```bash
python app.py --pdf path/to/your.pdf --no-voice
```

### 3. Talk to your PDF
- Type a question and press **Enter**, or
- Press **Enter** on a blank line to speak into your microphone, or
- Type `exit` (or `quit`) to close the chat.

---

## Optional: Use Pinecone or Ollama

Copy `.env.example` to `.env` and uncomment whichever option you want:

- **Pinecone (Cloud Vector DB):** Set `PINECONE_API_KEY` (and optionally `PINECONE_INDEX`, `PINECONE_CLOUD`, `PINECONE_REGION`). Each PDF gets its own namespace automatically.
- **Ollama (Stronger Local LLM):** Install [Ollama](https://ollama.com/), pull a model (e.g. `ollama pull llama3.2`), and set `OLLAMA_MODEL=llama3.2` in `.env`.

---

## Project Structure

```text
pdf-voice-rag-chatbot/
├── app.py             # Main RAG + voice chatbot application
├── requirements.txt   # Python dependencies
├── .env.example       # Optional config template for Pinecone & Ollama
├── .gitignore         # Excludes .venv, .env, chroma_db, and cache files
└── README.md          # Project guide
```

---

## Notes & Limitations

- **Scanned PDFs:** `PyPDFLoader` reads embedded text only. Image-only/scanned PDFs will raise an error unless an OCR step (such as Tesseract) is added first.
- **Speech input:** `SpeechRecognition`'s `recognize_google` requires an internet connection, while `pyttsx3` voice output works offline. Use `--no-voice` if you don't have a microphone connected.

## GenAI-Powered AI Tutor (YouTube + PDFs + Questions)

### What it does

- **Inputs**: YouTube lecture, PDF/text docs, and a list of questions
- **Outputs**: Study guide (summary + key points + study Q&A), flashcards, and an interactive RAG-based Q&A over the sources

### Key features

- **Ingestion**: YouTube audio via `yt-dlp`, PDFs parsed with **PyMuPDF**
- **Transcription**: OpenAI **Whisper** (local) for audio
- **RAG**: OpenAI embeddings + **FAISS** vector store
- **LLM generation**: Summaries, study questions, and flashcards with OpenAI Chat models

## Project structure

```
test_agent/
  main.py
  ingestion/
    youtube_downloader.py
    audio_transcriber.py
    pdf_parser.py
  generator/
    study_guide_builder.py
    flashcard_maker.py
  qa/
    embed_store.py
    query_rag.py
  ui/
    app.py   # optional UI (if used)
  data/
    example_video_url.txt
    sample_slide_deck.pdf
    questions.csv
    audio/
    pdf/
    flashcards/
    study_guides/
    qa_sessions/
    vector_stores/
```

## Requirements

- Python 3.12+
- OpenAI API key in `.env`

### Environment and install

```
python -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt

# .env
OPENAI_API_KEY=sk-...
```

### Environment variables (.env)

Create a `.env` file in the project root so the code can load credentials via `dotenv`:

```
# Required
OPENAI_API_KEY=sk-your-openai-key

# Optional: enable LangSmith tracing (useful for debugging chains)
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=lsm_your_langsmith_key

# Optional: work around macOS OpenMP runtime conflicts without editing code
# KMP_DUPLICATE_LIB_OK=TRUE

# Optional: configure OpenAI base URL / org, if needed
# OPENAI_BASE_URL=https://api.openai.com/v1
# OPENAI_ORG=org_...
```

Notes:

- The code calls `load_dotenv()` in components, so variables from `.env` are picked up automatically.
- Whisper runs locally and does not need an API key.
- If you set `KMP_DUPLICATE_LIB_OK=TRUE` here, you may remove the corresponding line in `main.py`.

## Quickstart

Run end-to-end (uses default sample PDF if no args):

```
python main.py
```

Run with your own inputs:

```
# With a YouTube URL (audio downloaded, then transcribed)
python main.py https://www.youtube.com/watch?v=YOUR_VIDEO_ID

# With a PDF file
python main.py /absolute/path/to/your.pdf
```

What happens:

1. PDF text extracted to `data/pdf/`
2. Study guide and flashcards generated
3. Vector store built to enable RAG
4. Questions in `data/questions.csv` are answered and saved
5. A study pack PDF is exported to `data/study_guides/study_pack.pdf`

## Inputs

- **YouTube link**: pass as the first CLI argument to `main.py`, audio saved under `data/audio/`
- **PDF / TXT**: pass a file path; parsed outputs saved under `data/pdf/`
- **Questions**: `data/questions.csv` (first column is the question text)

## Outputs (where to find them)

- **Study guide**: `data/study_guides/complete_guide.json` and `data/study_guides/complete_guide.md`
- **Flashcards**: `data/flashcards/complete_deck.json`, `data/flashcards/complete_deck.tsv` (Anki), `data/flashcards/complete_deck.md`
- **Q&A session (answers to uploaded questions)**: `data/qa_sessions/qa_results.json`
- **Vector store (RAG)**: `data/vector_stores/tutor_kb/`
- **Parsed PDF text**: `data/pdf/<name>.json` and `data/pdf/<name>.txt`
- **Transcripts** (if YouTube used): `data/transcripts/`
- **Study pack (PDF)**: `data/study_guides/study_pack.pdf`

## How it works (components)

- `ingestion/youtube_downloader.py`: downloads best audio via `yt-dlp`
- `ingestion/audio_transcriber.py`: transcribes with Whisper
- `ingestion/pdf_parser.py`: parses with PyMuPDF, normalizes whitespace, saves JSON/TXT
- `qa/embed_store.py`: chunks with `RecursiveCharacterTextSplitter`, embeds with OpenAI `text-embedding-3-small`, stores in FAISS
- `qa/query_rag.py`: builds a retrieval chain (`create_retrieval_chain`) and answers with LLM using retrieved context
- `generator/study_guide_builder.py`: generates summary + study questions
- `generator/flashcard_maker.py`: generates flashcards (general + concept)
- `export/pdf_packager.py`: packages summary, flashcards, and Q&A into a single PDF study pack

## Configuration

- Chat model: `gpt-4o-mini` (see `QueryRAG`, `StudyGuideBuilder`, `FlashcardMaker`)
- Embedding model: `text-embedding-3-small` (`EmbedStore`)
- Chunking: `chunk_size=1000`, `chunk_overlap=200` (`EmbedStore`)
- Flashcards: default creates ~25 cards (15 general + 10 concept). Change `num_cards` in `main.py` when calling `create_flashcard_deck` to force exactly 10.

## Example flows

### A. Only PDF + questions

```
python main.py /path/to/notes.pdf
```

Outputs appear under `data/study_guides`, `data/flashcards`, `data/qa_sessions`.

### B. YouTube + PDF + questions

```
python main.py https://youtu.be/VIDEO_ID
# or set youtube_url in code and pass a PDF path
python main.py /path/to/notes.pdf
```

## Re-running Q&A only (faster)

If the vector store already exists (`data/vector_stores/tutor_kb/`):

```python
from main import TutorAssistant
tutor = TutorAssistant()
tutor.rag_system.load_knowledge_base("tutor_kb")
questions = tutor.load_questions("data/questions.csv")
tutor.answer_questions(questions)
```

## Exporting a study pack programmatically

If you want to (re)generate the study pack PDF directly:

```python
from export.pdf_packager import PDFPackager

pack = PDFPackager()
pack.create_study_pack(
    output_filename="study_pack.pdf",
    study_guide_json="data/study_guides/complete_guide.json",
    flashcards_json="data/flashcards/complete_deck.json",
    qa_results_json="data/qa_sessions/qa_results.json",
)
```

## Troubleshooting

- OpenMP error (macOS): we set `KMP_DUPLICATE_LIB_OK=TRUE` in `main.py` to avoid crashes when multiple OpenMP runtimes are present.
- Stale QA results: delete `data/qa_sessions/qa_results.json` and re-run.
- No answers: ensure `OPENAI_API_KEY` is set and `data/vector_stores/tutor_kb/` exists or rebuild via the pipeline.
- Prompt/chain mismatch: code uses `{"input": question}` and reads `result["answer"]` with `result["context"]` for sources.

## Optional UI

If a simple UI is provided in `ui/app.py`, you can try:

```
python ui/app.py
```

(Adjust per the UI code; typically supports file upload and chat over RAG.)

## Notes and limitations

- The “1-page summary” is not strictly enforced; adjust prompts in `StudyGuideBuilder` to constrain length.
- Costs depend on document length (PDF text + transcript) and number of questions.
- This project uses OpenAI services; ensure responsible use and key management.

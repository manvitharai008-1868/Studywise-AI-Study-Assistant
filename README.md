# AI Study Assistant — Learn from Your Notes

## Project introduction

A beginner-friendly Flask study assistant capstone. It includes a responsive student dashboard, a SQLite-backed notes library with PDF upload, source-grounded study tools, interactive quizzes, flashcard decks, document-specific RAG chat, and performance tracking.

> **Current milestone:** students can upload text-based PDFs, generate an AI Smart Learning Overview chapter by chapter, create interactive quizzes and flashcards, chat with selected notes using local sentence-transformer embeddings and FAISS, and explain concepts in beginner, detailed, or exam-preparation styles. All text generation runs on local Ollama models.

## Features

- Flask application factory and configuration loaded from environment variables.
- SQLite initialization for documents, quick summaries and saved learning overviews, topic progress/bookmarks, quizzes, flashcard decks, per-document FAISS indexes/chunks, document-scoped chat messages, revision schedules/history, and topic-performance history. Existing databases are migrated without deleting their records.
- Responsive dashboard with sidebar navigation, dynamic database statistics, recent notes, and quiz results.
- PDF upload with extension, signature, and size validation; unique private filenames; PyMuPDF text extraction; and clear errors for empty, damaged, or image-only PDFs.
- Notes stored in SQLite with title, original filename, upload date, private storage filename, extracted text, total page count, and page-by-page extracted text. PDFs are previewed and downloaded through database-backed Flask routes, not served from the public static directory.
- AI Smart Learning Overview with PDF heading/chapter detection, chapter selection, local RAG source retrieval, subject selection or evidence-checked subject detection, Beginner/Intermediate/Advanced teaching levels, subject-aware explanations and diagram guidance, topics and definitions, source-checked formulas and emphasis evidence, revision priorities, Mermaid diagrams, practice questions, persistent topic progress/bookmarks, and SQLite save/reopen. The original quick-summary option remains available.
- MCQ generation from a selected PDF with 5, 10, or 20 questions and a selectable difficulty, strict structured-response validation, one-question-at-a-time quiz navigation, backend score calculation, answer review, and persistent quiz history.
- Flashcard deck generation from a selected PDF, with concise question/concept fronts, explanatory backs, SQLite persistence, and a responsive flip-card study interface with navigation, shuffle, and progress.
- RAG chat with overlapping text chunks, page-aware extraction, Sentence Transformer embeddings, a separately persisted FAISS index for each document, similarity retrieval, source references, and per-document conversation history.
- Difficult-concept explanations that reuse document-scoped RAG retrieval and the shared Ollama completion client, return five validated study sections, offer note-heading suggestions, and cite retrieved page references.
- Smart Revision builds review schedules from detected PDF and saved-overview topics, records completed reviews and learner feedback, and uses an SM-2-style interval update. Topic-specific flashcards and quizzes are linked to their revision topic.
- Weak Topic Detection associates quiz questions with persistent topic IDs, aggregates correct and incorrect answers across attempts, detects the same missed question across separate quizzes, records performance history, and uses quiz trends plus review feedback to classify topics. A topic remains **More Data Needed** until it has at least three reviewed questions across two quiz attempts; insufficient evidence is never labeled weak.
- AI Video Tutor generates chapter-based teacher scripts with the local Ollama model, renders source-supported Mermaid diagrams into slides, synthesizes English narration with local Piper, and combines slides, narration, and synchronized subtitles into a validated MP4 with FFmpeg. Jobs and private video/subtitle filenames are saved in SQLite; generation progress, failures, and completed lessons are available from the Video Tutor page.
- Learning-overview diagrams render as Mermaid visuals with strict rendering security. Chapter lessons can be downloaded as JSON or printed.
- Quiz performance tracking from saved SQLite attempts, including totals, average and best scores, first-to-latest improvement, recent history, evidence-qualified weak-topic review, a score-trend line chart, and subject averages grouped by source-note title.
- Local Ollama status in the app header, helpful missing-service/model errors, and invalid-response handling. Summary, quiz, flashcard, chat, and explanation prompts use only the selected document text or retrieved excerpts.
- Notes, summary, quiz, flashcard, chat, explanation, and performance pages using Flask template inheritance.
- Responsive Chart.js score-trend and subject-performance charts, dashboard progress visualization, and mobile sidebar/file-drop interactions.
- Tests covering PDF page extraction, chunk overlap, document-scoped FAISS retrieval, chat persistence/fallbacks, quiz scoring and performance aggregation, flashcard persistence, and legacy database migration.

## Technology stack

- **Backend:** Python 3, Flask, Jinja templates
- **Frontend:** HTML, responsive CSS, and vanilla JavaScript
- **Database:** SQLite
- **PDF processing:** PyMuPDF
- **Local text generation:** Ollama (default chat model: `llama3.2:1b`)
- **Local embeddings and vector search:** Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) and FAISS CPU
- **Charts:** Chart.js
- **Optional local video generation:** Piper TTS, FFmpeg (bundled by `imageio-ffmpeg`), Pillow, and Mermaid CLI

## AI and RAG architecture

Uploaded PDFs are checked and their selectable text is extracted page by page with PyMuPDF. The document title, private stored filename, extracted text, and upload date are saved in SQLite. Summaries, MCQs, flashcards, chat, and concept explanations share a local Ollama completion helper. The app contacts only a loopback Ollama URL; no API key or external LLM provider is used. Returned structured data is validated before it is saved or displayed.

Chat with Notes and Explain Concepts use retrieval-augmented generation:

1. Extracted page text is split into 300-word chunks with a 50-word overlap.
2. The configured Sentence Transformer model (`sentence-transformers/all-MiniLM-L6-v2`) embeds the chunks and student query locally. Embeddings are normalized and indexed with FAISS.
3. Each document has a separate FAISS index. The serialized index and chunk/page metadata are stored in SQLite.
4. The query vector retrieves up to four relevant chunks from the selected document. Only those excerpts are sent to the local Ollama model with instructions to stay grounded in the notes.
5. Answers include page references when available. If the retrieved notes do not support an answer, the assistant reports that the information was not found instead of using general knowledge.

The chat model is `llama3.2:1b`, a lightweight model already present on the inspected computer. The separate embedding model is the cached Sentence Transformer above; embedding inference is local and `local_files_only` prevents runtime downloads.

Quiz performance metrics and chart series are calculated from completed quiz attempts in SQLite. Subject averages are grouped by the source document title because the current quiz schema has no separate subject field.

## Project structure

```text
AI_Study_Assistant/
├── app.py                     # Flask app and page routes
├── config.py                  # Environment-based configuration
├── database/
│   ├── db.py                  # SQLite connection and initialization
│   └── schema.sql             # Initial database tables
├── services/
│   ├── pdf_service.py          # PDF text extraction and PDF-specific errors
│   ├── summary_service.py      # Source-grounded, chunked AI summaries
│   ├── learning_overview_service.py # Chapter detection and grounded teacher-style lessons
│   ├── ollama_service.py       # Loopback-only Ollama requests and connection status
│   ├── quiz_service.py         # MCQ generation and structured response validation
│   ├── flashcard_service.py    # Source-grounded flashcard generation and validation
│   ├── rag_service.py          # Chunking, embeddings, FAISS retrieval, and chat answers
│   ├── explanation_service.py  # RAG-grounded concept explanations and validation
│   ├── revision_service.py     # Adaptive spaced-repetition schedules
│   ├── topic_performance_service.py # Evidence thresholds and topic classification
│   └── video_tutor_service.py  # Grounded scripts, Piper narration, slides, subtitles, and MP4 validation
├── static/
│   ├── css/styles.css         # Responsive interface and study-tool styles
│   └── js/                    # Sidebar, upload, quiz, flashcard, chat, and performance charts
├── templates/
│   ├── base.html              # Shared app shell and sidebar
│   ├── dashboard.html         # Database-backed student dashboard
│   ├── notes.html             # PDF upload and document library
│   ├── document_detail.html    # Private PDF preview, page text, and study actions
│   ├── performance.html       # Quiz statistics, charts, and recent history
│   ├── smart_revision.html    # Due topics, revision calendar, and adaptive review actions
│   ├── weak_topics.html       # Quiz-derived topic classification and trends
│   ├── quiz_generator.html    # Quiz settings and generation
│   ├── quiz_play.html         # Interactive quiz (no answer key in client)
│   ├── quiz_result.html       # Score and answer explanations
│   ├── flashcards.html        # Flashcard deck generation and library
│   ├── flashcard_study.html   # Interactive flip-card study page
│   ├── chat_with_notes.html   # Document-scoped RAG conversation
│   ├── explain_concept.html   # Structured difficult-concept explanations
│   └── video_tutor.html       # Local video generation, saved lessons, and player
├── uploads/                   # Local PDF storage (ignored by Git)
├── tests/test_app.py          # Flask and dashboard tests
├── .env.example               # Environment variable template
├── .gitignore
├── requirements.txt
├── requirements-video.txt     # Optional video-generation dependencies
└── README.md
```

## Installation instructions

1. Install Python 3.10 or newer.
2. Open a terminal in this project folder and create a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the app dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Install Ollama from [ollama.com/download](https://ollama.com/download) if it is not already installed. In PowerShell, download the configured chat model:

   ```powershell
   ollama pull llama3.2:1b
   ```

   This computer already has that model installed. For a fresh setup, prepare the local embedding model once (the first download is model weights only; PDF text is not sent to a service):

   ```powershell
   python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
   ```

5. Copy `.env.example` to `.env` and keep `OLLAMA_BASE_URL=http://127.0.0.1:11434`. The default `OLLAMA_CHAT_MODEL=llama3.2:1b` is suitable for this computer's 16 GB RAM and CPU-only Ollama setup. You may set a different model after pulling it locally. Do not bind Ollama to `0.0.0.0`; the app rejects non-loopback Ollama URLs. If no usable `SECRET_KEY` is configured, the app generates an ephemeral key; set your own key to keep sessions valid across restarts.

6. To enable **AI Video Tutor**, install its local-only Python dependencies and Piper English voice:

   ```powershell
   python -m pip install -r requirements-video.txt
   New-Item -ItemType Directory -Force models\piper
   python -m piper.download_voices en_US-lessac-medium --download-dir models\piper
   ```

   Install Node.js LTS from [nodejs.org](https://nodejs.org/en/download), then install Mermaid CLI for source-grounded lesson diagrams:

   ```powershell
   npm install --global @mermaid-js/mermaid-cli
   mmdc --version
   ```

   FFmpeg is supplied by `imageio-ffmpeg`; no separate FFmpeg installation is required. The default configuration uses the downloaded Piper voice, automatically resolves FFmpeg, looks for `mmdc` on `PATH`, and stores MP4s in the private `uploads\generated_videos` directory. You can set `PIPER_MODEL_PATH`, `FFMPEG_BINARY`, `MERMAID_CLI_BINARY`, or `VIDEO_OUTPUT_FOLDER` in `.env` to use different local paths. Mermaid CLI is required when the generated lesson contains a relevant diagram; missing tools are reported instead of producing an incomplete video.

## How to run the application

Start Flask from the project directory:

```powershell
python app.py
```

Open [http://127.0.0.1:5000/dashboard](http://127.0.0.1:5000/dashboard). Use **My Notes** to upload PDFs and the sidebar to visit the other sections.

The upload limit is 16 MB. Only selectable PDF text is extracted; scanned/image-only PDFs need OCR before they can be used. Ollama should be running locally (the Ollama desktop app normally starts its service; otherwise use `ollama serve`). The app header shows whether Ollama and the configured chat model are ready.

To generate a learning overview, open **AI Overview**, select a PDF and chapter, choose a subject (or **Detect automatically**) and an explanation level, then click **Generate Learning Overview**. Automatic subject labels are displayed only when the model can support them with an exact phrase from the notes. The overview, selected subject, and level are saved in SQLite and can be reopened from **Saved learning**. The expandable quick-summary option still supports **Short**, **Medium**, and **Long** summaries.

To create a quiz, open **Quiz Generator**, choose an uploaded PDF, select 5, 10, or 20 questions and a difficulty, then generate and complete the quiz. The selected document text is the sole source; the answer key remains server-side until submission. The app stores the score and answer review in SQLite.

To create a flashcard deck, open **Flashcards**, select a PDF and choose 3–30 cards. Study the saved deck by flipping each card, navigating with Previous/Next, or shuffling the order. The deck is saved with its source document and remains available from **Saved decks**.

To chat with a PDF, open **Chat With Notes**, select one uploaded document, and send a question. On the first question for a document, the app extracts page text, splits it into 300-word chunks with 50-word overlap, loads the already-cached Sentence Transformer model, and builds a FAISS vector index. The index and chunk/page metadata are stored in SQLite separately for each document; subsequent questions reuse that index. Chat history is also scoped to that document. The Ollama model and embeddings run locally.

To explain a concept, open **Explain Concepts**, select a PDF, enter a concept or choose a suggested heading, and select Beginner, Detailed, or Exam preparation. The app retrieves relevant passages from that document with its FAISS index, asks the local Ollama model to produce five structured sections, and displays page references when available. If the selected notes do not support the concept, the app says so rather than filling gaps from general knowledge.

Open a note from **My Notes** or the dashboard to see its details, private PDF preview, extracted text by page, page count, download option, and links to the study tools. Page details for existing uploads are filled from their stored PDFs the first time their detail page is opened.

Open **Smart Revision** to review topics detected from uploaded notes and saved learning overviews. Mark each session Again, Hard, Good, or Easy to update its next date, see what is due, and generate topic-specific flashcards or practice quizzes.

Open **Weak Topic Detection** to review topic-level quiz accuracy and its history. Each generated quiz question is linked to a source-based topic; historic answer reviews are linked safely the first time topic analytics load. A topic is not called weak until it has at least 3 reviewed questions in 2 separate attempts. Improving trends and Strong/Developing results are shown separately, and topics without enough answers remain unclassified. From this page, generate an additional topic quiz, request a source-grounded explanation, or open the topic's revision schedule.

Open **Performance** from the sidebar or dashboard to review quiz totals, average and best scores, recent results, evidence-qualified topics to review, and score change from the first to latest quiz. The line chart uses chronological quiz attempts; the subject bar chart groups results by their source PDF title because quiz records do not have a separate subject field. Charts and history show a friendly empty state until a quiz is completed.

Open **AI Video Tutor**, load an uploaded text-based PDF, select a detected chapter, and choose Beginner, Intermediate, or Advanced. **Generate script & slides** runs Stage 1 using Ollama and Pillow; it does not require Piper or FFmpeg and does not create an MP4. The generated definitions, explanations, examples, revision recap, and visual slides are saved in SQLite and can be reopened under **Saved scripts & slides**. Any diagrams are generated teaching aids grounded in the selected notes, not images extracted from the PDF. Mermaid CLI is needed only if the generated lesson includes a relevant diagram.

For a Stage 1 smoke test, confirm Ollama is running with `ollama list`, install the local video dependencies above, restart Flask, and select an uploaded PDF such as `05_Database Design (1)`. Choose a chapter and learning level, then click **Generate script & slides**. Wait for progress to finish and verify the slide previews and teaching script appear and are available again under **Saved scripts & slides**. Stage 1 remains usable when Piper or FFmpeg is unavailable; Mermaid CLI is required only for a source-supported diagram. The existing **Generate narrated MP4** action continues to run the later narration/video pipeline and requires the configured Piper voice and FFmpeg. Completed MP4s can be reopened under **Saved video lessons** and played in the browser; the app marks them complete only after verifying video, narration, and subtitle streams.

The SQLite database is created automatically at `database/study_assistant.sqlite3` on first run. Uploaded files and the local database are excluded from Git.

## Run tests

```powershell
python -m unittest discover -s tests
```

The tests generate sample text/image-only PDFs with PyMuPDF and mock local model responses, so no model downloads are needed to run the test suite. Live feature verification uses the Ollama chat model and real uploaded PDFs. Video dependencies and Node.js are optional for the regular test suite; install them as above to generate MP4s locally.

## Screenshots

No screenshots are currently committed. Capture the running app and add images here when available, for example: the dashboard, PDF notes library, quiz result review, RAG chat, and performance charts.

## Future improvements

- Add OCR support for scanned PDFs.
- Add CSRF protection, user accounts, and per-student data isolation before hosting the app for multiple students.
- Add export options for summaries, quiz results, and flashcard decks.
- Add user-selectable subject metadata instead of inferring subjects from note titles.
- Add end-to-end browser tests and optional live-provider integration tests.

Keep local configuration in `.env`; it is ignored by Git. Ollama should remain bound to the local computer only.

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    extracted_text TEXT NOT NULL DEFAULT '',
    page_count INTEGER NOT NULL DEFAULT 0 CHECK (page_count >= 0),
    uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS document_pages (
    document_id INTEGER NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    extracted_text TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (document_id, page_number),
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS revision_topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE,
    UNIQUE (document_id, title COLLATE NOCASE)
);

CREATE TABLE IF NOT EXISTS revision_schedules (
    topic_id INTEGER PRIMARY KEY,
    due_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    interval_days INTEGER NOT NULL DEFAULT 0 CHECK (interval_days >= 0),
    ease_factor REAL NOT NULL DEFAULT 2.5 CHECK (ease_factor >= 1.3),
    repetitions INTEGER NOT NULL DEFAULT 0 CHECK (repetitions >= 0),
    learner_status TEXT NOT NULL DEFAULT 'new'
        CHECK (learner_status IN ('new', 'understood', 'needs_practice')),
    last_quality INTEGER CHECK (last_quality BETWEEN 0 AND 5),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (topic_id) REFERENCES revision_topics (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS revision_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    session_type TEXT NOT NULL
        CHECK (session_type IN ('self_review', 'flashcards', 'quiz')),
    quality INTEGER NOT NULL CHECK (quality BETWEEN 0 AND 5),
    completed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES revision_topics (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS revision_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    quality INTEGER NOT NULL CHECK (quality BETWEEN 0 AND 5),
    previous_interval_days INTEGER NOT NULL CHECK (previous_interval_days >= 0),
    next_interval_days INTEGER NOT NULL CHECK (next_interval_days >= 0),
    due_at TEXT NOT NULL,
    feedback TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES revision_sessions (id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES revision_topics (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS topic_performance (
    topic_id INTEGER PRIMARY KEY,
    total_questions INTEGER NOT NULL DEFAULT 0 CHECK (total_questions >= 0),
    correct_answers INTEGER NOT NULL DEFAULT 0 CHECK (correct_answers >= 0),
    incorrect_answers INTEGER NOT NULL DEFAULT 0 CHECK (incorrect_answers >= 0),
    quiz_attempts INTEGER NOT NULL DEFAULT 0 CHECK (quiz_attempts >= 0),
    accuracy REAL NOT NULL DEFAULT 0 CHECK (accuracy BETWEEN 0 AND 100),
    last_attempted TEXT,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (topic_id) REFERENCES revision_topics (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS quizzes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    quiz_name TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
    total_questions INTEGER NOT NULL CHECK (total_questions > 0),
    questions_json TEXT NOT NULL,
    revision_topic_id INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE,
    FOREIGN KEY (revision_topic_id) REFERENCES revision_topics (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quiz_id INTEGER,
    quiz_name TEXT NOT NULL DEFAULT '',
    document_id INTEGER,
    -- Score is the number of correctly answered questions.
    score INTEGER NOT NULL,
    total_questions INTEGER NOT NULL CHECK (total_questions >= 0),
    score_percentage REAL NOT NULL DEFAULT 0,
    review_json TEXT NOT NULL DEFAULT '[]',
    completed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (quiz_id) REFERENCES quizzes (id) ON DELETE SET NULL,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS topic_performance_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quiz_attempt_id INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    question_count INTEGER NOT NULL CHECK (question_count > 0),
    correct_count INTEGER NOT NULL CHECK (correct_count >= 0),
    accuracy REAL NOT NULL CHECK (accuracy BETWEEN 0 AND 100),
    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (quiz_attempt_id) REFERENCES quiz_attempts (id) ON DELETE CASCADE,
    FOREIGN KEY (topic_id) REFERENCES revision_topics (id) ON DELETE CASCADE,
    UNIQUE (quiz_attempt_id, topic_id)
);

CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    summary_length TEXT NOT NULL DEFAULT 'medium'
        CHECK (summary_length IN ('short', 'medium', 'long')),
    summary_type TEXT NOT NULL DEFAULT 'quick'
        CHECK (summary_type IN ('quick', 'learning_overview')),
    chapter_title TEXT NOT NULL DEFAULT '',
    chapter_index INTEGER NOT NULL DEFAULT -1,
    subject TEXT NOT NULL DEFAULT 'auto',
    explanation_level TEXT NOT NULL DEFAULT 'beginner'
        CHECK (explanation_level IN ('beginner', 'intermediate', 'advanced')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS learning_overview_topic_state (
    summary_id INTEGER NOT NULL,
    topic_key TEXT NOT NULL,
    topic_title TEXT NOT NULL,
    is_saved INTEGER NOT NULL DEFAULT 0 CHECK (is_saved IN (0, 1)),
    is_completed INTEGER NOT NULL DEFAULT 0 CHECK (is_completed IN (0, 1)),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (summary_id, topic_key),
    FOREIGN KEY (summary_id) REFERENCES summaries (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS flashcard_decks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    deck_name TEXT NOT NULL,
    card_count INTEGER NOT NULL CHECK (card_count > 0),
    revision_topic_id INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE,
    FOREIGN KEY (revision_topic_id) REFERENCES revision_topics (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS flashcards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deck_id INTEGER NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    front TEXT NOT NULL,
    back TEXT NOT NULL,
    FOREIGN KEY (deck_id) REFERENCES flashcard_decks (id) ON DELETE CASCADE,
    UNIQUE (deck_id, position)
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    page_number INTEGER,
    content TEXT NOT NULL,
    UNIQUE (document_id, chunk_index),
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS rag_document_indexes (
    document_id INTEGER PRIMARY KEY,
    embedding_model TEXT NOT NULL,
    index_blob BLOB NOT NULL,
    vector_count INTEGER NOT NULL CHECK (vector_count > 0),
    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS video_tutorials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    chapter_id INTEGER NOT NULL CHECK (chapter_id >= 0),
    chapter_title TEXT NOT NULL,
    title TEXT NOT NULL,
    video_path TEXT,
    subtitle_srt_path TEXT,
    subtitle_vtt_path TEXT,
    script_json TEXT NOT NULL DEFAULT '{}',
    explanation_level TEXT NOT NULL DEFAULT 'beginner'
        CHECK (explanation_level IN ('beginner', 'intermediate', 'advanced')),
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN (
            'queued', 'generating_script', 'generating_narration',
            'rendering_slides', 'assembling_video', 'completed', 'failed'
        )),
    progress INTEGER NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
    status_message TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    duration_seconds REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TEXT,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_video_tutorials_document_created
    ON video_tutorials (document_id, created_at DESC);

CREATE TABLE IF NOT EXISTS video_storyboards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    chapter_id INTEGER NOT NULL CHECK (chapter_id >= 0),
    chapter_title TEXT NOT NULL,
    title TEXT NOT NULL,
    explanation_level TEXT NOT NULL
        CHECK (explanation_level IN ('beginner', 'intermediate', 'advanced')),
    script_json TEXT NOT NULL DEFAULT '{}',
    slides_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN (
            'queued', 'generating_script', 'rendering_slides', 'completed', 'failed'
        )),
    progress INTEGER NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
    status_message TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TEXT,
    FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_video_storyboards_document_created
    ON video_storyboards (document_id, created_at DESC);

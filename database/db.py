import sqlite3

from flask import current_app, g


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE_PATH"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db_path = current_app.config["DATABASE_PATH"]
    from pathlib import Path

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    with open(
        Path(__file__).with_name("schema.sql"), encoding="utf-8"
    ) as schema_file:
        db = get_db()
        db.executescript(schema_file.read())

    video_columns = {
        row["name"] for row in db.execute("PRAGMA table_info(video_tutorials)").fetchall()
    }
    if "explanation_level" not in video_columns:
        db.execute(
            "ALTER TABLE video_tutorials ADD COLUMN explanation_level TEXT NOT NULL "
            "DEFAULT 'beginner' CHECK (explanation_level IN "
            "('beginner', 'intermediate', 'advanced'))"
        )
    document_columns = {
        row["name"] for row in db.execute("PRAGMA table_info(documents)").fetchall()
    }
    if "title" not in document_columns:
        db.execute("ALTER TABLE documents ADD COLUMN title TEXT NOT NULL DEFAULT ''")
        db.execute("UPDATE documents SET title = original_filename WHERE title = ''")
    if "page_count" not in document_columns:
        db.execute(
            "ALTER TABLE documents ADD COLUMN page_count INTEGER NOT NULL DEFAULT 0 "
            "CHECK (page_count >= 0)"
        )
    summary_columns = {
        row["name"] for row in db.execute("PRAGMA table_info(summaries)").fetchall()
    }
    if "summary_length" not in summary_columns:
        db.execute(
            "ALTER TABLE summaries ADD COLUMN summary_length TEXT NOT NULL "
            "DEFAULT 'medium' CHECK (summary_length IN ('short', 'medium', 'long'))"
        )
    if "summary_type" not in summary_columns:
        db.execute(
            "ALTER TABLE summaries ADD COLUMN summary_type TEXT NOT NULL "
            "DEFAULT 'quick' CHECK (summary_type IN ('quick', 'learning_overview'))"
        )
    if "chapter_title" not in summary_columns:
        db.execute(
            "ALTER TABLE summaries ADD COLUMN chapter_title TEXT NOT NULL DEFAULT ''"
        )
    if "chapter_index" not in summary_columns:
        db.execute(
            "ALTER TABLE summaries ADD COLUMN chapter_index INTEGER NOT NULL DEFAULT -1"
        )
    if "subject" not in summary_columns:
        db.execute(
            "ALTER TABLE summaries ADD COLUMN subject TEXT NOT NULL DEFAULT 'auto'"
        )
    if "explanation_level" not in summary_columns:
        db.execute(
            "ALTER TABLE summaries ADD COLUMN explanation_level TEXT NOT NULL "
            "DEFAULT 'beginner' CHECK (explanation_level IN "
            "('beginner', 'intermediate', 'advanced'))"
        )
    quiz_columns = {
        row["name"] for row in db.execute("PRAGMA table_info(quizzes)").fetchall()
    }
    if "revision_topic_id" not in quiz_columns:
        db.execute(
            "ALTER TABLE quizzes ADD COLUMN revision_topic_id INTEGER "
            "REFERENCES revision_topics(id) ON DELETE SET NULL"
        )
    deck_columns = {
        row["name"]
        for row in db.execute("PRAGMA table_info(flashcard_decks)").fetchall()
    }
    if "revision_topic_id" not in deck_columns:
        db.execute(
            "ALTER TABLE flashcard_decks ADD COLUMN revision_topic_id INTEGER "
            "REFERENCES revision_topics(id) ON DELETE SET NULL"
        )
    quiz_attempt_columns = {
        row["name"] for row in db.execute("PRAGMA table_info(quiz_attempts)").fetchall()
    }
    if "quiz_id" not in quiz_attempt_columns:
        db.execute(
            "ALTER TABLE quiz_attempts ADD COLUMN quiz_id INTEGER "
            "REFERENCES quizzes(id) ON DELETE SET NULL"
        )
    if "quiz_name" not in quiz_attempt_columns:
        db.execute(
            "ALTER TABLE quiz_attempts ADD COLUMN quiz_name TEXT NOT NULL DEFAULT ''"
        )
        db.execute("UPDATE quiz_attempts SET quiz_name = 'Previous quiz'")
    if "score_percentage" not in quiz_attempt_columns:
        db.execute(
            "ALTER TABLE quiz_attempts ADD COLUMN score_percentage REAL NOT NULL DEFAULT 0"
        )
        db.execute(
            "UPDATE quiz_attempts SET score_percentage = "
            "CASE WHEN total_questions > 0 "
            "THEN score * 100.0 / total_questions ELSE 0 END"
        )
    if "review_json" not in quiz_attempt_columns:
        db.execute(
            "ALTER TABLE quiz_attempts ADD COLUMN review_json TEXT NOT NULL DEFAULT '[]'"
        )
    if "quiz_name" in quiz_attempt_columns:
        db.execute(
            "UPDATE quiz_attempts SET quiz_name = 'Previous quiz' WHERE quiz_name = ''"
        )
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_quiz_attempts_quiz_id "
        "ON quiz_attempts (quiz_id) WHERE quiz_id IS NOT NULL"
    )
    db.commit()

import json
import os
import re
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from config import Config
from database.db import close_db, get_db, init_db
from services.explanation_service import (
    EXPLANATION_STYLES,
    ExplanationServiceError,
    explain_concept,
    extract_concept_suggestions,
)
from services.flashcard_service import (
    MAX_FLASHCARDS,
    MIN_FLASHCARDS,
    FlashcardServiceError,
    generate_flashcards,
)
from services.pdf_service import (
    PDFProcessingError,
    extract_all_pages_from_pdf,
    extract_pages_from_pdf,
)
from services.rag_service import RAGServiceError, answer_question
from services.rag_service import retrieve_relevant_context
from services.revision_service import REVISION_RATINGS, schedule_next_review
from services.ollama_service import get_local_ai_status
from services.learning_overview_service import (
    OVERVIEW_EXPLANATION_LEVELS,
    OVERVIEW_SUBJECTS,
    LearningOverviewError,
    detect_chapters,
    generate_learning_overview,
)
from services.quiz_service import (
    ALLOWED_QUESTION_COUNTS,
    DIFFICULTY_LEVELS,
    OPTION_LABELS,
    QuizServiceError,
    generate_mcqs,
    validate_mcqs,
)
from services.summary_service import (
    SUMMARY_LENGTHS,
    SummaryServiceError,
    generate_summary,
)
from services.topic_performance_service import classify_topic_performance
from services.video_tutor_service import (
    EXPLANATION_LEVELS as VIDEO_EXPLANATION_LEVELS,
    VideoTutorServiceError,
    generate_video_artifacts,
    generate_video_storyboard,
    get_video_tool_status,
)


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_object(Config)

    if test_config is not None:
        app.config.update(test_config)

    app.extensions["video_tutor_executor"] = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="studywise-video",
    )
    app.teardown_appcontext(close_db)

    def ollama_completion_options():
        return {
            "base_url": app.config["OLLAMA_BASE_URL"],
            "num_ctx": app.config["OLLAMA_NUM_CTX"],
            "timeout_seconds": app.config["OLLAMA_TIMEOUT_SECONDS"],
        }

    with app.app_context():
        init_db()

    def get_document_pages(document):
        stored_pages = get_db().execute(
            "SELECT page_number, extracted_text FROM document_pages "
            "WHERE document_id = ? ORDER BY page_number",
            (document["id"],),
        ).fetchall()
        page_texts = [
            (page["page_number"], page["extracted_text"])
            for page in stored_pages
            if page["extracted_text"].strip()
        ]
        if page_texts:
            return page_texts

        pdf_path = Path(app.config["UPLOAD_FOLDER"]) / document["filename"]
        try:
            return extract_pages_from_pdf(pdf_path)
        except PDFProcessingError as error:
            app.logger.warning(
                "Page references unavailable for document %s; using stored extracted text: %s",
                document["id"],
                error,
            )
            return [(None, document["extracted_text"])]

    def run_video_tutor_job(
        video_id, document_id, chapter_index, explanation_level="beginner"
    ):
        with app.app_context():
            db = get_db()
            try:
                document = db.execute(
                    "SELECT id, title, filename, original_filename, extracted_text "
                    "FROM documents WHERE id = ?",
                    (document_id,),
                ).fetchone()
                if document is None:
                    raise VideoTutorServiceError(
                        "The source PDF was removed before video generation started."
                    )
                chapters = detect_chapters(get_document_pages(document))
                if chapter_index < 0 or chapter_index >= len(chapters):
                    raise VideoTutorServiceError(
                        "The selected chapter is no longer available in this PDF."
                    )
                chapter = chapters[chapter_index]

                def update_progress(status, progress, message):
                    db.execute(
                        "UPDATE video_tutorials SET status = ?, progress = ?, "
                        "status_message = ?, updated_at = CURRENT_TIMESTAMP "
                        "WHERE id = ?",
                        (status, progress, message, video_id),
                    )
                    db.commit()

                artifacts = generate_video_artifacts(
                    chapter=chapter,
                    document_title=(
                        document["title"] or document["original_filename"]
                    ),
                    model=app.config["OLLAMA_CHAT_MODEL"],
                    output_folder=app.config["VIDEO_OUTPUT_FOLDER"],
                    piper_model_path=app.config["PIPER_MODEL_PATH"],
                    explanation_level=explanation_level,
                    ffmpeg_binary=app.config["FFMPEG_BINARY"],
                    mermaid_cli_binary=app.config["MERMAID_CLI_BINARY"],
                    **ollama_completion_options(),
                    progress_callback=update_progress,
                )
                db.execute(
                    "UPDATE video_tutorials SET title = ?, video_path = ?, "
                    "subtitle_srt_path = ?, subtitle_vtt_path = ?, script_json = ?, "
                    "duration_seconds = ?, status = 'completed', progress = 100, "
                    "status_message = 'Your video lesson is ready.', error_message = NULL, "
                    "completed_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP "
                    "WHERE id = ?",
                    (
                        artifacts["title"],
                        artifacts["video_path"],
                        artifacts["subtitle_srt_path"],
                        artifacts["subtitle_vtt_path"],
                        json.dumps(artifacts["script"], ensure_ascii=False),
                        artifacts["duration_seconds"],
                        video_id,
                    ),
                )
                db.commit()
            except VideoTutorServiceError as error:
                app.logger.warning("Video tutorial %s failed: %s", video_id, error)
                db.execute(
                    "UPDATE video_tutorials SET status = 'failed', "
                    "status_message = 'Video generation failed.', error_message = ?, "
                    "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (str(error), video_id),
                )
                db.commit()
            except Exception:
                app.logger.exception("Video tutorial %s failed unexpectedly", video_id)
                db.execute(
                    "UPDATE video_tutorials SET status = 'failed', "
                    "status_message = 'Video generation failed unexpectedly.', "
                    "error_message = 'Check the Flask application log for details.', "
                    "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (video_id,),
                )
                db.commit()

    def run_video_storyboard_job(
        storyboard_id, document_id, chapter_index, explanation_level
    ):
        with app.app_context():
            db = get_db()
            try:
                document = db.execute(
                    "SELECT id, title, filename, original_filename, extracted_text "
                    "FROM documents WHERE id = ?",
                    (document_id,),
                ).fetchone()
                if document is None:
                    raise VideoTutorServiceError(
                        "The source PDF was removed before slide generation started."
                    )
                chapters = detect_chapters(get_document_pages(document))
                if chapter_index < 0 or chapter_index >= len(chapters):
                    raise VideoTutorServiceError(
                        "The selected chapter is no longer available in this PDF."
                    )

                def update_progress(status, progress, message):
                    db.execute(
                        "UPDATE video_storyboards SET status = ?, progress = ?, "
                        "status_message = ?, updated_at = CURRENT_TIMESTAMP "
                        "WHERE id = ?",
                        (status, progress, message, storyboard_id),
                    )
                    db.commit()

                result = generate_video_storyboard(
                    chapter=chapters[chapter_index],
                    document_title=(
                        document["title"] or document["original_filename"]
                    ),
                    model=app.config["OLLAMA_CHAT_MODEL"],
                    output_folder=app.config["VIDEO_OUTPUT_FOLDER"],
                    explanation_level=explanation_level,
                    mermaid_cli_binary=app.config["MERMAID_CLI_BINARY"],
                    **ollama_completion_options(),
                    progress_callback=update_progress,
                )
                db.execute(
                    "UPDATE video_storyboards SET title = ?, script_json = ?, "
                    "slides_json = ?, status = 'completed', progress = 100, "
                    "status_message = 'Your teaching script and slides are ready.', "
                    "error_message = NULL, completed_at = CURRENT_TIMESTAMP, "
                    "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (
                        result["title"],
                        json.dumps(result["script"], ensure_ascii=False),
                        json.dumps(result["slides"], ensure_ascii=False),
                        storyboard_id,
                    ),
                )
                db.commit()
            except VideoTutorServiceError as error:
                app.logger.warning(
                    "Video storyboard %s failed: %s", storyboard_id, error
                )
                db.execute(
                    "UPDATE video_storyboards SET status = 'failed', "
                    "status_message = 'Teaching slide generation failed.', "
                    "error_message = ?, updated_at = CURRENT_TIMESTAMP "
                    "WHERE id = ?",
                    (str(error), storyboard_id),
                )
                db.commit()
            except Exception:
                app.logger.exception(
                    "Video storyboard %s failed unexpectedly", storyboard_id
                )
                db.execute(
                    "UPDATE video_storyboards SET status = 'failed', "
                    "status_message = 'Teaching slide generation failed unexpectedly.', "
                    "error_message = 'Check the Flask application log for details.', "
                    "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (storyboard_id,),
                )
                db.commit()

    def video_tool_status():
        return get_video_tool_status(
            ffmpeg_binary=app.config["FFMPEG_BINARY"],
            piper_model_path=app.config["PIPER_MODEL_PATH"],
            mermaid_cli_binary=app.config["MERMAID_CLI_BINARY"],
        )

    def build_learning_overview(
        document_id,
        pages,
        chapter,
        focus_topic=None,
        subject="auto",
        explanation_level="beginner",
    ):
        retrieval_query = (
            f"{chapter['title']} {focus_topic}" if focus_topic else chapter["title"]
        )
        retrieval = retrieve_relevant_context(
            retrieval_query,
            document_id,
            pages,
            get_db(),
            app.config["SENTENCE_TRANSFORMER_MODEL"],
        )
        overview = generate_learning_overview(
            chapter["title"],
            chapter["text"],
            retrieval["context"],
            app.config["OLLAMA_CHAT_MODEL"],
            focus_topic=focus_topic,
            subject=subject,
            explanation_level=explanation_level,
            **ollama_completion_options(),
        )
        overview["chapter_title"] = chapter["title"]
        overview["chapter_index"] = chapter["index"]
        overview["chapter_pages"] = {
            "start": chapter["start_page"],
            "end": chapter["end_page"],
        }
        overview["sources"] = retrieval["sources"]
        overview["explanation_level"] = explanation_level
        if subject != "auto":
            overview["subject_area"] = subject
            overview["subject_evidence"] = ""

        for topic in overview["topics"]:
            topic_retrieval = retrieve_relevant_context(
                f"{chapter['title']} {topic['title']}",
                document_id,
                pages,
                get_db(),
                app.config["SENTENCE_TRANSFORMER_MODEL"],
            )
            topic["sources"] = topic_retrieval["sources"]
        return overview

    def sync_revision_topics(document):
        db = get_db()
        titles = [
            chapter["title"]
            for chapter in detect_chapters(get_document_pages(document))
        ]
        saved_overviews = db.execute(
            "SELECT id, content FROM summaries WHERE document_id = ? "
            "AND summary_type = 'learning_overview' ORDER BY id",
            (document["id"],),
        ).fetchall()
        for saved_overview in saved_overviews:
            try:
                content = json.loads(saved_overview["content"])
            except json.JSONDecodeError:
                app.logger.exception(
                    "Saved learning overview %s contains invalid JSON",
                    saved_overview["id"],
                )
                continue
            for topic in content.get("topics", []):
                title = topic.get("title") if isinstance(topic, dict) else None
                if isinstance(title, str):
                    titles.append(title)

        for title in titles:
            title = title.strip()
            if title and len(title) <= 160:
                ensure_revision_topic(document["id"], title)

    def ensure_revision_topic(document_id, title):
        if not isinstance(title, str) or not title.strip() or len(title.strip()) > 160:
            raise ValueError("A revision topic must have a title of 1–160 characters.")
        title = title.strip()
        db = get_db()
        db.execute(
            "INSERT OR IGNORE INTO revision_topics (document_id, title) VALUES (?, ?)",
            (document_id, title),
        )
        topic = db.execute(
            "SELECT id FROM revision_topics WHERE document_id = ? "
            "AND title = ? COLLATE NOCASE",
            (document_id, title),
        ).fetchone()
        if topic is None:
            raise ValueError("The revision topic could not be saved.")
        db.execute(
            "INSERT OR IGNORE INTO revision_schedules (topic_id) VALUES (?)",
            (topic["id"],),
        )
        return topic["id"]

    def record_topic_performance(
        attempt_id, document_id, review, completed_at, *, adapt_schedule
    ):
        grouped = {}
        for answer in review:
            if not isinstance(answer, dict) or not isinstance(
                answer.get("is_correct"), bool
            ):
                abort(
                    500,
                    description="Quiz performance review data could not be read.",
                )
            topic_title = answer.get("topic") or answer.get("question")
            if not isinstance(topic_title, str) or not topic_title.strip():
                topic_title = "Uncategorized concept"
            topic_title = topic_title.strip()[:160]
            topic_id = answer.get("topic_id")
            topic_row = None
            if isinstance(topic_id, int) and not isinstance(topic_id, bool):
                topic_row = get_db().execute(
                    "SELECT id FROM revision_topics "
                    "WHERE id = ? AND document_id = ?",
                    (topic_id, document_id),
                ).fetchone()
            if topic_row is None:
                topic_id = ensure_revision_topic(document_id, topic_title)
                answer["topic_id"] = topic_id
            group = grouped.setdefault(
                topic_id,
                {"topic_title": topic_title, "question_count": 0, "correct_count": 0},
            )
            group["question_count"] += 1
            group["correct_count"] += int(answer["is_correct"])

        db = get_db()
        for topic_id, group in grouped.items():
            question_count = group["question_count"]
            correct_count = group["correct_count"]
            accuracy = round(correct_count * 100.0 / question_count, 2)
            cursor = db.execute(
                "INSERT OR IGNORE INTO topic_performance_history "
                "(quiz_attempt_id, topic_id, question_count, correct_count, "
                "accuracy, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    attempt_id,
                    topic_id,
                    question_count,
                    correct_count,
                    accuracy,
                    completed_at,
                ),
            )
            if cursor.rowcount == 0:
                continue

            totals = db.execute(
                "SELECT SUM(question_count) AS total_questions, "
                "SUM(correct_count) AS correct_answers, "
                "SUM(question_count - correct_count) AS incorrect_answers, "
                "COUNT(*) AS quiz_attempts, MAX(recorded_at) AS last_attempted "
                "FROM topic_performance_history WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()
            total_questions = totals["total_questions"] or 0
            correct_answers = totals["correct_answers"] or 0
            incorrect_answers = totals["incorrect_answers"] or 0
            total_accuracy = round(correct_answers * 100.0 / total_questions, 2)
            db.execute(
                "INSERT INTO topic_performance "
                "(topic_id, total_questions, correct_answers, incorrect_answers, "
                "quiz_attempts, accuracy, last_attempted) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(topic_id) DO UPDATE SET "
                "total_questions = excluded.total_questions, "
                "correct_answers = excluded.correct_answers, "
                "incorrect_answers = excluded.incorrect_answers, "
                "quiz_attempts = excluded.quiz_attempts, "
                "accuracy = excluded.accuracy, "
                "last_attempted = excluded.last_attempted, "
                "updated_at = CURRENT_TIMESTAMP",
                (
                    topic_id,
                    total_questions,
                    correct_answers,
                    incorrect_answers,
                    totals["quiz_attempts"],
                    total_accuracy,
                    totals["last_attempted"],
                ),
            )

            if not adapt_schedule:
                continue
            rating = (
                "again"
                if accuracy < 40
                else "hard"
                if accuracy < 65
                else "good"
                if accuracy < 85
                else "easy"
            )
            schedule = db.execute(
                "SELECT interval_days, repetitions, ease_factor "
                "FROM revision_schedules WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()
            next_review = schedule_next_review(
                rating,
                interval_days=schedule["interval_days"],
                repetitions=schedule["repetitions"],
                ease_factor=schedule["ease_factor"],
            )
            session_cursor = db.execute(
                "INSERT INTO revision_sessions "
                "(document_id, topic_id, session_type, quality) "
                "VALUES (?, ?, 'quiz', ?)",
                (document_id, topic_id, next_review["quality"]),
            )
            db.execute(
                "INSERT INTO revision_history "
                "(session_id, topic_id, quality, previous_interval_days, "
                "next_interval_days, due_at, feedback) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_cursor.lastrowid,
                    topic_id,
                    next_review["quality"],
                    schedule["interval_days"],
                    next_review["interval_days"],
                    next_review["due_at"],
                    f"quiz:{accuracy:.1f}%",
                ),
            )
            db.execute(
                "UPDATE revision_schedules SET due_at = ?, interval_days = ?, "
                "ease_factor = ?, repetitions = ?, learner_status = ?, "
                "last_quality = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE topic_id = ?",
                (
                    next_review["due_at"],
                    next_review["interval_days"],
                    next_review["ease_factor"],
                    next_review["repetitions"],
                    next_review["learner_status"],
                    next_review["quality"],
                    topic_id,
                ),
            )

    def load_topic_assessments(document_id=None):
        db = get_db()
        attempts = db.execute(
            "SELECT id, document_id, review_json, completed_at FROM quiz_attempts "
            "WHERE total_questions > 0 ORDER BY completed_at ASC, id ASC"
        ).fetchall()
        repeated_wrong_answers = {}
        for attempt in attempts:
            if attempt["document_id"] is None:
                continue
            try:
                review = json.loads(attempt["review_json"])
            except json.JSONDecodeError:
                app.logger.exception(
                    "Quiz attempt %s contains invalid review JSON", attempt["id"]
                )
                abort(500, description="Quiz performance review data could not be read.")
            if not isinstance(review, list):
                app.logger.error(
                    "Quiz attempt %s contains an invalid review structure",
                    attempt["id"],
                )
                abort(500, description="Quiz performance review data could not be read.")
            original_review = json.dumps(review, ensure_ascii=False)
            record_topic_performance(
                attempt["id"],
                attempt["document_id"],
                review,
                attempt["completed_at"],
                adapt_schedule=False,
            )
            for answer in review:
                topic_id = answer.get("topic_id")
                question = answer.get("question")
                if (
                    answer.get("is_correct") is False
                    and isinstance(topic_id, int)
                    and isinstance(question, str)
                    and question.strip()
                ):
                    mistake_key = (topic_id, " ".join(question.split()).casefold())
                    repeated_wrong_answers.setdefault(mistake_key, set()).add(
                        attempt["id"]
                    )
            if original_review != json.dumps(review, ensure_ascii=False):
                db.execute(
                    "UPDATE quiz_attempts SET review_json = ? WHERE id = ?",
                    (json.dumps(review, ensure_ascii=False), attempt["id"]),
                )
        db.commit()

        topic_filter = (
            "WHERE revision_topics.document_id = ?"
            if document_id is not None
            else ""
        )
        parameters = (document_id,) if document_id is not None else ()
        topic_rows = db.execute(
            "SELECT revision_topics.id, revision_topics.document_id, "
            "revision_topics.title, documents.title AS document_title, "
            "documents.original_filename, topic_performance.total_questions, "
            "topic_performance.correct_answers, topic_performance.incorrect_answers, "
            "topic_performance.quiz_attempts, topic_performance.accuracy, "
            "revision_schedules.learner_status "
            "FROM revision_topics "
            "JOIN documents ON documents.id = revision_topics.document_id "
            "LEFT JOIN topic_performance ON topic_performance.topic_id = revision_topics.id "
            "LEFT JOIN revision_schedules ON revision_schedules.topic_id = revision_topics.id "
            f"{topic_filter} ORDER BY revision_topics.title COLLATE NOCASE",
            parameters,
        ).fetchall()
        history_rows = db.execute(
            "SELECT topic_id, quiz_attempt_id, question_count, correct_count, "
            "accuracy, recorded_at FROM topic_performance_history "
            "ORDER BY recorded_at, id"
        ).fetchall()
        histories = {}
        for row in history_rows:
            histories.setdefault(row["topic_id"], []).append(dict(row))
        feedback_rows = db.execute(
            "SELECT topic_id, COUNT(*) AS count FROM revision_history "
            "WHERE feedback IN ('again', 'hard') GROUP BY topic_id"
        ).fetchall()
        feedback_counts = {row["topic_id"]: row["count"] for row in feedback_rows}
        repeated_mistakes = {}
        for (topic_id, _question), attempt_ids in repeated_wrong_answers.items():
            repeated_mistakes[topic_id] = (
                repeated_mistakes.get(topic_id, 0)
                + max(len(attempt_ids) - 1, 0)
            )
        assessments = []
        for row in topic_rows:
            topic = dict(row)
            topic["total_questions"] = topic["total_questions"] or 0
            topic["correct_answers"] = topic["correct_answers"] or 0
            topic["incorrect_answers"] = topic["incorrect_answers"] or 0
            topic["quiz_attempts"] = topic["quiz_attempts"] or 0
            topic["accuracy"] = topic["accuracy"] or 0
            topic_history = histories.get(topic["id"], [])
            topic["history"] = topic_history
            topic["needs_practice_feedback"] = feedback_counts.get(topic["id"], 0)
            topic["repeated_mistakes"] = repeated_mistakes.get(topic["id"], 0)
            topic["status"] = classify_topic_performance(
                total_questions=topic["total_questions"],
                quiz_attempts=topic["quiz_attempts"],
                accuracy=topic["accuracy"],
                history=topic_history,
                needs_practice_feedback=topic["needs_practice_feedback"],
                repeated_mistakes=topic["repeated_mistakes"],
            )
            assessments.append(topic)
        priority = {
            "weak": 0,
            "improving": 1,
            "developing": 2,
            "strong": 3,
            "insufficient": 4,
        }
        assessments.sort(
            key=lambda item: (
                priority[item["status"]],
                item["accuracy"],
                item["title"].casefold(),
            )
        )
        return assessments

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/api/local-ai/status")
    def local_ai_status():
        return jsonify(
            get_local_ai_status(
                app.config["OLLAMA_BASE_URL"],
                app.config["OLLAMA_CHAT_MODEL"],
                app.config["SENTENCE_TRANSFORMER_MODEL"],
            )
        )

    @app.route("/notes", methods=["GET", "POST"])
    def notes():
        if request.method == "POST":
            uploaded_file = request.files.get("document")
            if uploaded_file is None or not uploaded_file.filename:
                flash("Choose a PDF file before uploading.", "error")
                return redirect(url_for("notes"))

            original_filename = (
                uploaded_file.filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
            )
            safe_filename = secure_filename(original_filename)
            if not safe_filename.lower().endswith(".pdf"):
                flash("Please choose a PDF file.", "error")
                return redirect(url_for("notes"))

            title = request.form.get("title", "").strip()
            if len(title) > 120:
                flash("Document titles must be 120 characters or fewer.", "error")
                return redirect(url_for("notes"))
            title = title or Path(original_filename).stem

            file_header = uploaded_file.stream.read(1024)
            if not file_header:
                flash("The selected PDF is empty.", "error")
                return redirect(url_for("notes"))
            if b"%PDF-" not in file_header:
                flash(
                    "This file does not appear to be a PDF. Please choose a valid PDF file.",
                    "error",
                )
                return redirect(url_for("notes"))
            uploaded_file.stream.seek(0)

            stored_filename = f"{uuid.uuid4().hex}.pdf"
            upload_folder = Path(app.config["UPLOAD_FOLDER"])
            upload_folder.mkdir(parents=True, exist_ok=True)
            destination = upload_folder / stored_filename
            uploaded_file.save(destination)

            try:
                page_texts = extract_all_pages_from_pdf(destination)
            except PDFProcessingError as error:
                destination.unlink(missing_ok=True)
                flash(str(error), "error")
                return redirect(url_for("notes"))

            extracted_text = "\n\n".join(text for _, text in page_texts if text)
            try:
                db = get_db()
                cursor = db.execute(
                    "INSERT INTO documents "
                    "(title, filename, original_filename, extracted_text, page_count) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        title,
                        stored_filename,
                        original_filename,
                        extracted_text,
                        len(page_texts),
                    ),
                )
                db.executemany(
                    "INSERT INTO document_pages "
                    "(document_id, page_number, extracted_text) VALUES (?, ?, ?)",
                    [
                        (cursor.lastrowid, page_number, text)
                        for page_number, text in page_texts
                    ],
                )
                db.commit()
            except sqlite3.Error:
                db.rollback()
                destination.unlink(missing_ok=True)
                raise

            flash(f"{title} was added to your notes.", "success")
            return redirect(url_for("notes"))

        documents = get_db().execute(
            "SELECT id, title, filename, original_filename, uploaded_at, page_count "
            "FROM documents "
            "ORDER BY uploaded_at DESC"
        ).fetchall()
        return render_template("notes.html", documents=documents)

    @app.get("/notes/<int:document_id>")
    def document_detail(document_id):
        db = get_db()
        document = db.execute(
            "SELECT id, title, filename, original_filename, extracted_text, "
            "uploaded_at, page_count FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document is None:
            abort(404)

        page_rows = db.execute(
            "SELECT page_number, extracted_text FROM document_pages "
            "WHERE document_id = ? ORDER BY page_number",
            (document_id,),
        ).fetchall()
        extraction_error = None
        fallback_page_text = False
        if not page_rows:
            pdf_path = Path(app.config["UPLOAD_FOLDER"]) / document["filename"]
            try:
                page_texts = extract_all_pages_from_pdf(pdf_path)
            except PDFProcessingError as error:
                extraction_error = str(error)
                page_texts = []
            else:
                db.executemany(
                    "INSERT INTO document_pages "
                    "(document_id, page_number, extracted_text) VALUES (?, ?, ?)",
                    [
                        (document_id, page_number, text)
                        for page_number, text in page_texts
                    ],
                )
                db.execute(
                    "UPDATE documents SET page_count = ? WHERE id = ?",
                    (len(page_texts), document_id),
                )
                db.commit()
                page_rows = db.execute(
                    "SELECT page_number, extracted_text FROM document_pages "
                    "WHERE document_id = ? ORDER BY page_number",
                    (document_id,),
                ).fetchall()
            if not page_rows and document["extracted_text"]:
                page_rows = [
                    {
                        "page_number": None,
                        "extracted_text": document["extracted_text"],
                    }
                ]
                fallback_page_text = True

        page_count = document["page_count"] or (
            0 if fallback_page_text else len(page_rows)
        )
        if page_rows and document["page_count"] != page_count:
            db.execute(
                "UPDATE documents SET page_count = ? WHERE id = ?",
                (page_count, document_id),
            )
            db.commit()

        return render_template(
            "document_detail.html",
            document=document,
            pages=page_rows,
            page_count=page_count,
            pdf_available=(Path(app.config["UPLOAD_FOLDER"]) / document["filename"]).is_file(),
            extraction_error=extraction_error,
        )

    @app.get("/notes/<int:document_id>/open")
    def open_document(document_id):
        document = get_db().execute(
            "SELECT filename, original_filename FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document is None:
            abort(404)

        return send_from_directory(
            app.config["UPLOAD_FOLDER"],
            document["filename"],
            mimetype="application/pdf",
            as_attachment=False,
            download_name=document["original_filename"],
        )

    @app.get("/notes/<int:document_id>/download")
    def download_document(document_id):
        document = get_db().execute(
            "SELECT filename, original_filename FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document is None:
            abort(404)

        return send_from_directory(
            app.config["UPLOAD_FOLDER"],
            document["filename"],
            mimetype="application/pdf",
            as_attachment=True,
            download_name=document["original_filename"],
        )

    @app.post("/notes/<int:document_id>/delete")
    def delete_document(document_id):
        db = get_db()
        document = db.execute(
            "SELECT title, filename FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()
        if document is None:
            abort(404)

        video_rows = db.execute(
            "SELECT status, video_path, subtitle_srt_path, subtitle_vtt_path "
            "FROM video_tutorials WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        storyboard_rows = db.execute(
            "SELECT status, slides_json FROM video_storyboards WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        if any(video["status"] not in ("completed", "failed") for video in video_rows) or any(
            storyboard["status"] not in ("completed", "failed")
            for storyboard in storyboard_rows
        ):
            flash(
                "This note has lesson material being generated. Wait for it to finish "
                "before deleting the PDF.",
                "error",
            )
            return redirect(url_for("notes"))

        db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        db.commit()

        stored_file = Path(app.config["UPLOAD_FOLDER"]) / document["filename"]
        try:
            stored_file.unlink(missing_ok=True)
            for video in video_rows:
                for field in ("video_path", "subtitle_srt_path", "subtitle_vtt_path"):
                    filename = video[field]
                    if not filename:
                        continue
                    if Path(filename).name != filename:
                        app.logger.error(
                            "Skipped unsafe generated video filename for document %s",
                            document_id,
                        )
                        continue
                    (Path(app.config["VIDEO_OUTPUT_FOLDER"]) / filename).unlink(
                        missing_ok=True
                    )
            for storyboard in storyboard_rows:
                try:
                    slides = json.loads(storyboard["slides_json"])
                except (json.JSONDecodeError, TypeError):
                    app.logger.error(
                        "Skipped unreadable storyboard slide list for document %s",
                        document_id,
                    )
                    continue
                if not isinstance(slides, list):
                    app.logger.error(
                        "Skipped invalid storyboard slide list for document %s",
                        document_id,
                    )
                    continue
                for slide in slides:
                    filename = slide.get("filename") if isinstance(slide, dict) else None
                    if (
                        not isinstance(filename, str)
                        or Path(filename).name != filename
                        or not filename.startswith("studywise-storyboard-")
                        or not filename.endswith(".png")
                    ):
                        app.logger.error(
                            "Skipped unsafe storyboard slide filename for document %s",
                            document_id,
                        )
                        continue
                    (Path(app.config["VIDEO_OUTPUT_FOLDER"]) / filename).unlink(
                        missing_ok=True
                    )
        except OSError:
            app.logger.exception(
                "Could not remove uploaded PDF or generated video for document %s",
                document_id,
            )
            flash(
                "The note was removed from your library, but a stored PDF or video "
                "file could not be deleted. Check the application logs.",
                "error",
            )
            return redirect(url_for("notes"))

        flash(f"{document['title'] or 'Document'} was deleted.", "success")
        return redirect(url_for("notes"))

    @app.route("/tools/summary", methods=["GET", "POST"])
    def summaries():
        db = get_db()
        if request.method == "POST":
            document_id = request.form.get("document_id", type=int)
            summary_length = (
                request.form.get("summary_length", "medium").strip().lower()
            )
            summary_type = request.form.get("summary_type", "quick").strip().lower()
            if document_id is None:
                flash("Choose a document before generating a summary.", "error")
                return redirect(url_for("summaries"))
            if summary_length not in SUMMARY_LENGTHS:
                flash("Choose Short, Medium, or Long summary length.", "error")
                return redirect(url_for("summaries", document_id=document_id))
            if summary_type not in ("quick", "learning_overview"):
                flash("Choose a supported study overview type.", "error")
                return redirect(url_for("summaries", document_id=document_id))

            subject = "auto"
            explanation_level = "beginner"
            if summary_type == "learning_overview":
                subject_selection = request.form.get("subject", "auto").strip()
                explanation_level = request.form.get(
                    "explanation_level", "beginner"
                ).strip().lower()
                subject_values = {value for value, _label in OVERVIEW_SUBJECTS}
                if subject_selection not in subject_values:
                    flash("Choose a supported academic subject.", "error")
                    return redirect(
                        url_for("summaries", document_id=document_id)
                    )
                if explanation_level not in OVERVIEW_EXPLANATION_LEVELS:
                    flash(
                        "Choose Beginner, Intermediate, or Advanced explanation level.",
                        "error",
                    )
                    return redirect(
                        url_for("summaries", document_id=document_id)
                    )
                if subject_selection == "other":
                    subject = request.form.get("custom_subject", "").strip()
                    if not re.fullmatch(r"[\w][\w .,&()/'-]{0,79}", subject):
                        flash(
                            "Enter an academic subject using 1–80 letters, numbers, "
                            "spaces, or basic punctuation.",
                            "error",
                        )
                        return redirect(
                            url_for("summaries", document_id=document_id)
                        )
                else:
                    subject = subject_selection

            document = db.execute(
                "SELECT id, title, filename, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("summaries"))
            if not document["extracted_text"].strip():
                flash(
                    "This PDF has no extracted text to summarize. Upload a text-based PDF first.",
                    "error",
                )
                return redirect(
                    url_for(
                        "summaries",
                        document_id=document_id,
                        summary_length=summary_length,
                    )
                )

            chapter_index = -1
            chapter_title = ""
            if summary_type == "learning_overview":
                chapter_index = request.form.get("chapter_index", type=int)
                pages = get_document_pages(document)
                chapters = detect_chapters(pages)
                if (
                    chapter_index is None
                    or chapter_index < 0
                    or chapter_index >= len(chapters)
                ):
                    flash("Choose a chapter or section from this PDF.", "error")
                    return redirect(url_for("summaries", document_id=document_id))
                chapter = chapters[chapter_index]
                chapter_title = chapter["title"]
                try:
                    generated_summary = build_learning_overview(
                        document_id,
                        pages,
                        chapter,
                        subject=subject,
                        explanation_level=explanation_level,
                    )
                except (LearningOverviewError, RAGServiceError) as error:
                    flash(str(error), "error")
                    return redirect(
                        url_for(
                            "summaries",
                            document_id=document_id,
                            chapter_index=chapter_index,
                        )
                    )
            else:
                try:
                    generated_summary = generate_summary(
                        document["extracted_text"],
                        app.config["OLLAMA_CHAT_MODEL"],
                        summary_length=summary_length,
                        **ollama_completion_options(),
                    )
                except SummaryServiceError as error:
                    flash(str(error), "error")
                    return redirect(
                        url_for(
                            "summaries",
                            document_id=document_id,
                            summary_length=summary_length,
                        )
                    )

            summary_title = (
                f"AI Smart Learning Overview: "
                f"{document['title'] or document['original_filename']} — {chapter_title}"
                if summary_type == "learning_overview"
                else f"Summary: {document['title'] or document['original_filename']}"
            )
            cursor = db.execute(
                "INSERT INTO summaries "
                "(document_id, title, content, summary_length, summary_type, "
                "chapter_title, chapter_index, subject, explanation_level) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    summary_title,
                    json.dumps(generated_summary, ensure_ascii=False),
                    summary_length,
                    summary_type,
                    chapter_title,
                    chapter_index,
                    subject,
                    explanation_level,
                ),
            )
            db.commit()
            return redirect(url_for("summary_detail", summary_id=cursor.lastrowid))

        documents = db.execute(
            "SELECT id, title, original_filename, uploaded_at, "
            "CASE WHEN trim(COALESCE(extracted_text, '')) <> '' THEN 1 ELSE 0 END "
            "AS has_extracted_text FROM documents "
            "ORDER BY uploaded_at DESC"
        ).fetchall()
        saved_summaries = db.execute(
            "SELECT summaries.id, summaries.title, summaries.created_at, "
            "summaries.summary_length, summaries.summary_type, "
            "summaries.chapter_title, summaries.subject, "
            "summaries.explanation_level, "
            "documents.title AS document_title, documents.original_filename "
            "FROM summaries JOIN documents ON documents.id = summaries.document_id "
            "ORDER BY summaries.created_at DESC"
        ).fetchall()
        selected_document_id = request.args.get("document_id", type=int)
        selected_chapter_index = request.args.get("chapter_index", type=int)
        available_chapters = []
        if selected_document_id is not None:
            selected_document = db.execute(
                "SELECT id, filename, extracted_text FROM documents WHERE id = ?",
                (selected_document_id,),
            ).fetchone()
            if selected_document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("summaries"))
            if selected_document["extracted_text"].strip():
                available_chapters = detect_chapters(
                    get_document_pages(selected_document)
                )
        requested_summary_length = request.args.get("summary_length", "medium")
        requested_subject = request.args.get("subject", "auto")
        subject_values = {value for value, _label in OVERVIEW_SUBJECTS}
        if requested_subject not in subject_values:
            requested_subject = "auto"
        requested_explanation_level = request.args.get(
            "explanation_level", "beginner"
        ).lower()
        if requested_explanation_level not in OVERVIEW_EXPLANATION_LEVELS:
            requested_explanation_level = "beginner"
        return render_template(
            "summaries.html",
            documents=documents,
            saved_summaries=saved_summaries,
            selected_document_id=selected_document_id,
            selected_chapter_index=selected_chapter_index,
            available_chapters=available_chapters,
            selected_summary_length=(
                requested_summary_length
                if requested_summary_length in SUMMARY_LENGTHS
                else "medium"
            ),
            summary_lengths=SUMMARY_LENGTHS,
            overview_subjects=OVERVIEW_SUBJECTS,
            explanation_levels=OVERVIEW_EXPLANATION_LEVELS,
            selected_subject=requested_subject,
            selected_custom_subject=request.args.get("custom_subject", ""),
            selected_explanation_level=requested_explanation_level,
        )

    @app.get("/summaries/<int:summary_id>")
    def summary_detail(summary_id):
        summary = get_db().execute(
            "SELECT summaries.id, summaries.document_id, summaries.title, summaries.content, "
            "summaries.created_at, summaries.summary_length, summaries.summary_type, "
            "summaries.chapter_title, summaries.chapter_index, summaries.subject, "
            "summaries.explanation_level, "
            "documents.title AS document_title, "
            "documents.original_filename "
            "FROM summaries JOIN documents ON documents.id = summaries.document_id "
            "WHERE summaries.id = ?",
            (summary_id,),
        ).fetchone()
        if summary is None:
            abort(404)
        try:
            content = json.loads(summary["content"])
        except json.JSONDecodeError:
            app.logger.exception("Stored summary %s contains invalid JSON", summary_id)
            abort(500, description="This saved summary could not be read.")

        if summary["summary_type"] == "learning_overview":
            states = get_db().execute(
                "SELECT topic_key, is_saved, is_completed "
                "FROM learning_overview_topic_state WHERE summary_id = ?",
                (summary_id,),
            ).fetchall()
            topic_states = {
                state["topic_key"]: {
                    "is_saved": bool(state["is_saved"]),
                    "is_completed": bool(state["is_completed"]),
                }
                for state in states
            }
            topics = content.get("topics", [])
            completed_count = sum(
                topic_states.get(topic["title"].casefold(), {}).get(
                    "is_completed", False
                )
                for topic in topics
            )
            document = get_db().execute(
                "SELECT id, filename, extracted_text FROM documents WHERE id = ?",
                (summary["document_id"],),
            ).fetchone()
            detected_chapters = detect_chapters(get_document_pages(document))
            saved_chapters = {}
            for row in get_db().execute(
                "SELECT id, chapter_index FROM summaries "
                "WHERE document_id = ? AND summary_type = 'learning_overview' "
                "ORDER BY id DESC",
                (summary["document_id"],),
            ).fetchall():
                saved_chapters.setdefault(row["chapter_index"], row["id"])
            for chapter in detected_chapters:
                chapter["saved_summary_id"] = saved_chapters.get(chapter["index"])
            return render_template(
                "learning_overview_detail.html",
                summary=summary,
                content=content,
                chapters=detected_chapters,
                topic_states=topic_states,
                completed_count=completed_count,
                topic_count=len(topics),
            )
        return render_template("summary_detail.html", summary=summary, content=content)

    @app.post("/summaries/<int:summary_id>/topic-state")
    def learning_overview_topic_state(summary_id):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "A JSON request body is required."}), 400
        topic_title = payload.get("topic_title")
        action = payload.get("action")
        enabled = payload.get("enabled")
        if (
            not isinstance(topic_title, str)
            or not topic_title.strip()
            or action not in ("save", "complete")
            or not isinstance(enabled, bool)
        ):
            return jsonify({"error": "The topic update is invalid."}), 400

        db = get_db()
        summary = db.execute(
            "SELECT content, summary_type FROM summaries WHERE id = ?",
            (summary_id,),
        ).fetchone()
        if summary is None:
            abort(404)
        if summary["summary_type"] != "learning_overview":
            return jsonify({"error": "This saved item is not a learning overview."}), 400
        try:
            content = json.loads(summary["content"])
        except json.JSONDecodeError:
            app.logger.exception(
                "Stored learning overview %s contains invalid JSON", summary_id
            )
            abort(500, description="This learning overview could not be read.")

        matching_topic = next(
            (
                topic
                for topic in content.get("topics", [])
                if topic.get("title", "").casefold() == topic_title.strip().casefold()
            ),
            None,
        )
        if matching_topic is None:
            return jsonify({"error": "That topic is not part of this overview."}), 404

        topic_key = matching_topic["title"].casefold()
        state = db.execute(
            "SELECT is_saved, is_completed FROM learning_overview_topic_state "
            "WHERE summary_id = ? AND topic_key = ?",
            (summary_id, topic_key),
        ).fetchone()
        is_saved = bool(state["is_saved"]) if state else False
        is_completed = bool(state["is_completed"]) if state else False
        if action == "save":
            is_saved = enabled
        else:
            is_completed = enabled
        db.execute(
            "INSERT INTO learning_overview_topic_state "
            "(summary_id, topic_key, topic_title, is_saved, is_completed, updated_at) "
            "VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(summary_id, topic_key) DO UPDATE SET "
            "topic_title = excluded.topic_title, is_saved = excluded.is_saved, "
            "is_completed = excluded.is_completed, updated_at = CURRENT_TIMESTAMP",
            (summary_id, topic_key, matching_topic["title"], int(is_saved), int(is_completed)),
        )
        db.commit()
        completed_count = db.execute(
            "SELECT COUNT(*) FROM learning_overview_topic_state "
            "WHERE summary_id = ? AND is_completed = 1",
            (summary_id,),
        ).fetchone()[0]
        return jsonify(
            {
                "ok": True,
                "is_saved": is_saved,
                "is_completed": is_completed,
                "completed_count": completed_count,
                "topic_count": len(content.get("topics", [])),
            }
        )

    @app.post("/summaries/<int:summary_id>/regenerate-topic")
    def regenerate_learning_overview_topic(summary_id):
        db = get_db()
        summary = db.execute(
            "SELECT summaries.document_id, summaries.content, summaries.summary_type, "
            "summaries.chapter_title, summaries.chapter_index, summaries.subject, "
            "summaries.explanation_level, documents.filename, "
            "documents.extracted_text FROM summaries "
            "JOIN documents ON documents.id = summaries.document_id "
            "WHERE summaries.id = ?",
            (summary_id,),
        ).fetchone()
        if summary is None:
            abort(404)
        if summary["summary_type"] != "learning_overview":
            abort(404)
        topic_title = request.form.get("topic_title", "").strip()
        if not topic_title:
            flash("Choose a topic to regenerate.", "error")
            return redirect(url_for("summary_detail", summary_id=summary_id))
        try:
            content = json.loads(summary["content"])
        except json.JSONDecodeError:
            app.logger.exception(
                "Stored learning overview %s contains invalid JSON", summary_id
            )
            abort(500, description="This learning overview could not be read.")
        stored_topic = next(
            (
                topic
                for topic in content.get("topics", [])
                if topic.get("title", "").casefold() == topic_title.casefold()
            ),
            None,
        )
        if stored_topic is None:
            abort(404)

        document = {
            "id": summary["document_id"],
            "filename": summary["filename"],
            "extracted_text": summary["extracted_text"],
        }
        pages = get_document_pages(document)
        chapters = detect_chapters(pages)
        chapter_index = summary["chapter_index"]
        if chapter_index < 0 or chapter_index >= len(chapters):
            flash(
                "The original chapter could not be detected from the current PDF text.",
                "error",
            )
            return redirect(url_for("summary_detail", summary_id=summary_id))
        try:
            regenerated = build_learning_overview(
                summary["document_id"],
                pages,
                chapters[chapter_index],
                focus_topic=topic_title,
                subject=summary["subject"],
                explanation_level=summary["explanation_level"],
            )
        except (LearningOverviewError, RAGServiceError) as error:
            flash(str(error), "error")
            return redirect(url_for("summary_detail", summary_id=summary_id))
        if not regenerated["topics"]:
            flash(
                "The local model could not regenerate this topic from the PDF.",
                "error",
            )
            return redirect(url_for("summary_detail", summary_id=summary_id))
        replacement = regenerated["topics"][0]
        replacement["title"] = stored_topic["title"]
        content["topics"] = [
            replacement
            if topic["title"].casefold() == topic_title.casefold()
            else topic
            for topic in content["topics"]
        ]
        db.execute(
            "UPDATE summaries SET content = ? WHERE id = ?",
            (json.dumps(content, ensure_ascii=False), summary_id),
        )
        db.commit()
        flash(f"Explanation for {topic_title} was regenerated from your notes.", "success")
        return redirect(url_for("summary_detail", summary_id=summary_id))

    @app.get("/summaries/<int:summary_id>/download")
    def download_learning_overview(summary_id):
        summary = get_db().execute(
            "SELECT summaries.title, summaries.content, summaries.summary_type, "
            "documents.original_filename FROM summaries "
            "JOIN documents ON documents.id = summaries.document_id "
            "WHERE summaries.id = ?",
            (summary_id,),
        ).fetchone()
        if summary is None:
            abort(404)
        try:
            content = json.loads(summary["content"])
        except json.JSONDecodeError:
            app.logger.exception("Stored summary %s contains invalid JSON", summary_id)
            abort(500, description="This saved summary could not be downloaded.")
        download = json.dumps(
            {
                "title": summary["title"],
                "source_document": summary["original_filename"],
                "type": summary["summary_type"],
                "content": content,
            },
            ensure_ascii=False,
            indent=2,
        )
        filename = secure_filename(summary["title"]) or "studywise-overview"
        return Response(
            download,
            mimetype="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}.json"'
            },
        )

    @app.get("/tools/revision")
    def smart_revision():
        db = get_db()
        documents = db.execute(
            "SELECT id, title, filename, original_filename, extracted_text "
            "FROM documents ORDER BY uploaded_at DESC"
        ).fetchall()
        selected_document_id = request.args.get("document_id", type=int)
        if selected_document_id is not None:
            selected_document = next(
                (doc for doc in documents if doc["id"] == selected_document_id),
                None,
            )
            if selected_document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("smart_revision"))
            selected_documents = [selected_document]
        else:
            selected_documents = documents

        for document in selected_documents:
            if document["extracted_text"].strip():
                sync_revision_topics(document)
        db.commit()

        topic_filter = (
            "WHERE revision_topics.document_id = ?"
            if selected_document_id is not None
            else ""
        )
        parameters = (
            (selected_document_id,) if selected_document_id is not None else ()
        )
        topics = db.execute(
            "SELECT revision_topics.id, revision_topics.document_id, "
            "revision_topics.title, revision_schedules.due_at, "
            "revision_schedules.interval_days, revision_schedules.repetitions, "
            "revision_schedules.learner_status, revision_schedules.last_quality, "
            "CASE WHEN datetime(revision_schedules.due_at) <= datetime('now') "
            "THEN 1 ELSE 0 END AS is_due, "
            "documents.title AS document_title, documents.original_filename, "
            "(SELECT id FROM flashcard_decks "
            "WHERE revision_topic_id = revision_topics.id "
            "ORDER BY created_at DESC, id DESC LIMIT 1) AS flashcard_deck_id, "
            "(SELECT id FROM quizzes "
            "WHERE revision_topic_id = revision_topics.id "
            "ORDER BY created_at DESC, id DESC LIMIT 1) AS revision_quiz_id "
            "FROM revision_topics "
            "JOIN documents ON documents.id = revision_topics.document_id "
            "LEFT JOIN revision_schedules "
            "ON revision_schedules.topic_id = revision_topics.id "
            f"{topic_filter} "
            "ORDER BY CASE WHEN datetime(revision_schedules.due_at) <= datetime('now') "
            "THEN 0 ELSE 1 END, revision_schedules.due_at, "
            "revision_topics.title COLLATE NOCASE",
            parameters,
        ).fetchall()
        due_topics = [
            topic
            for topic in topics
            if topic["is_due"]
        ]
        completed_sessions = db.execute(
            "SELECT COUNT(*) FROM revision_sessions "
            "WHERE completed_at >= datetime('now', '-7 days')"
            + (
                " AND document_id = ?"
                if selected_document_id is not None
                else ""
            ),
            parameters,
        ).fetchone()[0]
        today = datetime.now(timezone.utc).date()
        last_day = today + timedelta(days=6)
        due_by_day = {
            row["review_day"]: row["count"]
            for row in db.execute(
                "SELECT date(revision_schedules.due_at) AS review_day, "
                "COUNT(*) AS count FROM revision_schedules "
                "JOIN revision_topics ON revision_topics.id = revision_schedules.topic_id "
                "WHERE date(revision_schedules.due_at) BETWEEN ? AND ? "
                + (
                    "AND revision_topics.document_id = ? "
                    if selected_document_id is not None
                    else ""
                )
                + "GROUP BY date(revision_schedules.due_at)",
                (
                    today.isoformat(),
                    last_day.isoformat(),
                    *((selected_document_id,) if selected_document_id is not None else ()),
                ),
            ).fetchall()
        }
        completed_by_day = {
            row["review_day"]: row["count"]
            for row in db.execute(
                "SELECT date(revision_sessions.completed_at) AS review_day, "
                "COUNT(*) AS count FROM revision_sessions "
                "WHERE date(revision_sessions.completed_at) BETWEEN ? AND ? "
                + (
                    "AND revision_sessions.document_id = ? "
                    if selected_document_id is not None
                    else ""
                )
                + "GROUP BY date(revision_sessions.completed_at)",
                (
                    today.isoformat(),
                    last_day.isoformat(),
                    *((selected_document_id,) if selected_document_id is not None else ()),
                ),
            ).fetchall()
        }
        revision_calendar = [
            {
                "iso_date": (today + timedelta(days=offset)).isoformat(),
                "label": (today + timedelta(days=offset)).strftime("%a"),
                "date_label": (today + timedelta(days=offset)).strftime("%b %d"),
                "due_count": due_by_day.get(
                    (today + timedelta(days=offset)).isoformat(), 0
                ),
                "completed_count": completed_by_day.get(
                    (today + timedelta(days=offset)).isoformat(), 0
                ),
                "is_today": offset == 0,
            }
            for offset in range(7)
        ]
        metrics = {
            "total_topics": len(topics),
            "due_topics": len(due_topics),
            "completed_this_week": completed_sessions,
            "understood_topics": sum(
                topic["learner_status"] == "understood" for topic in topics
            ),
        }
        return render_template(
            "smart_revision.html",
            documents=documents,
            selected_document_id=selected_document_id,
            topics=topics,
            due_topics=due_topics,
            metrics=metrics,
            revision_calendar=revision_calendar,
        )

    @app.post("/tools/revision/topics/<int:topic_id>/review")
    def review_revision_topic(topic_id):
        db = get_db()
        rating = request.form.get("rating", "")
        if rating not in REVISION_RATINGS:
            flash("Choose Again, Hard, Good, or Easy to save your review.", "error")
            return redirect(url_for("smart_revision"))
        topic = db.execute(
            "SELECT id, document_id, title FROM revision_topics WHERE id = ?",
            (topic_id,),
        ).fetchone()
        if topic is None:
            abort(404)
        schedule = db.execute(
            "SELECT interval_days, repetitions, ease_factor "
            "FROM revision_schedules WHERE topic_id = ?",
            (topic_id,),
        ).fetchone()
        if schedule is None:
            db.execute(
                "INSERT INTO revision_schedules (topic_id) VALUES (?)",
                (topic_id,),
            )
            schedule = {"interval_days": 0, "repetitions": 0, "ease_factor": 2.5}
        try:
            next_review = schedule_next_review(
                rating,
                interval_days=schedule["interval_days"],
                repetitions=schedule["repetitions"],
                ease_factor=schedule["ease_factor"],
            )
        except ValueError as error:
            flash(str(error), "error")
            return redirect(
                url_for("smart_revision", document_id=topic["document_id"])
            )

        session_cursor = db.execute(
            "INSERT INTO revision_sessions "
            "(document_id, topic_id, session_type, quality) "
            "VALUES (?, ?, 'self_review', ?)",
            (topic["document_id"], topic_id, next_review["quality"]),
        )
        db.execute(
            "INSERT INTO revision_history "
            "(session_id, topic_id, quality, previous_interval_days, "
            "next_interval_days, due_at, feedback) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_cursor.lastrowid,
                topic_id,
                next_review["quality"],
                schedule["interval_days"],
                next_review["interval_days"],
                next_review["due_at"],
                rating,
            ),
        )
        db.execute(
            "UPDATE revision_schedules SET due_at = ?, interval_days = ?, "
            "ease_factor = ?, repetitions = ?, learner_status = ?, "
            "last_quality = ?, updated_at = CURRENT_TIMESTAMP WHERE topic_id = ?",
            (
                next_review["due_at"],
                next_review["interval_days"],
                next_review["ease_factor"],
                next_review["repetitions"],
                next_review["learner_status"],
                next_review["quality"],
                topic_id,
            ),
        )
        db.commit()
        flash(
            f"Review saved for {topic['title']}. Next review: "
            f"{next_review['due_at'][:10]}.",
            "success",
        )
        return redirect(
            url_for("smart_revision", document_id=topic["document_id"])
        )

    @app.post("/tools/revision/topics/<int:topic_id>/materials")
    def generate_revision_material(topic_id):
        db = get_db()
        material_kind = request.form.get("kind", "")
        if material_kind not in ("flashcards", "quiz"):
            flash("Choose flashcards or a quiz for this revision topic.", "error")
            return redirect(url_for("smart_revision"))
        topic = db.execute(
            "SELECT revision_topics.id, revision_topics.document_id, "
            "revision_topics.title, documents.title AS document_title, "
            "documents.filename, documents.original_filename, "
            "documents.extracted_text FROM revision_topics "
            "JOIN documents ON documents.id = revision_topics.document_id "
            "WHERE revision_topics.id = ?",
            (topic_id,),
        ).fetchone()
        if topic is None:
            abort(404)
        if not topic["extracted_text"].strip():
            flash("This PDF has no extracted text for revision practice.", "error")
            return redirect(
                url_for("smart_revision", document_id=topic["document_id"])
            )
        try:
            retrieval = retrieve_relevant_context(
                topic["title"],
                topic["document_id"],
                get_document_pages(
                    {
                        "id": topic["document_id"],
                        "filename": topic["filename"],
                        "extracted_text": topic["extracted_text"],
                    }
                ),
                db,
                app.config["SENTENCE_TRANSFORMER_MODEL"],
            )
            if material_kind == "flashcards":
                cards = generate_flashcards(
                    retrieval["context"],
                    5,
                    app.config["OLLAMA_CHAT_MODEL"],
                    **ollama_completion_options(),
                )
                deck_name = f"{topic['title']} · Revision cards"[:120]
                cursor = db.execute(
                    "INSERT INTO flashcard_decks "
                    "(document_id, deck_name, card_count, revision_topic_id) "
                    "VALUES (?, ?, ?, ?)",
                    (
                        topic["document_id"],
                        deck_name,
                        len(cards),
                        topic_id,
                    ),
                )
                deck_id = cursor.lastrowid
                db.executemany(
                    "INSERT INTO flashcards (deck_id, position, front, back) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (deck_id, position, card["front"], card["back"])
                        for position, card in enumerate(cards)
                    ],
                )
                db.commit()
                flash("Topic flashcards were generated and saved.", "success")
                return redirect(url_for("flashcard_study", deck_id=deck_id))

            questions = generate_mcqs(
                retrieval["context"],
                5,
                "medium",
                app.config["OLLAMA_CHAT_MODEL"],
                **ollama_completion_options(),
            )
            for question in questions:
                question["topic"] = topic["title"]
                question["topic_id"] = topic_id
            quiz_name = f"{topic['title']} · Revision quiz"[:120]
            cursor = db.execute(
                "INSERT INTO quizzes "
                "(document_id, quiz_name, difficulty, total_questions, "
                "questions_json, revision_topic_id) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    topic["document_id"],
                    quiz_name,
                    "medium",
                    len(questions),
                    json.dumps({"questions": questions}, ensure_ascii=False),
                    topic_id,
                ),
            )
            db.commit()
            flash("Topic quiz was generated and saved.", "success")
            return redirect(url_for("quiz_play", quiz_id=cursor.lastrowid))
        except (RAGServiceError, FlashcardServiceError, QuizServiceError) as error:
            db.rollback()
            flash(str(error), "error")
            return redirect(
                url_for("smart_revision", document_id=topic["document_id"])
            )

    @app.route("/tools/video-tutor", methods=["GET", "POST"])
    def video_tutor():
        db = get_db()
        if request.method == "POST":
            document_id = request.form.get("document_id", type=int)
            chapter_index = request.form.get("chapter_index", type=int)
            explanation_level = (
                request.form.get("explanation_level", "beginner").strip().lower()
            )
            action = request.form.get("action", "video")
            if document_id is None or chapter_index is None:
                flash("Choose a PDF and chapter before generating lesson material.", "error")
                return redirect(url_for("video_tutor"))
            if explanation_level not in VIDEO_EXPLANATION_LEVELS:
                flash("Choose Beginner, Intermediate, or Advanced.", "error")
                return redirect(url_for("video_tutor", document_id=document_id))
            if action not in ("storyboard", "video"):
                flash("Choose a valid lesson-generation action.", "error")
                return redirect(url_for("video_tutor", document_id=document_id))

            document = db.execute(
                "SELECT id, title, filename, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                flash("That PDF could not be found. Choose another document.", "error")
                return redirect(url_for("video_tutor"))
            if not document["extracted_text"].strip():
                flash(
                    "This PDF has no selectable text for a video lesson. "
                    "Choose a text-based PDF.",
                    "error",
                )
                return redirect(url_for("video_tutor", document_id=document_id))

            chapters = detect_chapters(get_document_pages(document))
            if chapter_index < 0 or chapter_index >= len(chapters):
                flash("Choose a valid chapter from this PDF.", "error")
                return redirect(url_for("video_tutor", document_id=document_id))

            local_ai = get_local_ai_status(
                app.config["OLLAMA_BASE_URL"],
                app.config["OLLAMA_CHAT_MODEL"],
                app.config["SENTENCE_TRANSFORMER_MODEL"],
            )
            if not local_ai["ready"]:
                flash(str(local_ai["message"]), "error")
                return redirect(
                    url_for(
                        "video_tutor",
                        document_id=document_id,
                        chapter_index=chapter_index,
                        explanation_level=explanation_level,
                    )
                )

            if action == "storyboard":
                pillow_status = video_tool_status()["pillow"]
                if not pillow_status["available"]:
                    flash(pillow_status["message"], "error")
                    return redirect(
                        url_for(
                            "video_tutor",
                            document_id=document_id,
                            chapter_index=chapter_index,
                            explanation_level=explanation_level,
                        )
                    )
                existing_storyboard = db.execute(
                    "SELECT id FROM video_storyboards WHERE document_id = ? "
                    "AND chapter_id = ? AND explanation_level = ? AND status IN "
                    "('queued', 'generating_script', 'rendering_slides') "
                    "ORDER BY id DESC LIMIT 1",
                    (document_id, chapter_index, explanation_level),
                ).fetchone()
                if existing_storyboard is not None:
                    return redirect(
                        url_for(
                            "video_tutor",
                            document_id=document_id,
                            chapter_index=chapter_index,
                            explanation_level=explanation_level,
                            storyboard_id=existing_storyboard["id"],
                        )
                    )

                chapter = chapters[chapter_index]
                cursor = db.execute(
                    "INSERT INTO video_storyboards "
                    "(document_id, chapter_id, chapter_title, title, "
                    "explanation_level, status, progress, status_message) "
                    "VALUES (?, ?, ?, ?, ?, 'queued', 0, ?)",
                    (
                        document_id,
                        chapter_index,
                        chapter["title"],
                        f"{document['title'] or document['original_filename']} — "
                        f"{chapter['title']}"[:120],
                        explanation_level,
                        "Your teaching script and slides are queued.",
                    ),
                )
                storyboard_id = cursor.lastrowid
                db.commit()
                if app.config.get("VIDEO_TUTOR_SYNCHRONOUS"):
                    run_video_storyboard_job(
                        storyboard_id,
                        document_id,
                        chapter_index,
                        explanation_level,
                    )
                else:
                    try:
                        app.extensions["video_tutor_executor"].submit(
                            run_video_storyboard_job,
                            storyboard_id,
                            document_id,
                            chapter_index,
                            explanation_level,
                        )
                    except RuntimeError as error:
                        app.logger.exception(
                            "Video storyboard %s could not be queued", storyboard_id
                        )
                        db.execute(
                            "UPDATE video_storyboards SET status = 'failed', "
                            "status_message = 'Teaching slide generation could not start.', "
                            "error_message = ?, updated_at = CURRENT_TIMESTAMP "
                            "WHERE id = ?",
                            (str(error), storyboard_id),
                        )
                        db.commit()
                return redirect(
                    url_for(
                        "video_tutor",
                        document_id=document_id,
                        chapter_index=chapter_index,
                        explanation_level=explanation_level,
                        storyboard_id=storyboard_id,
                    )
                )

            tools = video_tool_status()
            missing_tools = [
                tools[name]["message"]
                for name in ("ffmpeg", "piper", "pillow")
                if not tools[name]["available"]
            ]
            if missing_tools:
                flash(" ".join(missing_tools), "error")
                return redirect(
                    url_for(
                        "video_tutor",
                        document_id=document_id,
                        chapter_index=chapter_index,
                        explanation_level=explanation_level,
                    )
                )

            existing_job = db.execute(
                "SELECT id FROM video_tutorials WHERE document_id = ? "
                "AND chapter_id = ? AND explanation_level = ? AND status IN "
                "('queued', 'generating_script', 'generating_narration', "
                "'rendering_slides', 'assembling_video') "
                "ORDER BY id DESC LIMIT 1",
                (document_id, chapter_index, explanation_level),
            ).fetchone()
            if existing_job is not None:
                return redirect(
                    url_for(
                        "video_tutor",
                        document_id=document_id,
                        chapter_index=chapter_index,
                        explanation_level=explanation_level,
                        video_id=existing_job["id"],
                    )
                )

            chapter = chapters[chapter_index]
            cursor = db.execute(
                "INSERT INTO video_tutorials "
                "(document_id, chapter_id, chapter_title, title, explanation_level, "
                "status, progress, status_message) "
                "VALUES (?, ?, ?, ?, ?, 'queued', 0, ?)",
                (
                    document_id,
                    chapter_index,
                    chapter["title"],
                    f"{document['title'] or document['original_filename']} — "
                    f"{chapter['title']}"[:120],
                    explanation_level,
                    "Your local video lesson is queued.",
                ),
            )
            video_id = cursor.lastrowid
            db.commit()
            if app.config.get("VIDEO_TUTOR_SYNCHRONOUS"):
                run_video_tutor_job(
                    video_id, document_id, chapter_index, explanation_level
                )
            else:
                try:
                    app.extensions["video_tutor_executor"].submit(
                        run_video_tutor_job,
                        video_id,
                        document_id,
                        chapter_index,
                        explanation_level,
                    )
                except RuntimeError as error:
                    app.logger.exception(
                        "Video tutorial %s could not be queued", video_id
                    )
                    db.execute(
                        "UPDATE video_tutorials SET status = 'failed', "
                        "status_message = 'Video generation could not start.', "
                        "error_message = ?, updated_at = CURRENT_TIMESTAMP "
                        "WHERE id = ?",
                        (str(error), video_id),
                    )
                    db.commit()
            return redirect(
                url_for(
                    "video_tutor",
                    document_id=document_id,
                    chapter_index=chapter_index,
                    explanation_level=explanation_level,
                    video_id=video_id,
                )
            )

        documents = db.execute(
            "SELECT id, title, filename, original_filename, extracted_text "
            "FROM documents ORDER BY uploaded_at DESC"
        ).fetchall()
        selected_document_id = request.args.get("document_id", type=int)
        video_id = request.args.get("video_id", type=int)
        storyboard_id = request.args.get("storyboard_id", type=int)
        selected_video = None
        if video_id is not None:
            selected_video = db.execute(
                "SELECT video_tutorials.*, documents.title AS document_title, "
                "documents.original_filename FROM video_tutorials "
                "JOIN documents ON documents.id = video_tutorials.document_id "
                "WHERE video_tutorials.id = ?",
                (video_id,),
            ).fetchone()
            if selected_video is None:
                abort(404)
            selected_document_id = selected_video["document_id"]

        selected_storyboard = None
        if storyboard_id is not None:
            selected_storyboard = db.execute(
                "SELECT video_storyboards.*, documents.title AS document_title, "
                "documents.original_filename FROM video_storyboards "
                "JOIN documents ON documents.id = video_storyboards.document_id "
                "WHERE video_storyboards.id = ?",
                (storyboard_id,),
            ).fetchone()
            if selected_storyboard is None:
                abort(404)
            selected_document_id = selected_storyboard["document_id"]

        selected_document = None
        if selected_document_id is not None:
            selected_document = db.execute(
                "SELECT id, title, filename, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (selected_document_id,),
            ).fetchone()
            if selected_document is None:
                flash("That PDF could not be found. Choose another document.", "error")
                return redirect(url_for("video_tutor"))
        available_chapters = (
            detect_chapters(get_document_pages(selected_document))
            if selected_document and selected_document["extracted_text"].strip()
            else []
        )
        selected_chapter_index = request.args.get("chapter_index", type=int)
        if selected_chapter_index is None:
            if selected_storyboard is not None:
                selected_chapter_index = selected_storyboard["chapter_id"]
            elif selected_video is not None:
                selected_chapter_index = selected_video["chapter_id"]
        selected_explanation_level = request.args.get("explanation_level")
        if selected_explanation_level not in VIDEO_EXPLANATION_LEVELS:
            if selected_storyboard is not None:
                selected_explanation_level = selected_storyboard["explanation_level"]
            elif selected_video is not None:
                selected_explanation_level = selected_video["explanation_level"]
            else:
                selected_explanation_level = "beginner"

        storyboard_scenes = []
        if selected_storyboard is not None and selected_storyboard["status"] == "completed":
            try:
                storyboard_script = json.loads(selected_storyboard["script_json"])
                storyboard_slides = json.loads(selected_storyboard["slides_json"])
                if not isinstance(storyboard_script, dict):
                    raise ValueError("The saved teaching script is invalid.")
                script_scenes = storyboard_script.get("scenes", [])
                if not isinstance(script_scenes, list) or not isinstance(
                    storyboard_slides, list
                ):
                    raise ValueError("The saved scene or slide list is invalid.")
                for index, scene in enumerate(script_scenes):
                    if not isinstance(scene, dict) or index >= len(storyboard_slides):
                        continue
                    slide = storyboard_slides[index]
                    if not isinstance(slide, dict):
                        continue
                    filename = slide.get("filename")
                    if (
                        not isinstance(filename, str)
                        or Path(filename).name != filename
                    ):
                        continue
                    storyboard_scenes.append(
                        {
                            "scene": scene,
                            "slide_title": slide.get("title", scene.get("title", "")),
                            "slide_url": url_for(
                                "stream_video_storyboard_slide",
                                storyboard_id=selected_storyboard["id"],
                                slide_index=index,
                            ),
                        }
                    )
            except (json.JSONDecodeError, TypeError, ValueError):
                app.logger.exception(
                    "Saved video storyboard %s could not be read",
                    selected_storyboard["id"],
                )

        saved_videos = db.execute(
            "SELECT video_tutorials.id, video_tutorials.document_id, "
            "video_tutorials.chapter_id, video_tutorials.chapter_title, "
            "video_tutorials.title, video_tutorials.explanation_level, "
            "video_tutorials.status, "
            "video_tutorials.created_at, documents.title AS document_title, "
            "documents.original_filename FROM video_tutorials "
            "JOIN documents ON documents.id = video_tutorials.document_id "
            "ORDER BY video_tutorials.created_at DESC, video_tutorials.id DESC "
            "LIMIT 30"
        ).fetchall()
        saved_storyboards = db.execute(
            "SELECT video_storyboards.id, video_storyboards.document_id, "
            "video_storyboards.chapter_id, video_storyboards.chapter_title, "
            "video_storyboards.title, video_storyboards.explanation_level, "
            "video_storyboards.status, video_storyboards.created_at, "
            "documents.title AS document_title, documents.original_filename "
            "FROM video_storyboards "
            "JOIN documents ON documents.id = video_storyboards.document_id "
            "ORDER BY video_storyboards.created_at DESC, video_storyboards.id DESC "
            "LIMIT 30"
        ).fetchall()
        return render_template(
            "video_tutor.html",
            documents=documents,
            selected_document=selected_document,
            selected_document_id=selected_document_id,
            available_chapters=available_chapters,
            selected_chapter_index=selected_chapter_index,
            explanation_levels=VIDEO_EXPLANATION_LEVELS,
            selected_explanation_level=selected_explanation_level,
            saved_videos=saved_videos,
            saved_storyboards=saved_storyboards,
            selected_video=selected_video,
            selected_storyboard=selected_storyboard,
            storyboard_scenes=storyboard_scenes,
            tools=video_tool_status(),
            local_ai=get_local_ai_status(
                app.config["OLLAMA_BASE_URL"],
                app.config["OLLAMA_CHAT_MODEL"],
                app.config["SENTENCE_TRANSFORMER_MODEL"],
            ),
        )

    @app.get("/api/video-tutor/<int:video_id>/status")
    def video_tutor_job_status(video_id):
        video = get_db().execute(
            "SELECT id, status, progress, status_message, error_message, video_path "
            "FROM video_tutorials WHERE id = ?",
            (video_id,),
        ).fetchone()
        if video is None:
            abort(404)
        result = {
            "id": video["id"],
            "status": video["status"],
            "progress": video["progress"],
            "message": video["status_message"],
            "error": video["error_message"],
        }
        if video["status"] == "completed" and video["video_path"]:
            result["video_url"] = url_for(
                "stream_video_tutorial", video_id=video_id
            )
            result["page_url"] = url_for(
                "video_tutor", video_id=video_id
            )
        return jsonify(result)

    @app.get("/api/video-storyboards/<int:storyboard_id>/status")
    def video_storyboard_job_status(storyboard_id):
        storyboard = get_db().execute(
            "SELECT id, status, progress, status_message, error_message "
            "FROM video_storyboards WHERE id = ?",
            (storyboard_id,),
        ).fetchone()
        if storyboard is None:
            abort(404)
        result = {
            "id": storyboard["id"],
            "status": storyboard["status"],
            "progress": storyboard["progress"],
            "message": storyboard["status_message"],
            "error": storyboard["error_message"],
        }
        if storyboard["status"] == "completed":
            result["page_url"] = url_for(
                "video_tutor", storyboard_id=storyboard_id
            )
        return jsonify(result)

    @app.get("/video-tutorials/<int:video_id>/video")
    def stream_video_tutorial(video_id):
        video = get_db().execute(
            "SELECT video_path, status FROM video_tutorials WHERE id = ?",
            (video_id,),
        ).fetchone()
        if (
            video is None
            or video["status"] != "completed"
            or not video["video_path"]
            or Path(video["video_path"]).name != video["video_path"]
        ):
            abort(404)
        return send_from_directory(
            app.config["VIDEO_OUTPUT_FOLDER"],
            video["video_path"],
            mimetype="video/mp4",
            as_attachment=False,
            conditional=True,
        )

    @app.get("/video-storyboards/<int:storyboard_id>/slides/<int:slide_index>")
    def stream_video_storyboard_slide(storyboard_id, slide_index):
        storyboard = get_db().execute(
            "SELECT status, slides_json FROM video_storyboards WHERE id = ?",
            (storyboard_id,),
        ).fetchone()
        if storyboard is None or storyboard["status"] != "completed":
            abort(404)
        try:
            slides = json.loads(storyboard["slides_json"])
        except (json.JSONDecodeError, TypeError):
            abort(404)
        if not isinstance(slides, list) or not 0 <= slide_index < len(slides):
            abort(404)
        slide = slides[slide_index]
        filename = slide.get("filename") if isinstance(slide, dict) else None
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.startswith("studywise-storyboard-")
            or not filename.endswith(".png")
        ):
            abort(404)
        return send_from_directory(
            app.config["VIDEO_OUTPUT_FOLDER"],
            filename,
            mimetype="image/png",
            as_attachment=False,
            conditional=True,
        )

    @app.get("/video-tutorials/<int:video_id>/subtitles")
    def stream_video_subtitles(video_id):
        video = get_db().execute(
            "SELECT subtitle_vtt_path, status FROM video_tutorials WHERE id = ?",
            (video_id,),
        ).fetchone()
        if (
            video is None
            or video["status"] != "completed"
            or not video["subtitle_vtt_path"]
            or Path(video["subtitle_vtt_path"]).name
            != video["subtitle_vtt_path"]
        ):
            abort(404)
        return send_from_directory(
            app.config["VIDEO_OUTPUT_FOLDER"],
            video["subtitle_vtt_path"],
            mimetype="text/vtt",
            as_attachment=False,
            conditional=True,
        )

    @app.route("/tools/flashcards", methods=["GET", "POST"])
    def flashcards():
        db = get_db()
        if request.method == "POST":
            document_id = request.form.get("document_id", type=int)
            card_count = request.form.get("number_of_cards", type=int)
            if document_id is None:
                flash("Choose a document before generating flashcards.", "error")
                return redirect(url_for("flashcards"))

            document = db.execute(
                "SELECT id, title, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("flashcards"))
            if not document["extracted_text"].strip():
                flash(
                    "This PDF has no extracted text to use for flashcards. "
                    "Upload a text-based PDF first.",
                    "error",
                )
                return redirect(url_for("flashcards", document_id=document_id))
            if (
                card_count is None
                or not MIN_FLASHCARDS <= card_count <= MAX_FLASHCARDS
            ):
                flash(
                    f"Choose between {MIN_FLASHCARDS} and {MAX_FLASHCARDS} flashcards.",
                    "error",
                )
                return redirect(url_for("flashcards", document_id=document_id))

            try:
                cards = generate_flashcards(
                    document["extracted_text"],
                    card_count,
                    app.config["OLLAMA_CHAT_MODEL"],
                    **ollama_completion_options(),
                )
            except FlashcardServiceError as error:
                flash(str(error), "error")
                return redirect(url_for("flashcards", document_id=document_id))

            document_title = document["title"] or document["original_filename"]
            deck_name = f"{document_title} flashcards"[:120]
            cursor = db.execute(
                "INSERT INTO flashcard_decks (document_id, deck_name, card_count) "
                "VALUES (?, ?, ?)",
                (document_id, deck_name, len(cards)),
            )
            deck_id = cursor.lastrowid
            db.executemany(
                "INSERT INTO flashcards (deck_id, position, front, back) "
                "VALUES (?, ?, ?, ?)",
                [
                    (deck_id, position, card["front"], card["back"])
                    for position, card in enumerate(cards)
                ],
            )
            db.commit()
            return redirect(url_for("flashcard_study", deck_id=deck_id))

        documents = db.execute(
            "SELECT id, title, original_filename FROM documents "
            "ORDER BY uploaded_at DESC"
        ).fetchall()
        saved_decks = db.execute(
            "SELECT flashcard_decks.id, flashcard_decks.deck_name, "
            "flashcard_decks.card_count, flashcard_decks.created_at, "
            "documents.title AS document_title, documents.original_filename "
            "FROM flashcard_decks "
            "JOIN documents ON documents.id = flashcard_decks.document_id "
            "ORDER BY flashcard_decks.created_at DESC"
        ).fetchall()
        return render_template(
            "flashcards.html",
            documents=documents,
            saved_decks=saved_decks,
            selected_document_id=request.args.get("document_id", type=int),
            minimum_cards=MIN_FLASHCARDS,
            maximum_cards=MAX_FLASHCARDS,
        )

    @app.get("/flashcard-decks/<int:deck_id>")
    def flashcard_study(deck_id):
        db = get_db()
        deck = db.execute(
            "SELECT flashcard_decks.id, flashcard_decks.deck_name, "
            "flashcard_decks.card_count, flashcard_decks.created_at, "
            "documents.title AS document_title, documents.original_filename "
            "FROM flashcard_decks "
            "JOIN documents ON documents.id = flashcard_decks.document_id "
            "WHERE flashcard_decks.id = ?",
            (deck_id,),
        ).fetchone()
        if deck is None:
            abort(404)

        cards = [
            dict(card)
            for card in db.execute(
                "SELECT front, back FROM flashcards "
                "WHERE deck_id = ? ORDER BY position",
                (deck_id,),
            ).fetchall()
        ]
        if len(cards) != deck["card_count"]:
            app.logger.error("Flashcard deck %s has an incomplete card list", deck_id)
            abort(500, description="This flashcard deck could not be loaded.")

        return render_template("flashcard_study.html", deck=deck, cards=cards)

    @app.route("/tools/chat-with-notes", methods=["GET", "POST"])
    def chat_with_notes():
        db = get_db()
        if request.method == "POST":
            document_id = request.form.get("document_id", type=int)
            question = request.form.get("question", "")
            if document_id is None:
                flash("Choose a document before asking a question.", "error")
                return redirect(url_for("chat_with_notes"))
            if not question.strip():
                flash("Type a question about your notes before sending.", "error")
                return redirect(url_for("chat_with_notes", document_id=document_id))
            if len(question.strip()) > 2000:
                flash("Questions must be 2000 characters or fewer.", "error")
                return redirect(url_for("chat_with_notes", document_id=document_id))

            document = db.execute(
                "SELECT id, title, filename, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("chat_with_notes"))
            pages = get_document_pages(document)

            history = [
                dict(message)
                for message in reversed(
                    db.execute(
                        "SELECT role, content FROM chat_messages "
                        "WHERE document_id = ? ORDER BY id DESC LIMIT 8",
                        (document_id,),
                    ).fetchall()
                )
            ]
            try:
                result = answer_question(
                    question,
                    document_id,
                    pages,
                    db,
                    app.config["OLLAMA_CHAT_MODEL"],
                    app.config["SENTENCE_TRANSFORMER_MODEL"],
                    history=history,
                    **ollama_completion_options(),
                )
            except RAGServiceError as error:
                flash(str(error), "error")
                return redirect(url_for("chat_with_notes", document_id=document_id))

            db.execute(
                "INSERT INTO chat_messages (document_id, role, content) "
                "VALUES (?, 'user', ?)",
                (document_id, question.strip()),
            )
            db.execute(
                "INSERT INTO chat_messages "
                "(document_id, role, content, sources_json) VALUES (?, 'assistant', ?, ?)",
                (
                    document_id,
                    result["answer"],
                    json.dumps(result["sources"], ensure_ascii=False),
                ),
            )
            db.commit()
            return redirect(url_for("chat_with_notes", document_id=document_id))

        documents = db.execute(
            "SELECT id, title, original_filename FROM documents "
            "ORDER BY uploaded_at DESC"
        ).fetchall()
        selected_document_id = request.args.get("document_id", type=int)
        document = None
        messages = []
        if selected_document_id is not None:
            document = db.execute(
                "SELECT id, title, original_filename FROM documents WHERE id = ?",
                (selected_document_id,),
            ).fetchone()
            if document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("chat_with_notes"))

            rows = db.execute(
                "SELECT role, content, sources_json, created_at "
                "FROM chat_messages WHERE document_id = ? ORDER BY id",
                (selected_document_id,),
            ).fetchall()
            try:
                messages = [
                    {
                        **dict(message),
                        "sources": json.loads(message["sources_json"]),
                    }
                    for message in rows
                ]
            except json.JSONDecodeError as error:
                app.logger.exception(
                    "Stored chat messages for document %s contain invalid sources JSON",
                    selected_document_id,
                )
                abort(500, description="This chat history could not be read.")

        return render_template(
            "chat_with_notes.html",
            documents=documents,
            document=document,
            messages=messages,
            selected_document_id=selected_document_id,
        )

    @app.route("/tools/explain-concept", methods=["GET", "POST"])
    def explain_concept_page():
        db = get_db()
        if request.method == "POST":
            document_id = request.form.get("document_id", type=int)
            concept = request.form.get("concept", "").strip()
            style = request.form.get("style", "beginner").strip().lower()
            if document_id is None:
                flash("Choose a document before asking for an explanation.", "error")
                return redirect(url_for("explain_concept_page"))
            if not concept:
                flash("Enter or select a concept to explain.", "error")
                return redirect(
                    url_for("explain_concept_page", document_id=document_id)
                )
            if len(concept) > 300:
                flash("Concepts must be 300 characters or fewer.", "error")
                return redirect(
                    url_for(
                        "explain_concept_page",
                        document_id=document_id,
                        style=style,
                    )
                )
            if style not in EXPLANATION_STYLES:
                flash(
                    "Choose Beginner, Detailed, or Exam preparation style.",
                    "error",
                )
                return redirect(
                    url_for(
                        "explain_concept_page",
                        document_id=document_id,
                        concept=concept,
                    )
                )

            document = db.execute(
                "SELECT id, title, filename, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("explain_concept_page"))
            if not document["extracted_text"].strip():
                flash(
                    "This PDF has no extracted text to explain. Upload a text-based PDF first.",
                    "error",
                )
                return redirect(
                    url_for("explain_concept_page", document_id=document_id)
                )
            try:
                explanation = explain_concept(
                    concept,
                    style,
                    document_id,
                    get_document_pages(document),
                    db,
                    app.config["OLLAMA_CHAT_MODEL"],
                    app.config["SENTENCE_TRANSFORMER_MODEL"],
                    **ollama_completion_options(),
                )
            except ExplanationServiceError as error:
                flash(str(error), "error")
                return redirect(
                    url_for(
                        "explain_concept_page",
                        document_id=document_id,
                        concept=concept,
                        style=style,
                    )
                )

            selected_document_id = document_id
        else:
            selected_document_id = request.args.get("document_id", type=int)
            concept = request.args.get("concept", "")
            style = request.args.get("style", "beginner").lower()
            if style not in EXPLANATION_STYLES:
                style = "beginner"
            explanation = None

        documents = db.execute(
            "SELECT id, title, original_filename FROM documents "
            "ORDER BY uploaded_at DESC"
        ).fetchall()
        document = None
        concept_suggestions = []
        if selected_document_id is not None:
            document = db.execute(
                "SELECT id, title, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (selected_document_id,),
            ).fetchone()
            if document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("explain_concept_page"))
            concept_suggestions = extract_concept_suggestions(
                document["extracted_text"]
            )

        return render_template(
            "explain_concept.html",
            documents=documents,
            document=document,
            selected_document_id=selected_document_id,
            concept=concept,
            style=style,
            explanation=explanation,
            concept_suggestions=concept_suggestions,
            explanation_styles=EXPLANATION_STYLES,
            style_labels={
                "beginner": "Beginner",
                "detailed": "Detailed",
                "exam": "Exam preparation",
            },
        )

    @app.route("/tools/quiz-generator", methods=["GET", "POST"])
    def quiz_generator():
        db = get_db()
        if request.method == "POST":
            document_id = request.form.get("document_id", type=int)
            question_count = request.form.get("number_of_questions", type=int)
            difficulty = request.form.get("difficulty", "").lower()
            quiz_name = request.form.get("quiz_name", "").strip()

            if document_id is None:
                flash("Choose a document before generating a quiz.", "error")
                return redirect(url_for("quiz_generator"))
            document = db.execute(
                "SELECT id, title, original_filename, extracted_text "
                "FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if document is None:
                flash("That document could not be found. Choose another PDF.", "error")
                return redirect(url_for("quiz_generator"))
            if not document["extracted_text"].strip():
                flash(
                    "This PDF has no extracted text to use for a quiz. Upload a text-based PDF first.",
                    "error",
                )
                return redirect(url_for("quiz_generator", document_id=document_id))
            if question_count not in ALLOWED_QUESTION_COUNTS:
                flash(
                    "Choose 5, 10, or 20 questions.",
                    "error",
                )
                return redirect(url_for("quiz_generator", document_id=document_id))
            if difficulty not in DIFFICULTY_LEVELS:
                flash("Choose Easy, Medium, or Hard difficulty.", "error")
                return redirect(url_for("quiz_generator", document_id=document_id))
            if len(quiz_name) > 120:
                flash("Quiz names must be 120 characters or fewer.", "error")
                return redirect(url_for("quiz_generator", document_id=document_id))
            default_quiz_name = (
                f"{document['title'] or document['original_filename']} "
                f"· {difficulty.title()} Quiz"
            )
            quiz_name = quiz_name or default_quiz_name[:120]

            try:
                questions = generate_mcqs(
                    document["extracted_text"],
                    question_count,
                    difficulty,
                    app.config["OLLAMA_CHAT_MODEL"],
                    **ollama_completion_options(),
                )
            except QuizServiceError as error:
                flash(str(error), "error")
                return redirect(url_for("quiz_generator", document_id=document_id))

            for question in questions:
                question["topic_id"] = ensure_revision_topic(
                    document_id, question["topic"]
                )
            cursor = db.execute(
                "INSERT INTO quizzes "
                "(document_id, quiz_name, difficulty, total_questions, "
                "questions_json, revision_topic_id) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    quiz_name,
                    difficulty,
                    question_count,
                    json.dumps({"questions": questions}, ensure_ascii=False),
                    (
                        questions[0]["topic_id"]
                        if all(
                            question["topic_id"] == questions[0]["topic_id"]
                            for question in questions
                        )
                        else None
                    ),
                ),
            )
            db.commit()
            return redirect(url_for("quiz_play", quiz_id=cursor.lastrowid))

        documents = db.execute(
            "SELECT id, title, original_filename FROM documents "
            "ORDER BY uploaded_at DESC"
        ).fetchall()
        return render_template(
            "quiz_generator.html",
            documents=documents,
            selected_document_id=request.args.get("document_id", type=int),
            question_counts=ALLOWED_QUESTION_COUNTS,
            difficulty_levels=DIFFICULTY_LEVELS,
        )

    @app.route("/quizzes/<int:quiz_id>", methods=["GET", "POST"])
    def quiz_play(quiz_id):
        db = get_db()
        quiz = db.execute(
            "SELECT id, document_id, quiz_name, difficulty, total_questions, "
            "questions_json FROM quizzes WHERE id = ?",
            (quiz_id,),
        ).fetchone()
        if quiz is None:
            abort(404)
        try:
            questions = validate_mcqs(
                quiz["questions_json"], quiz["total_questions"]
            )
        except QuizServiceError as error:
            app.logger.error("Stored quiz %s is invalid: %s", quiz_id, error)
            abort(500, description="This quiz could not be loaded.")

        if request.method == "GET":
            previous_attempt = db.execute(
                "SELECT id FROM quiz_attempts WHERE quiz_id = ?", (quiz_id,)
            ).fetchone()
            if previous_attempt is not None:
                return redirect(
                    url_for("quiz_result", attempt_id=previous_attempt["id"])
                )
            public_questions = [
                {"question": question["question"], "options": question["options"]}
                for question in questions
            ]
            return render_template(
                "quiz_play.html", quiz=quiz, questions=public_questions
            )

        answers = [
            request.form.get(f"answer_{index}")
            for index in range(len(questions))
        ]
        if any(
            answer is not None and answer not in OPTION_LABELS for answer in answers
        ):
            flash("An answer selection was invalid. Please try the quiz again.", "error")
            return redirect(url_for("quiz_play", quiz_id=quiz_id))

        db.execute("BEGIN IMMEDIATE")
        previous_attempt = db.execute(
            "SELECT id FROM quiz_attempts WHERE quiz_id = ?", (quiz_id,)
        ).fetchone()
        if previous_attempt is not None:
            db.rollback()
            return redirect(url_for("quiz_result", attempt_id=previous_attempt["id"]))

        review = []
        correct_count = 0
        for question, selected_answer in zip(questions, answers):
            topic_id = question.get("topic_id")
            topic_row = None
            if isinstance(topic_id, int) and not isinstance(topic_id, bool):
                topic_row = db.execute(
                    "SELECT id FROM revision_topics "
                    "WHERE id = ? AND document_id = ?",
                    (topic_id, quiz["document_id"]),
                ).fetchone()
            if topic_row is None:
                topic_id = ensure_revision_topic(
                    quiz["document_id"], question.get("topic", question["question"])
                )
                question["topic_id"] = topic_id
            is_correct = selected_answer == question["correct_answer"]
            correct_count += int(is_correct)
            review.append(
                {
                    **question,
                    "selected_answer": selected_answer,
                    "is_correct": is_correct,
                }
            )

        score_percentage = round(correct_count * 100 / len(questions), 2)
        cursor = db.execute(
            "INSERT INTO quiz_attempts "
            "(quiz_id, quiz_name, document_id, score, total_questions, "
            "score_percentage, review_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                quiz_id,
                quiz["quiz_name"],
                quiz["document_id"],
                correct_count,
                len(questions),
                score_percentage,
                json.dumps(review, ensure_ascii=False),
            ),
        )
        attempt = db.execute(
            "SELECT completed_at FROM quiz_attempts WHERE id = ?",
            (cursor.lastrowid,),
        ).fetchone()
        record_topic_performance(
            cursor.lastrowid,
            quiz["document_id"],
            review,
            attempt["completed_at"],
            adapt_schedule=True,
        )
        db.commit()
        return redirect(url_for("quiz_result", attempt_id=cursor.lastrowid))

    @app.get("/quiz-results/<int:attempt_id>")
    def quiz_result(attempt_id):
        attempt = get_db().execute(
            "SELECT id, quiz_name, document_id, score, total_questions, "
            "score_percentage, review_json, completed_at "
            "FROM quiz_attempts WHERE id = ?",
            (attempt_id,),
        ).fetchone()
        if attempt is None:
            abort(404)
        try:
            review = json.loads(attempt["review_json"])
        except json.JSONDecodeError:
            app.logger.exception("Quiz attempt %s contains invalid review JSON", attempt_id)
            abort(500, description="This quiz result could not be read.")

        return render_template("quiz_result.html", attempt=attempt, review=review)

    @app.get("/dashboard")
    def dashboard():
        db = get_db()
        stats = {
            "documents": db.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "summaries": db.execute("SELECT COUNT(*) FROM summaries").fetchone()[0],
            "quizzes": db.execute(
                "SELECT COUNT(*) FROM quiz_attempts WHERE total_questions > 0"
            ).fetchone()[0],
            "average_score": db.execute(
                "SELECT AVG(score * 100.0 / total_questions) "
                "FROM quiz_attempts WHERE total_questions > 0"
            ).fetchone()[0],
        }
        recent_documents = db.execute(
            "SELECT id, title, filename, original_filename, uploaded_at FROM documents "
            "ORDER BY uploaded_at DESC LIMIT 5"
        ).fetchall()
        recent_attempts = db.execute(
            "SELECT quiz_name, score, total_questions, score_percentage, completed_at "
            "FROM quiz_attempts "
            "WHERE total_questions > 0 ORDER BY completed_at DESC, id DESC LIMIT 7"
        ).fetchall()

        chart_labels = [
            attempt["completed_at"][:10] for attempt in reversed(recent_attempts)
        ]
        chart_scores = [
            round(attempt["score"] * 100 / attempt["total_questions"], 1)
            for attempt in reversed(recent_attempts)
        ]

        return render_template(
            "dashboard.html",
            stats=stats,
            recent_documents=recent_documents,
            recent_attempts=recent_attempts,
            chart_labels=chart_labels,
            chart_scores=chart_scores,
        )

    @app.get("/performance")
    def performance():
        db = get_db()
        stats = db.execute(
            "SELECT COUNT(*) AS total_quizzes, "
            "AVG(score * 100.0 / total_questions) AS average_score, "
            "MAX(score * 100.0 / total_questions) AS best_score "
            "FROM quiz_attempts WHERE total_questions > 0"
        ).fetchone()
        attempts = db.execute(
            "SELECT quiz_attempts.quiz_name, quiz_attempts.score, "
            "quiz_attempts.total_questions, "
            "quiz_attempts.score * 100.0 / quiz_attempts.total_questions "
            "AS score_percentage, quiz_attempts.completed_at, "
            "COALESCE(NULLIF(TRIM(documents.title), ''), "
            "NULLIF(TRIM(documents.original_filename), ''), 'Uncategorized') "
            "AS subject "
            "FROM quiz_attempts LEFT JOIN documents "
            "ON documents.id = quiz_attempts.document_id "
            "WHERE quiz_attempts.total_questions > 0 "
            "ORDER BY quiz_attempts.completed_at DESC, quiz_attempts.id DESC "
            "LIMIT 10"
        ).fetchall()
        trend_attempts = db.execute(
            "SELECT quiz_name, score * 100.0 / total_questions AS score_percentage, "
            "completed_at FROM quiz_attempts WHERE total_questions > 0 "
            "ORDER BY completed_at ASC, id ASC"
        ).fetchall()
        subject_performance = db.execute(
            "SELECT COALESCE(NULLIF(TRIM(documents.title), ''), "
            "NULLIF(TRIM(documents.original_filename), ''), 'Uncategorized') "
            "AS subject, COUNT(*) AS quiz_count, "
            "AVG(quiz_attempts.score * 100.0 / quiz_attempts.total_questions) "
            "AS average_score FROM quiz_attempts "
            "LEFT JOIN documents ON documents.id = quiz_attempts.document_id "
            "WHERE quiz_attempts.total_questions > 0 "
            "GROUP BY subject ORDER BY average_score DESC, subject COLLATE NOCASE"
        ).fetchall()

        topic_assessments = load_topic_assessments()
        weak_topics = [
            {
                **topic,
                "topic": topic["title"],
                "questions_seen": topic["total_questions"],
                "incorrect_answers": topic["incorrect_answers"],
            }
            for topic in topic_assessments
            if topic["status"] == "weak"
        ]

        score_improvement = None
        if len(trend_attempts) > 1:
            score_improvement = round(
                trend_attempts[-1]["score_percentage"]
                - trend_attempts[0]["score_percentage"],
                1,
            )
        return render_template(
            "performance.html",
            stats=stats,
            attempts=attempts,
            weak_topics=weak_topics[:8],
            topic_assessments=topic_assessments,
            score_improvement=score_improvement,
            performance_chart_data={
                "trendLabels": [
                    attempt["completed_at"][:16] for attempt in trend_attempts
                ],
                "trendScores": [
                    round(attempt["score_percentage"], 1)
                    for attempt in trend_attempts
                ],
                "trendQuizNames": [
                    attempt["quiz_name"] or "Quiz" for attempt in trend_attempts
                ],
                "subjectLabels": [row["subject"] for row in subject_performance],
                "subjectScores": [
                    round(row["average_score"], 1) for row in subject_performance
                ],
                "subjectQuizCounts": [
                    row["quiz_count"] for row in subject_performance
                ],
            },
        )

    @app.get("/tools/weak-topics")
    def weak_topic_detection():
        assessments = load_topic_assessments()
        return render_template(
            "weak_topics.html",
            assessments=assessments,
            weak_count=sum(item["status"] == "weak" for item in assessments),
            improving_count=sum(
                item["status"] == "improving" for item in assessments
            ),
            strong_count=sum(item["status"] == "strong" for item in assessments),
            insufficient_count=sum(
                item["status"] == "insufficient" for item in assessments
            ),
        )

    @app.errorhandler(413)
    def upload_too_large(_error):
        flash("That upload is too large. Please choose a PDF under 16 MB.", "error")
        return redirect(url_for("notes"))

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "5000")),
        debug=app.config["DEBUG"],
    )

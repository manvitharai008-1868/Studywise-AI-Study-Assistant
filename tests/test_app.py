from io import BytesIO
from datetime import datetime
import json
import os
import re
import sqlite3
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
import requests

from app import create_app
from config import _secret_key_from_environment
from database.db import get_db
from services.explanation_service import (
    ExplanationServiceError,
    _validate_explanation,
    extract_concept_suggestions,
)
from services.learning_overview_service import (
    LearningOverviewError,
    _validate_learning_overview,
    detect_chapters,
)
from services.ollama_service import OllamaServiceError, request_completion
from services.pdf_service import extract_pages_from_pdf
from services.rag_service import chunk_pages
from services.revision_service import schedule_next_review
from services.topic_performance_service import classify_topic_performance
from services.video_tutor_service import (
    VideoTutorServiceError,
    _combine_scene_audio,
    validate_video_script,
)
from services.summary_service import (
    generate_summary,
)


def learning_overview_payload(definition="A table-based structure described in the notes."):
    return {
        "detected_subject": "Database Management",
        "subject_evidence": "relational database",
        "coverage": "sufficient",
        "coverage_note": "The selected source explains the topic.",
        "chapter_overview": "This section introduces relational databases.",
        "topics": [
            {
                "title": "Relational database",
                "introduction": "The notes describe data organized in related tables.",
                "simple_definition": definition,
                "why_important": "The source explains how related data can be combined.",
                "explanation": "Tables contain rows and columns, and relationships connect tables.",
                "steps": ["Identify the tables.", "Use their relationship to combine data."],
                "practical_example": "The notes compare a table to a spreadsheet.",
                "important_points": ["Tables organize related records."],
                "source_emphasis": False,
                "source_emphasis_evidence": "",
                "revision_priority": True,
                "sources": [],
            }
        ],
        "definitions": [{"term": "Table", "definition": "Rows and columns of related data."}],
        "key_concepts": ["Relations", "Rows", "Columns"],
        "formulas": [],
        "processes": [],
        "comparisons": [],
        "diagrams": [
            {
                "title": "Tables and relationships",
                "topic_title": "Relational database",
                "mermaid": "flowchart LR\n  A[Table] --> B[Relationship]",
                "explanation": "A relationship connects tables.",
            }
        ],
        "takeaways": ["Relational data is organized in tables."],
        "revision_notes": ["Review how relationships connect tables."],
        "revision_priorities": ["Review table relationships."],
        "practice_questions": [
            {
                "question": "How are related tables connected?",
                "answer": "Through relationships described in the notes.",
            }
        ],
        "common_mistakes": ["Confusing a row with a column."],
        "sources": [],
    }


class StudyAssistantAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        database_path = Path(self.temp_dir.name) / "test.sqlite3"
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-key",
                "OLLAMA_BASE_URL": "http://127.0.0.1:1",
                "OLLAMA_CHAT_MODEL": "test-model",
                "OLLAMA_NUM_CTX": 2048,
                "OLLAMA_TIMEOUT_SECONDS": 0.1,
                "DATABASE_PATH": str(database_path),
                "UPLOAD_FOLDER": str(Path(self.temp_dir.name) / "uploads"),
                "VIDEO_OUTPUT_FOLDER": str(Path(self.temp_dir.name) / "generated-videos"),
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_example_secret_placeholder_is_replaced_with_random_key(self):
        with patch.dict(
            os.environ, {"SECRET_KEY": "replace-with-a-random-secret"}
        ):
            first_key = _secret_key_from_environment()
            second_key = _secret_key_from_environment()

        self.assertEqual(len(first_key), 64)
        self.assertNotEqual(first_key, "replace-with-a-random-secret")
        self.assertNotEqual(first_key, second_key)

    @staticmethod
    def make_text_pdf(text):
        document = pymupdf.open()
        document.new_page().insert_text((72, 72), text)
        try:
            return document.tobytes()
        finally:
            document.close()

    @staticmethod
    def make_scanned_pdf():
        document = pymupdf.open()
        page = document.new_page()
        pixmap = pymupdf.Pixmap(
            pymupdf.csRGB, pymupdf.IRect(0, 0, 16, 16), 0
        )
        pixmap.clear_with(255)
        page.insert_image(page.rect, pixmap=pixmap)
        try:
            return document.tobytes()
        finally:
            document.close()

    def add_document(self, extracted_text="Source fact for quiz testing."):
        with self.app.app_context():
            cursor = get_db().execute(
                "INSERT INTO documents (title, filename, original_filename, extracted_text) "
                "VALUES (?, ?, ?, ?)",
                ("Quiz notes", "quiz-notes.pdf", "Quiz notes.pdf", extracted_text),
            )
            get_db().commit()
            return cursor.lastrowid

    def test_rag_chunking_overlaps_text_and_preserves_page_numbers(self):
        chunks = chunk_pages(
            [(4, "one two three four five six")],
            chunk_words=4,
            overlap_words=2,
        )
        self.assertEqual(
            [chunk["content"] for chunk in chunks],
            ["one two three four", "three four five six"],
        )
        self.assertEqual([chunk["page_number"] for chunk in chunks], [4, 4])

    def test_pdf_page_extraction_returns_one_based_page_references(self):
        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), "First page material.")
        pdf.new_page().insert_text((72, 72), "Second page material.")
        pdf_path = Path(self.temp_dir.name) / "two-pages.pdf"
        try:
            pdf_path.write_bytes(pdf.tobytes())
        finally:
            pdf.close()

        pages = extract_pages_from_pdf(pdf_path)
        self.assertEqual(pages, [(1, "First page material."), (2, "Second page material.")])

    def test_chat_uses_separate_faiss_indexes_and_persists_page_sources(self):
        import faiss
        import numpy as np

        class FakeEmbeddingModel:
            def encode(self, texts, **_kwargs):
                return np.asarray(
                    [
                        [0.0, 1.0] if "moon" in text.casefold() else [1.0, 0.0]
                        for text in texts
                    ],
                    dtype=np.float32,
                )

        with self.app.app_context():
            db = get_db()
            db.execute(
                "INSERT INTO documents "
                "(title, filename, original_filename, extracted_text) "
                "VALUES (?, ?, ?, ?)",
                ("Sun notes", "sun.pdf", "Sun notes.pdf", "The Sun is a star."),
            )
            db.execute(
                "INSERT INTO documents "
                "(title, filename, original_filename, extracted_text) "
                "VALUES (?, ?, ?, ?)",
                (
                    "Moon notes",
                    "moon.pdf",
                    "Moon notes.pdf",
                    "The Moon reflects sunlight and has no light of its own.",
                ),
            )
            db.commit()
            document_ids = [
                row["id"]
                for row in db.execute("SELECT id FROM documents ORDER BY id").fetchall()
            ]

        def extracted_pages(path):
            if Path(path).name == "moon.pdf":
                return [(2, "The Moon reflects sunlight and has no light of its own.")]
            return [(1, "The Sun is a star that produces its own light.")]

        llm_responses = [
            json.dumps(
                {
                    "answer": "The Sun is a star that produces its own light.",
                    "found_in_context": True,
                }
            ),
            json.dumps(
                {
                    "answer": "The Moon reflects sunlight; it does not produce its own light.",
                    "found_in_context": True,
                }
            ),
            json.dumps(
                {
                    "answer": "The Moon produces its own light.",
                    "found_in_context": False,
                }
            ),
        ]
        with (
            patch("app.extract_pages_from_pdf", side_effect=extracted_pages),
            patch(
                "services.rag_service._load_model",
                return_value=(faiss, np, FakeEmbeddingModel()),
            ),
            patch(
                "services.rag_service._request_completion",
                side_effect=llm_responses,
            ) as request_completion,
        ):
            sun_response = self.client.post(
                "/tools/chat-with-notes",
                data={
                    "document_id": str(document_ids[0]),
                    "question": "What is the Sun?",
                },
                follow_redirects=True,
            )
            first_response = self.client.post(
                "/tools/chat-with-notes",
                data={
                    "document_id": str(document_ids[1]),
                    "question": "What does the Moon do with sunlight?",
                },
                follow_redirects=True,
            )
            second_response = self.client.post(
                "/tools/chat-with-notes",
                data={
                    "document_id": str(document_ids[1]),
                    "question": "Does it create its own light?",
                },
                follow_redirects=True,
            )

        self.assertEqual(sun_response.status_code, 200)
        self.assertIn(b"The Sun is a star that produces its own light.", sun_response.data)
        self.assertEqual(first_response.status_code, 200)
        self.assertIn(b"The Moon reflects sunlight; it does not produce its own light.", first_response.data)
        self.assertIn(b"p. 2", first_response.data)
        self.assertNotIn(b"The Sun is a star", first_response.data)
        self.assertIn(
            b"I couldn&#39;t find that information in the uploaded material.",
            second_response.data,
        )
        sun_prompt = request_completion.call_args_list[0].args[0][-1]["content"]
        self.assertIn("The Sun is a star", sun_prompt)
        self.assertNotIn("The Moon reflects sunlight", sun_prompt)
        second_prompt = request_completion.call_args_list[2].args[0][-1]["content"]
        self.assertIn("The Moon reflects sunlight", second_prompt)
        self.assertNotIn("The Sun is a star", second_prompt)
        self.assertTrue(request_completion.call_args.kwargs["require_json"])

        with self.app.app_context():
            db = get_db()
            indexes = db.execute(
                "SELECT document_id, vector_count FROM rag_document_indexes "
                "ORDER BY document_id"
            ).fetchall()
            self.assertEqual(
                [row["document_id"] for row in indexes],
                [document_ids[0], document_ids[1]],
            )
            self.assertEqual([row["vector_count"] for row in indexes], [1, 1])
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM chat_messages WHERE document_id = ?",
                    (document_ids[0],),
                ).fetchone()[0],
                2,
            )
            messages = db.execute(
                "SELECT role, sources_json FROM chat_messages "
                "WHERE document_id = ? ORDER BY id",
                (document_ids[1],),
            ).fetchall()
            self.assertEqual(
                [message["role"] for message in messages],
                ["user", "assistant", "user", "assistant"],
            )
            self.assertEqual(json.loads(messages[1]["sources_json"])[0]["page_number"], 2)
            self.assertEqual(json.loads(messages[3]["sources_json"]), [])

    def test_chat_uses_persisted_page_text_before_reopening_the_pdf(self):
        document_id = self.add_document("Flattened text stored for compatibility.")
        with self.app.app_context():
            get_db().execute(
                "INSERT INTO document_pages "
                "(document_id, page_number, extracted_text) VALUES (?, ?, ?)",
                (document_id, 7, "Page seven source material."),
            )
            get_db().commit()
        with (
            patch("app.extract_pages_from_pdf") as extract_pages,
            patch(
                "app.answer_question",
                return_value={"answer": "Grounded response.", "sources": []},
            ) as answer_question,
        ):
            response = self.client.post(
                "/tools/chat-with-notes",
                data={
                    "document_id": str(document_id),
                    "question": "What is in this note?",
                },
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Grounded response.", response.data)
        extract_pages.assert_not_called()
        self.assertEqual(
            answer_question.call_args.args[2],
            [(7, "Page seven source material.")],
        )

    def test_chat_reports_slow_local_model_and_rejects_bad_llm_output(self):
        import faiss
        import numpy as np

        document_id = self.add_document("Relevant study notes with source material.")
        request_data = {
            "document_id": str(document_id),
            "question": "What does the note say?",
        }
        class FakeEmbeddingModel:
            def encode(self, texts, **_kwargs):
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

        with patch(
            "services.rag_service._load_model",
            return_value=(faiss, np, FakeEmbeddingModel()),
        ):
            response = self.client.post(
                "/tools/chat-with-notes", data=request_data, follow_redirects=True
            )
        self.assertIn(b"local model took too long", response.data)

        with (
            patch(
                "app.extract_pages_from_pdf",
                return_value=[(1, "Relevant study notes with source material.")],
            ),
            patch(
                "services.rag_service._load_model",
                return_value=(faiss, np, FakeEmbeddingModel()),
            ),
            patch(
                "services.rag_service._request_completion",
                return_value='{"answer":42,"found_in_context":true}',
            ),
        ):
            response = self.client.post(
                "/tools/chat-with-notes", data=request_data, follow_redirects=True
            )
        self.assertIn(b"invalid answer format", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0],
                0,
            )

    def test_home_page_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Big ideas.", response.data)

    def test_sidebar_destinations_load(self):
        paths = (
            "/dashboard",
            "/notes",
            "/tools/summary",
            "/tools/quiz-generator",
            "/tools/flashcards",
            "/tools/video-tutor",
            "/tools/chat-with-notes",
            "/tools/explain-concept",
            "/performance",
        )
        for path in paths:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)

    def test_video_tutor_lists_chapters_from_uploaded_notes(self):
        document_id = self.add_document(
            "Chapter 1: Relational Tables\n"
            "A relational table stores data in rows and columns."
        )

        response = self.client.get(
            "/tools/video-tutor", query_string={"document_id": document_id}
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Video Tutor", response.data)
        self.assertIn(b"Relational Tables", response.data)
        self.assertIn(b"Generate script & slides", response.data)
        self.assertIn(b"Explanation level", response.data)

    def test_video_storyboard_saves_level_script_and_private_slides_without_media_tools(self):
        document_id = self.add_document(
            "Chapter 1: Relational Tables\n"
            "A relational table stores data in rows and columns."
        )
        self.app.config["VIDEO_TUTOR_SYNCHRONOUS"] = True
        slide_name = "studywise-storyboard-test-01.png"
        slide_path = Path(self.app.config["VIDEO_OUTPUT_FOLDER"]) / slide_name
        slide_path.parent.mkdir(parents=True, exist_ok=True)
        slide_path.write_bytes(b"test slide image")
        scene = {
            "title": "Relational tables",
            "definition": "A table stores data in rows and columns.",
            "explanation": "Rows hold records and columns hold fields.",
            "narration": "A relational table stores data in rows and columns.",
            "key_points": ["Rows hold records."],
            "example": "A student table can store each student's record.",
            "example_source": "ai_generated",
            "example_evidence": "",
            "diagram_title": "",
            "diagram_explanation": "",
            "mermaid": "",
        }
        storyboard_result = {
            "title": "Relational Tables",
            "script": {
                "title": "Relational Tables",
                "scenes": [scene],
                "revision_recap": "Tables organize related records.",
                "key_takeaways": ["Rows hold records.", "Columns hold fields."],
            },
            "slides": [
                {
                    "filename": slide_name,
                    "scene_number": 1,
                    "title": "Relational tables",
                }
            ],
        }
        tools_without_media_encoders = {
            "ffmpeg": {"available": False, "message": "FFmpeg missing."},
            "piper": {"available": False, "message": "Piper missing."},
            "pillow": {"available": True, "message": "Pillow ready."},
            "mermaid": {"available": False, "message": "Mermaid unavailable."},
        }
        with (
            patch(
                "app.get_local_ai_status",
                return_value={"ready": True, "message": "Local AI ready."},
            ),
            patch(
                "app.get_video_tool_status",
                return_value=tools_without_media_encoders,
            ),
            patch(
                "app.generate_video_storyboard",
                return_value=storyboard_result,
            ) as generate_storyboard,
        ):
            response = self.client.post(
                "/tools/video-tutor",
                data={
                    "document_id": document_id,
                    "chapter_index": 0,
                    "explanation_level": "intermediate",
                    "action": "storyboard",
                },
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"A table stores data in rows and columns.", response.data)
        self.assertIn(b"it is not an MP4 video", response.data)
        generate_storyboard.assert_called_once()
        self.assertEqual(
            generate_storyboard.call_args.kwargs["explanation_level"], "intermediate"
        )
        with self.app.app_context():
            storyboard = get_db().execute(
                "SELECT id, status, explanation_level, script_json, slides_json "
                "FROM video_storyboards"
            ).fetchone()
            self.assertEqual(storyboard["status"], "completed")
            self.assertEqual(storyboard["explanation_level"], "intermediate")
            self.assertEqual(
                json.loads(storyboard["script_json"])["scenes"][0]["definition"],
                scene["definition"],
            )
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM video_tutorials").fetchone()[0],
                0,
            )
        slide_response = self.client.get(
            f"/video-storyboards/{storyboard['id']}/slides/0"
        )
        self.assertEqual(slide_response.status_code, 200)
        self.assertEqual(slide_response.data, b"test slide image")
        slide_response.close()
        self.assertEqual(
            self.client.get(
                f"/video-storyboards/{storyboard['id']}/slides/1"
            ).status_code,
            404,
        )

    def test_video_storyboard_rejects_unknown_explanation_level(self):
        document_id = self.add_document("Chapter 1: Tables\nSource facts.")
        response = self.client.post(
            "/tools/video-tutor",
            data={
                "document_id": document_id,
                "chapter_index": 0,
                "explanation_level": "expert",
                "action": "storyboard",
            },
            follow_redirects=True,
        )
        self.assertIn(b"Choose Beginner, Intermediate, or Advanced.", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM video_storyboards").fetchone()[0],
                0,
            )

    def test_video_storyboard_reports_ollama_generation_failure_without_success(self):
        document_id = self.add_document("Chapter 1: Tables\nSource facts.")
        self.app.config["VIDEO_TUTOR_SYNCHRONOUS"] = True
        tools_without_media_encoders = {
            "ffmpeg": {"available": False, "message": "FFmpeg missing."},
            "piper": {"available": False, "message": "Piper missing."},
            "pillow": {"available": True, "message": "Pillow ready."},
            "mermaid": {"available": False, "message": "Mermaid unavailable."},
        }
        with (
            patch(
                "app.get_local_ai_status",
                return_value={"ready": True, "message": "Local AI ready."},
            ),
            patch(
                "app.get_video_tool_status",
                return_value=tools_without_media_encoders,
            ),
            patch(
                "app.generate_video_storyboard",
                side_effect=VideoTutorServiceError("Ollama could not generate the script."),
            ),
        ):
            response = self.client.post(
                "/tools/video-tutor",
                data={
                    "document_id": document_id,
                    "chapter_index": 0,
                    "explanation_level": "beginner",
                    "action": "storyboard",
                },
                follow_redirects=True,
            )

        self.assertIn(b"Ollama could not generate the script.", response.data)
        self.assertNotIn(b"Your teaching script and slides are ready.", response.data)
        with self.app.app_context():
            storyboard = get_db().execute(
                "SELECT status, error_message FROM video_storyboards"
            ).fetchone()
            self.assertEqual(storyboard["status"], "failed")

    def test_video_tutor_combines_narration_at_video_frame_boundaries(self):
        first_scene = Path(self.temp_dir.name) / "first-scene.wav"
        second_scene = Path(self.temp_dir.name) / "second-scene.wav"
        combined = Path(self.temp_dir.name) / "combined.wav"
        for path, frames in ((first_scene, 3), (second_scene, 4)):
            with wave.open(str(path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(8)
                audio.writeframes(b"\x01\x00" * frames)

        duration = _combine_scene_audio(
            [first_scene, second_scene],
            [0.5, 0.75],
            combined,
        )

        with wave.open(str(combined), "rb") as audio:
            self.assertEqual(audio.getnframes(), 10)
            self.assertEqual(audio.getframerate(), 8)
        self.assertEqual(duration, 1.25)

    def test_video_script_does_not_mislabel_unsupported_examples_as_note_content(self):
        source_text = "A table stores related data in rows and columns."
        scene = {
            "title": "Tables",
            "definition": "A table stores related data.",
            "explanation": "Rows and columns organize the data.",
            "narration": "A table stores related data in rows and columns.",
            "key_points": ["Rows and columns organize data."],
            "example": "A students table has one row for each learner.",
            "example_source": "notes",
            "example_evidence": "not present in these notes",
            "diagram_title": "",
            "diagram_explanation": "",
            "mermaid": "",
        }
        response = {
            "title": "Tables",
            "scenes": [scene],
            "revision_recap": "A table has rows and columns.",
            "key_takeaways": ["Tables organize data.", "Rows are records."],
        }

        validated = validate_video_script(json.dumps(response), source_text)

        self.assertEqual(
            validated["scenes"][0]["example_source"], "ai_generated"
        )
        self.assertEqual(
            validated["scenes"][0]["example"],
            "A students table has one row for each learner.",
        )
        self.assertEqual(validated["scenes"][0]["example_evidence"], "")
        self.assertGreaterEqual(
            len(validated["revision_recap"].split()), 8
        )

        scene.update(
            example="R",
            example_source="notes",
            example_evidence="R",
        )
        validated = validate_video_script(json.dumps(response), source_text)
        self.assertEqual(validated["scenes"][0]["example_source"], "none")
        self.assertEqual(validated["scenes"][0]["example"], "")

    def test_video_tutor_does_not_queue_when_local_ai_is_unavailable(self):
        document_id = self.add_document(
            "Chapter 1: Relational Tables\nA table stores data in rows and columns."
        )
        with patch(
            "app.get_local_ai_status",
            return_value={
                "ready": False,
                "message": "Local AI service is not running. Please start Ollama.",
            },
        ):
            response = self.client.post(
                "/tools/video-tutor",
                data={"document_id": document_id, "chapter_index": 0},
                follow_redirects=True,
            )

        self.assertIn(b"Local AI service is not running", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM video_tutorials").fetchone()[0],
                0,
            )

    def test_video_tutor_persists_generation_failures_without_fake_success(self):
        document_id = self.add_document(
            "Chapter 1: Relational Tables\nA table stores data in rows and columns."
        )
        self.app.config["VIDEO_TUTOR_SYNCHRONOUS"] = True
        ready_tools = {
            name: {"available": True, "message": f"{name} ready."}
            for name in ("ffmpeg", "piper", "pillow", "mermaid")
        }
        with (
            patch(
                "app.get_local_ai_status",
                return_value={"ready": True, "message": "Local AI ready."},
            ),
            patch("app.get_video_tool_status", return_value=ready_tools),
            patch(
                "app.generate_video_artifacts",
                side_effect=VideoTutorServiceError("Piper could not load its voice."),
            ),
        ):
            response = self.client.post(
                "/tools/video-tutor",
                data={"document_id": document_id, "chapter_index": 0},
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Piper could not load its voice.", response.data)
        self.assertNotIn(b"Your video lesson is ready.", response.data)
        with self.app.app_context():
            video = get_db().execute(
                "SELECT id, status, video_path FROM video_tutorials"
            ).fetchone()
            self.assertEqual(video["status"], "failed")
            self.assertIsNone(video["video_path"])
        reopened = self.client.get(
            "/tools/video-tutor", query_string={"video_id": video["id"]}
        )
        self.assertIn(b'<option value="0" selected>', reopened.data)

    def test_video_tutor_document_delete_waits_for_active_generation(self):
        document_id = self.add_document("Chapter 1: Source facts.")
        stored_pdf = Path(self.app.config["UPLOAD_FOLDER"]) / "quiz-notes.pdf"
        stored_pdf.parent.mkdir(parents=True, exist_ok=True)
        stored_pdf.write_bytes(b"private test PDF")
        with self.app.app_context():
            get_db().execute(
                "INSERT INTO video_tutorials "
                "(document_id, chapter_id, chapter_title, title, status) "
                "VALUES (?, 0, 'Chapter 1', 'Lesson', 'generating_script')",
                (document_id,),
            )
            get_db().commit()

        response = self.client.post(
            f"/notes/{document_id}/delete", follow_redirects=True
        )

        self.assertIn(b"Wait for it to finish", response.data)
        self.assertTrue(stored_pdf.is_file())
        with self.app.app_context():
            self.assertIsNotNone(
                get_db().execute(
                    "SELECT id FROM documents WHERE id = ?", (document_id,)
                ).fetchone()
            )

    def test_video_tutor_document_delete_removes_completed_video_files(self):
        document_id = self.add_document("Chapter 1: Source facts.")
        stored_pdf = Path(self.app.config["UPLOAD_FOLDER"]) / "quiz-notes.pdf"
        stored_pdf.parent.mkdir(parents=True, exist_ok=True)
        stored_pdf.write_bytes(b"private test PDF")
        video_root = Path(self.temp_dir.name) / "videos"
        video_root.mkdir()
        artifacts = ("lesson.mp4", "lesson.srt", "lesson.vtt")
        for artifact in artifacts:
            (video_root / artifact).write_bytes(b"test artifact")
        self.app.config["VIDEO_OUTPUT_FOLDER"] = str(video_root)
        with self.app.app_context():
            get_db().execute(
                "INSERT INTO video_tutorials "
                "(document_id, chapter_id, chapter_title, title, video_path, "
                "subtitle_srt_path, subtitle_vtt_path, status) "
                "VALUES (?, 0, 'Chapter 1', 'Lesson', ?, ?, ?, 'completed')",
                (document_id, *artifacts),
            )
            get_db().commit()

        response = self.client.post(
            f"/notes/{document_id}/delete", follow_redirects=True
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(stored_pdf.exists())
        self.assertTrue(all(not (video_root / artifact).exists() for artifact in artifacts))

    def test_explanation_uses_retrieved_notes_style_and_page_sources(self):
        import faiss
        import numpy as np

        source_text = (
            "Photosynthesis converts light energy into chemical energy. "
            "Chlorophyll absorbs light during this process."
        )
        document_id = self.add_document(source_text)
        class FakeEmbeddingModel:
            def encode(self, texts, **_kwargs):
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

        generated = {
            "found_in_context": True,
            "simple_definition": "Photosynthesis changes light energy into chemical energy.",
            "step_by_step": [
                "Chlorophyll absorbs light.",
                "The process converts light energy into chemical energy.",
            ],
            "real_world_example": "A plant uses light to make stored chemical energy.",
            "important_points": [
                "Chlorophyll absorbs light.",
                "The process stores energy in chemical form.",
            ],
            "exam_revision_answer": "Photosynthesis converts light energy into chemical energy.",
        }

        with (
            patch(
                "app.extract_pages_from_pdf",
                return_value=[(3, source_text)],
            ),
            patch(
                "services.rag_service._load_model",
                return_value=(faiss, np, FakeEmbeddingModel()),
            ),
            patch(
                "services.explanation_service._request_completion",
                return_value=json.dumps(generated),
            ) as request_completion,
        ):
            response = self.client.post(
                "/tools/explain-concept",
                data={
                    "document_id": str(document_id),
                    "concept": "Photosynthesis",
                    "style": "beginner",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Simple English definition", response.data)
        self.assertIn(b"Step-by-step explanation", response.data)
        self.assertIn(b"Real-world example", response.data)
        self.assertIn(b"Important points", response.data)
        self.assertIn(b"Short exam revision answer", response.data)
        self.assertIn(b"Page 3", response.data)
        self.assertIn(b"Based on your notes", response.data)
        self.assertIn(source_text, request_completion.call_args.args[0][1]["content"])
        self.assertIn("Beginner style", request_completion.call_args.args[0][1]["content"])
        self.assertTrue(request_completion.call_args.kwargs["require_json"])

    def test_explanation_reports_missing_concepts_without_sources(self):
        import faiss
        import numpy as np

        source_text = "The cell membrane controls what enters and leaves a cell."
        document_id = self.add_document(source_text)
        class FakeEmbeddingModel:
            def encode(self, texts, **_kwargs):
                return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

        with (
            patch(
                "app.extract_pages_from_pdf",
                return_value=[(1, source_text)],
            ),
            patch(
                "services.rag_service._load_model",
                return_value=(faiss, np, FakeEmbeddingModel()),
            ),
            patch(
                "services.explanation_service._request_completion",
                return_value='{"found_in_context":false}',
            ) as request_completion,
        ):
            response = self.client.post(
                "/tools/explain-concept",
                data={
                    "document_id": str(document_id),
                    "concept": "black holes",
                    "style": "detailed",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Not found in these notes", response.data)
        self.assertIn(b"was not found in the selected document&#39;s notes", response.data)
        self.assertNotIn(b"Page 1", response.data)
        self.assertIn(source_text, request_completion.call_args.args[0][1]["content"])

    def test_explanation_suggestions_and_local_ai_setup_status(self):
        suggestions = extract_concept_suggestions(
            "1. Photosynthesis\nCellular Respiration\nA sentence with punctuation.\n"
            "Photosynthesis"
        )
        self.assertEqual(suggestions, ["Photosynthesis", "Cellular Respiration"])

        document_id = self.add_document(
            "Photosynthesis\nPhotosynthesis converts light into energy."
        )
        response = self.client.get(
            f"/tools/explain-concept?document_id={document_id}"
        )
        self.assertIn(b"Photosynthesis", response.data)
        self.assertNotIn(b"OPENAI_API_KEY", response.data)
        self.assertIn(b"local-ai-status", response.data)
        response = self.client.post(
            "/tools/explain-concept",
            data={
                "document_id": str(document_id),
                "concept": "Photosynthesis",
                "style": "beginner",
            },
            follow_redirects=True,
        )
        self.assertIn(b"local model took too long", response.data)

    def test_explanation_rejects_incomplete_structured_ai_output(self):
        with self.assertRaisesRegex(
            ExplanationServiceError, "incomplete explanation"
        ):
            _validate_explanation(
                json.dumps(
                    {
                        "found_in_context": True,
                        "simple_definition": "A definition grounded in the notes.",
                    }
                )
            )

    def test_flashcard_generation_saves_source_linked_deck_and_study_page(self):
        source_text = "The mitochondrion converts energy for the cell."
        document_id = self.add_document(source_text)
        generated = {
            "flashcards": [
                {"front": "What does the mitochondrion do?", "back": "It converts energy for the cell."},
                {"front": "Mitochondrion", "back": "A cell structure that converts energy."},
                {"front": "Where does cellular energy conversion occur?", "back": "In the mitochondrion."},
            ]
        }

        with patch(
            "services.flashcard_service._request_completion",
            return_value=json.dumps(generated),
        ) as request_completion:
            response = self.client.post(
                "/tools/flashcards",
                data={"document_id": str(document_id), "number_of_cards": "3"},
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Card 1 of 3", response.data)
        self.assertIn(b"What does the mitochondrion do?", response.data)
        self.assertIn(b"Show answer", response.data)
        self.assertIn(b"Previous", response.data)
        self.assertIn(b"Next", response.data)
        self.assertIn(b"Shuffle", response.data)
        self.assertIn(b"flashcards.js", response.data)
        self.assertIn(source_text, request_completion.call_args.args[0][1]["content"])
        response_schema = request_completion.call_args.kwargs["require_json"]
        self.assertEqual(
            response_schema["properties"]["flashcards"]["minItems"],
            3,
        )
        self.assertEqual(
            response_schema["properties"]["flashcards"]["maxItems"],
            3,
        )

        with self.app.app_context():
            deck = get_db().execute(
                "SELECT document_id, deck_name, card_count FROM flashcard_decks"
            ).fetchone()
            self.assertEqual(deck["document_id"], document_id)
            self.assertEqual(deck["card_count"], 3)
            cards = get_db().execute(
                "SELECT position, front, back FROM flashcards "
                "WHERE deck_id = (SELECT id FROM flashcard_decks LIMIT 1) "
                "ORDER BY position"
            ).fetchall()
            self.assertEqual([card["position"] for card in cards], [0, 1, 2])
            self.assertEqual(cards[0]["back"], "It converts energy for the cell.")

        library_response = self.client.get("/tools/flashcards")
        self.assertIn(b"Saved decks", library_response.data)
        self.assertIn(b"Study", library_response.data)

    def test_flashcard_generation_handles_slow_model_and_invalid_output(self):
        document_id = self.add_document("A source passage for flashcards.")
        form_data = {"document_id": str(document_id), "number_of_cards": "3"}
        response = self.client.post(
            "/tools/flashcards", data=form_data, follow_redirects=True
        )
        self.assertIn(b"local model took too long", response.data)
        malformed_output = {
            "flashcards": [
                {"front": "Card without an answer"},
                {"front": "Second front", "back": "Second answer"},
                {"front": "Third front", "back": "Third answer"},
            ]
        }
        with patch(
            "services.flashcard_service._request_completion",
            return_value=json.dumps(malformed_output),
        ):
            response = self.client.post(
                "/tools/flashcards", data=form_data, follow_redirects=True
            )
        self.assertIn(b"Flashcard 1 must have a front and a back.", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM flashcard_decks").fetchone()[0],
                0,
            )

    def test_flashcard_decks_are_removed_with_their_source_document(self):
        document_id = self.add_document()
        with self.app.app_context():
            deck_cursor = get_db().execute(
                "INSERT INTO flashcard_decks (document_id, deck_name, card_count) "
                "VALUES (?, ?, ?)",
                (document_id, "Test deck", 1),
            )
            get_db().execute(
                "INSERT INTO flashcards (deck_id, position, front, back) "
                "VALUES (?, ?, ?, ?)",
                (deck_cursor.lastrowid, 0, "Question", "Answer"),
            )
            get_db().execute("DELETE FROM documents WHERE id = ?", (document_id,))
            get_db().commit()
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM flashcard_decks").fetchone()[0],
                0,
            )
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM flashcards").fetchone()[0], 0
            )

    def test_dashboard_shows_empty_state_and_statistics(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No notes yet", response.data)
        self.assertIn(b"Total summaries", response.data)
        self.assertIn(b"Latest quiz results", response.data)

    def test_dashboard_uses_saved_document_and_quiz_data(self):
        with self.app.app_context():
            db = get_db()
            cursor = db.execute(
                "INSERT INTO documents (filename, original_filename) VALUES (?, ?)",
                ("biology.pdf", "Biology notes.pdf"),
            )
            db.execute(
                "INSERT INTO quiz_attempts (document_id, score, total_questions) "
                "VALUES (?, ?, ?)",
                (cursor.lastrowid, 4, 5),
            )
            db.execute(
                "INSERT INTO summaries (document_id, title, content) VALUES (?, ?, ?)",
                (cursor.lastrowid, "Biology overview", "Cell structure and function."),
            )
            db.commit()

        response = self.client.get("/dashboard")
        self.assertIn(b"Biology notes.pdf", response.data)
        self.assertIn(b"80%", response.data)
        self.assertIn(b"Latest quiz results", response.data)

    def test_smart_revision_tracks_due_topics_and_adapts_review_intervals(self):
        document_id = self.add_document(
            "Chapter 1: Cell Structure\n"
            "The cell membrane controls what enters and leaves the cell."
        )
        response = self.client.get(f"/tools/revision?document_id={document_id}")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Smart Revision", response.data)
        self.assertIn(b"Cell Structure", response.data)
        self.assertIn(b"Due for revision", response.data)
        self.assertIn(b"Generate flashcards", response.data)
        self.assertIn(b"Topic quiz", response.data)
        with self.app.app_context():
            topic = get_db().execute(
                "SELECT id FROM revision_topics WHERE document_id = ? "
                "AND title = 'Cell Structure'",
                (document_id,),
            ).fetchone()
            topic_id = topic["id"]
            first_schedule = get_db().execute(
                "SELECT interval_days, learner_status FROM revision_schedules "
                "WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()
            self.assertEqual(first_schedule["interval_days"], 0)
            self.assertEqual(first_schedule["learner_status"], "new")

        for rating in ("again", "good", "good"):
            response = self.client.post(
                f"/tools/revision/topics/{topic_id}/review",
                data={"rating": rating},
                follow_redirects=True,
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"Review saved", response.data)

        with self.app.app_context():
            schedule = get_db().execute(
                "SELECT interval_days, repetitions, learner_status "
                "FROM revision_schedules WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()
            self.assertEqual(schedule["interval_days"], 6)
            self.assertEqual(schedule["repetitions"], 2)
            self.assertEqual(schedule["learner_status"], "understood")
            self.assertEqual(
                get_db().execute(
                    "SELECT COUNT(*) FROM revision_sessions WHERE topic_id = ?",
                    (topic_id,),
                ).fetchone()[0],
                3,
            )
            self.assertEqual(
                get_db().execute(
                    "SELECT COUNT(*) FROM revision_history WHERE topic_id = ?",
                    (topic_id,),
                ).fetchone()[0],
                3,
            )

    def test_revision_material_generation_is_topic_linked_and_source_grounded(self):
        document_id = self.add_document(
            "Chapter 1: Cell Structure\n"
            "The cell membrane controls what enters and leaves the cell."
        )
        with self.app.app_context():
            db = get_db()
            topic_id = db.execute(
                "INSERT INTO revision_topics (document_id, title) VALUES (?, ?)",
                (document_id, "Cell membrane"),
            ).lastrowid
            db.execute(
                "INSERT INTO revision_schedules (topic_id) VALUES (?)",
                (topic_id,),
            )
            db.commit()

        cards = [
            {"front": f"Cell prompt {index}", "back": f"Source answer {index}"}
            for index in range(3)
        ]
        questions = [
            {
                "topic": "Unrelated model label",
                "question": f"Question {index}?",
                "options": {
                    "A": "One",
                    "B": "Two",
                    "C": "Three",
                    "D": "Four",
                },
                "correct_answer": "A",
                "explanation": "Supported by the retrieved notes.",
            }
            for index in range(5)
        ]
        retrieval = {
            "context": "[Page 1]\nThe cell membrane controls what enters and leaves the cell.",
            "sources": [{"page_number": 1, "chunk_index": 0}],
        }
        with (
            patch("app.retrieve_relevant_context", return_value=retrieval),
            patch("app.generate_flashcards", return_value=cards),
            patch("app.generate_mcqs", return_value=questions),
        ):
            flashcard_response = self.client.post(
                f"/tools/revision/topics/{topic_id}/materials",
                data={"kind": "flashcards"},
                follow_redirects=True,
            )
            self.assertEqual(flashcard_response.status_code, 200)
            self.assertIn(b"Cell membrane", flashcard_response.data)

            quiz_response = self.client.post(
                f"/tools/revision/topics/{topic_id}/materials",
                data={"kind": "quiz"},
                follow_redirects=True,
            )
            self.assertEqual(quiz_response.status_code, 200)
            self.assertIn(b"Question 1?", quiz_response.data)

        with self.app.app_context():
            deck = get_db().execute(
                "SELECT revision_topic_id, card_count FROM flashcard_decks"
            ).fetchone()
            self.assertEqual(deck["revision_topic_id"], topic_id)
            self.assertEqual(deck["card_count"], 3)
            quiz = get_db().execute(
                "SELECT revision_topic_id, questions_json FROM quizzes"
            ).fetchone()
            self.assertEqual(quiz["revision_topic_id"], topic_id)
            saved_questions = json.loads(quiz["questions_json"])["questions"]
            self.assertTrue(
                all(question["topic"] == "Cell membrane" for question in saved_questions)
            )

    def test_revision_ratings_and_material_types_are_validated(self):
        document_id = self.add_document("Chapter 1: Topic\nNotes for revision.")
        with self.app.app_context():
            db = get_db()
            topic_id = db.execute(
                "INSERT INTO revision_topics (document_id, title) VALUES (?, ?)",
                (document_id, "Topic"),
            ).lastrowid
            db.execute(
                "INSERT INTO revision_schedules (topic_id) VALUES (?)",
                (topic_id,),
            )
            db.commit()

        response = self.client.post(
            f"/tools/revision/topics/{topic_id}/review",
            data={"rating": "perfect"},
            follow_redirects=True,
        )
        self.assertIn(b"Choose Again, Hard, Good, or Easy", response.data)

        response = self.client.post(
            f"/tools/revision/topics/{topic_id}/materials",
            data={"kind": "essay"},
            follow_redirects=True,
        )
        self.assertIn(b"Choose flashcards or a quiz", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM revision_sessions").fetchone()[0],
                0,
            )
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM flashcard_decks").fetchone()[0],
                0,
            )

    def test_revision_scheduler_uses_spaced_repetition_and_repeats_hard_items(self):
        now = datetime(2026, 12, 4, 0, 0, 0)
        again = schedule_next_review(
            "again", interval_days=8, repetitions=3, ease_factor=2.5, now=now
        )
        hard = schedule_next_review(
            "hard", interval_days=8, repetitions=3, ease_factor=2.5, now=now
        )
        first_good = schedule_next_review(
            "good", interval_days=0, repetitions=0, ease_factor=2.5, now=now
        )
        second_good = schedule_next_review(
            "good", interval_days=1, repetitions=1, ease_factor=2.5, now=now
        )

        self.assertEqual(again["interval_days"], 1)
        self.assertEqual(again["repetitions"], 0)
        self.assertEqual(again["learner_status"], "needs_practice")
        self.assertEqual(hard["interval_days"], 1)
        self.assertEqual(first_good["interval_days"], 1)
        self.assertEqual(second_good["interval_days"], 6)
        self.assertEqual(second_good["due_at"], "2026-12-10 00:00:00")

    def test_performance_page_handles_no_completed_quizzes(self):
        response = self.client.get("/performance")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Total quizzes completed", response.data)
        self.assertIn(b"Average score", response.data)
        self.assertIn(b"Best score", response.data)
        self.assertIn(b"Your progress starts here", response.data)
        self.assertIn(b"No subject data yet", response.data)
        self.assertIn(b"Your quiz history will show here", response.data)
        self.assertIn(b"Complete a quiz to get started", response.data)
        self.assertNotIn(b"score-trend-chart", response.data)
        self.assertNotIn(b"subject-performance-chart", response.data)

    def test_performance_lists_topics_with_incorrect_saved_answers(self):
        with self.app.app_context():
            db = get_db()
            document_id = db.execute(
                "INSERT INTO documents (title, filename, original_filename) "
                "VALUES (?, ?, ?)",
                ("Biology", "biology.pdf", "Biology.pdf"),
            ).lastrowid
            review = [
                {"topic": "Cell structure", "question": "Cell structures?", "is_correct": False},
                {"topic": "Cell structure", "question": "Cell functions?", "is_correct": False},
                {"topic": "Cell structure", "question": "Cell membrane?", "is_correct": True},
                {"question": "What is a gene?", "is_correct": False},
            ]
            db.execute(
                "INSERT INTO quiz_attempts "
                "(quiz_name, document_id, score, total_questions, review_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    "Biology review",
                    document_id,
                    1,
                    4,
                    json.dumps(review),
                ),
            )
            second_review = [
                {"topic": "Cell structure", "question": "Cell wall?", "is_correct": False},
                {"topic": "Cell structure", "question": "Cell nucleus?", "is_correct": False},
            ]
            db.execute(
                "INSERT INTO quiz_attempts "
                "(quiz_name, document_id, score, total_questions, review_json) "
                "VALUES (?, ?, ?, ?, ?)",
                ("Cell structure follow-up", document_id, 0, 2, json.dumps(second_review)),
            )
            db.commit()

        response = self.client.get("/performance")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Topics to review", page)
        self.assertIn("Cell structure", page)
        self.assertIn("Missed 4 of 5 answers", page)
        self.assertIn("20% correct", page)
        self.assertNotIn("What is a gene?", page)

    def test_weak_topic_page_waits_for_sufficient_data_then_classifies_topic(self):
        with self.app.app_context():
            db = get_db()
            document_id = db.execute(
                "INSERT INTO documents (title, filename, original_filename) "
                "VALUES (?, ?, ?)",
                ("Physics", "physics.pdf", "Physics.pdf"),
            ).lastrowid
            first_review = [
                {"topic": "Newton's laws", "question": f"Question {index}?", "is_correct": False}
                for index in range(3)
            ]
            db.execute(
                "INSERT INTO quiz_attempts "
                "(quiz_name, document_id, score, total_questions, review_json) "
                "VALUES (?, ?, ?, ?, ?)",
                ("First mechanics quiz", document_id, 0, 3, json.dumps(first_review)),
            )
            db.commit()

        first_page = self.client.get("/tools/weak-topics")
        self.assertEqual(first_page.status_code, 200)
        self.assertIn(b"Newton", first_page.data)
        self.assertIn(b"More Data Needed", first_page.data)
        self.assertNotIn(b"Needs Practice</span>", first_page.data)
        with self.app.app_context():
            db = get_db()
            topic = db.execute(
                "SELECT id FROM revision_topics WHERE title = ?",
                ("Newton's laws",),
            ).fetchone()
            topic_id = topic["id"]
            self.assertEqual(
                db.execute(
                    "SELECT total_questions, quiz_attempts, accuracy "
                    "FROM topic_performance WHERE topic_id = ?",
                    (topic_id,),
                ).fetchone()["quiz_attempts"],
                1,
            )
            db.execute(
                "INSERT INTO quiz_attempts "
                "(quiz_name, document_id, score, total_questions, review_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    "Second mechanics quiz",
                    document_id,
                    0,
                    1,
                    json.dumps([{
                        "topic": "Newton's laws",
                        "question": "Question 0?",
                        "is_correct": False,
                    }]),
                ),
            )
            db.commit()

        second_page = self.client.get("/tools/weak-topics")
        self.assertEqual(second_page.status_code, 200)
        self.assertIn(b"Needs Practice", second_page.data)
        self.assertIn(b"1 repeated miss", second_page.data)
        with self.app.app_context():
            performance = get_db().execute(
                "SELECT total_questions, incorrect_answers, quiz_attempts, accuracy "
                "FROM topic_performance WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()
            self.assertEqual(performance["total_questions"], 4)
            self.assertEqual(performance["incorrect_answers"], 4)
            self.assertEqual(performance["quiz_attempts"], 2)
            self.assertEqual(performance["accuracy"], 0)
            self.assertEqual(
                get_db().execute(
                    "SELECT COUNT(*) FROM topic_performance_history WHERE topic_id = ?",
                    (topic_id,),
                ).fetchone()[0],
                2,
            )

    def test_topic_performance_classifier_uses_evidence_and_trend(self):
        base = {
            "total_questions": 3,
            "quiz_attempts": 2,
            "accuracy": 40,
            "history": [
                {"accuracy": 50},
                {"accuracy": 30},
            ],
        }
        self.assertEqual(
            classify_topic_performance(
                **{**base, "total_questions": 2, "quiz_attempts": 1}
            ),
            "insufficient",
        )
        self.assertEqual(classify_topic_performance(**base), "weak")
        self.assertEqual(
            classify_topic_performance(
                **{
                    **base,
                    "accuracy": 60,
                    "history": [{"accuracy": 40}, {"accuracy": 65}],
                }
            ),
            "improving",
        )
        self.assertEqual(
            classify_topic_performance(
                **{
                    **base,
                    "accuracy": 70,
                    "history": [{"accuracy": 70}, {"accuracy": 70}],
                    "repeated_mistakes": 2,
                }
            ),
            "weak",
        )
        with self.assertRaises(ValueError):
            classify_topic_performance(
                **{**base, "accuracy": 101}
            )

    def test_performance_shows_no_weak_topics_when_all_answers_are_correct(self):
        with self.app.app_context():
            db = get_db()
            db.execute(
                "INSERT INTO quiz_attempts "
                "(quiz_name, score, total_questions, review_json) "
                "VALUES (?, ?, ?, ?)",
                ("Perfect quiz", 1, 1, json.dumps([{
                    "topic": "Cell structure",
                    "is_correct": True,
                }])),
            )
            db.commit()

        response = self.client.get("/performance")
        self.assertIn(b"No weak topics identified yet", response.data)
        self.assertNotIn(b"Missed 0 of 1 answers", response.data)

    def test_performance_page_aggregates_real_quiz_scores_and_subjects(self):
        with self.app.app_context():
            db = get_db()
            biology_id = db.execute(
                "INSERT INTO documents (title, filename, original_filename) "
                "VALUES (?, ?, ?)",
                ("Cell Biology", "biology.pdf", "Cell Biology.pdf"),
            ).lastrowid
            physics_id = db.execute(
                "INSERT INTO documents (title, filename, original_filename) "
                "VALUES (?, ?, ?)",
                ("Physics", "physics.pdf", "Physics.pdf"),
            ).lastrowid
            attempts = (
                ("Cell fundamentals", biology_id, 2, 4, "2026-01-02 10:00:00"),
                ("Mechanics", physics_id, 3, 4, "2026-01-03 10:00:00"),
                ("Genetics practice", biology_id, 4, 4, "2026-01-04 10:00:00"),
            )
            for quiz_name, document_id, score, total, completed_at in attempts:
                db.execute(
                    "INSERT INTO quiz_attempts "
                    "(quiz_name, document_id, score, total_questions, completed_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (quiz_name, document_id, score, total, completed_at),
                )
            db.execute(
                "INSERT INTO quiz_attempts "
                "(quiz_name, score, total_questions, completed_at) "
                "VALUES ('Unfinished', 0, 0, '2026-01-01 10:00:00')"
            )
            db.commit()

        response = self.client.get("/performance")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(">3</strong>", page)
        self.assertIn("Total quizzes completed</p>", page)
        self.assertIn("75%", page)
        self.assertIn("100%", page)
        self.assertIn("+50.0 pts", page)
        self.assertIn("Cell Biology", page)
        self.assertIn("Physics", page)
        self.assertIn("Genetics practice", page)
        self.assertIn("Mechanics", page)
        self.assertIn("performance.js", page)
        self.assertIn("score-trend-chart", page)
        self.assertIn("subject-performance-chart", page)
        chart_data = re.search(
            r"window\.studyPerformance\s*=\s*(\{.*?\});", page, re.DOTALL
        )
        self.assertIsNotNone(chart_data)
        chart_values = json.loads(chart_data.group(1))
        self.assertEqual(
            chart_values["trendScores"],
            [50.0, 75.0, 100.0],
        )
        self.assertEqual(
            chart_values["subjectLabels"],
            ["Cell Biology", "Physics"],
        )
        self.assertEqual(chart_values["subjectScores"], [75.0, 75.0])
        self.assertEqual(chart_values["subjectQuizCounts"], [2, 1])

        dashboard_response = self.client.get("/dashboard")
        self.assertIn(b"View performance", dashboard_response.data)
        self.assertIn(b"Quizzes completed", dashboard_response.data)
        self.assertIn(b">3</strong>", dashboard_response.data)
        self.assertIn(b"75%", dashboard_response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute(
                    "SELECT COUNT(*) FROM quiz_attempts WHERE total_questions > 0"
                ).fetchone()[0],
                3,
            )

    def test_notes_upload_extracts_text_and_open_delete_are_private(self):
        pdf = pymupdf.open()
        pdf.new_page()
        pdf.new_page().insert_text(
            (72, 72), "Photosynthesis converts light into energy."
        )
        try:
            pdf_bytes = pdf.tobytes()
        finally:
            pdf.close()
        response = self.client.post(
            "/notes",
            data={
                "title": "Photosynthesis notes",
                "document": (BytesIO(pdf_bytes), "Cell biology.pdf"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Photosynthesis notes was added to your notes.", response.data)
        self.assertIn(b"Photosynthesis notes", response.data)
        self.assertIn(b"Cell biology.pdf", response.data)

        with self.app.app_context():
            document = get_db().execute(
                "SELECT id, title, filename, original_filename, uploaded_at, "
                "extracted_text, page_count FROM documents"
            ).fetchone()
            self.assertEqual(document["title"], "Photosynthesis notes")
            self.assertEqual(document["original_filename"], "Cell biology.pdf")
            self.assertIn("Photosynthesis converts light into energy.", document["extracted_text"])
            self.assertTrue(document["uploaded_at"])
            self.assertEqual(document["page_count"], 2)
            page_rows = get_db().execute(
                "SELECT page_number, extracted_text FROM document_pages "
                "WHERE document_id = ? ORDER BY page_number",
                (document["id"],),
            ).fetchall()
            self.assertEqual(
                [(row["page_number"], row["extracted_text"]) for row in page_rows],
                [(1, ""), (2, "Photosynthesis converts light into energy.")],
            )

        saved_files = list((Path(self.temp_dir.name) / "uploads").glob("*.pdf"))
        self.assertEqual(len(saved_files), 1)
        self.assertRegex(document["filename"], re.compile(r"^[a-f0-9]{32}\.pdf$"))

        opened_pdf = self.client.get(f"/notes/{document['id']}/open")
        self.assertEqual(opened_pdf.status_code, 200)
        self.assertEqual(opened_pdf.mimetype, "application/pdf")
        self.assertEqual(opened_pdf.data, pdf_bytes)
        self.assertEqual(self.client.get(f"/uploads/{document['filename']}").status_code, 404)
        opened_pdf.close()

        details = self.client.get(f"/notes/{document['id']}")
        self.assertEqual(details.status_code, 200)
        self.assertIn(b"PDF preview", details.data)
        self.assertIn(b"Page 2", details.data)
        self.assertIn(b"Photosynthesis converts light into energy.", details.data)
        self.assertIn(b"AI Summary", details.data)
        self.assertIn(f"/notes/{document['id']}/download".encode(), details.data)
        self.assertIn(f'href="/notes/{document["id"]}"'.encode(), response.data)

        downloaded_pdf = self.client.get(f"/notes/{document['id']}/download")
        self.assertEqual(downloaded_pdf.status_code, 200)
        self.assertEqual(downloaded_pdf.data, pdf_bytes)
        self.assertIn("attachment", downloaded_pdf.headers["Content-Disposition"])
        downloaded_pdf.close()

        deleted = self.client.post(
            f"/notes/{document['id']}/delete", follow_redirects=True
        )
        self.assertIn(b"Photosynthesis notes was deleted.", deleted.data)
        self.assertFalse(saved_files[0].exists())
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM documents").fetchone()[0], 0
            )
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM document_pages").fetchone()[0],
                0,
            )

    def test_document_detail_backfills_page_text_for_existing_documents(self):
        pdf_bytes = self.make_text_pdf("Legacy page text.")
        upload_folder = Path(self.temp_dir.name) / "uploads"
        upload_folder.mkdir(parents=True, exist_ok=True)
        (upload_folder / "legacy.pdf").write_bytes(pdf_bytes)
        with self.app.app_context():
            document_id = get_db().execute(
                "INSERT INTO documents "
                "(title, filename, original_filename, extracted_text) "
                "VALUES (?, ?, ?, ?)",
                ("Legacy notes", "legacy.pdf", "legacy.pdf", "Legacy page text."),
            ).lastrowid
            get_db().commit()

        response = self.client.get(f"/notes/{document_id}")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Legacy page text.", response.data)
        with self.app.app_context():
            document = get_db().execute(
                "SELECT page_count FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            self.assertEqual(document["page_count"], 1)
            self.assertEqual(
                get_db().execute(
                    "SELECT extracted_text FROM document_pages WHERE document_id = ?",
                    (document_id,),
                ).fetchone()["extracted_text"],
                "Legacy page text.",
            )

    def test_notes_upload_rejects_non_pdf_files(self):
        response = self.client.post(
            "/notes",
            data={"document": (BytesIO(b"not a PDF"), "notes.txt")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Please choose a PDF file.", response.data)

    def test_notes_upload_rejects_empty_corrupt_and_scanned_pdfs(self):
        cases = (
            (b"", "The selected PDF is empty."),
            (b"%PDF-1.4\nnot a real PDF", "This PDF is corrupted or could not be opened."),
            (
                self.make_scanned_pdf(),
                "No selectable text was found.",
            ),
        )
        for pdf_bytes, expected_message in cases:
            with self.subTest(expected_message=expected_message):
                response = self.client.post(
                    "/notes",
                    data={"document": (BytesIO(pdf_bytes), "lecture.pdf")},
                    content_type="multipart/form-data",
                    follow_redirects=True,
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn(expected_message.encode(), response.data)

        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM documents").fetchone()[0], 0
            )
        self.assertEqual(
            list((Path(self.temp_dir.name) / "uploads").glob("*.pdf")), []
        )

    def test_upload_size_limit_has_a_clear_message(self):
        self.app.config["MAX_CONTENT_LENGTH"] = 512
        response = self.client.post(
            "/notes",
            data={"document": (BytesIO(b"%PDF-" + b"x" * 1024), "large.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"That upload is too large.", response.data)

    def test_existing_database_is_migrated_with_document_title(self):
        legacy_path = Path(self.temp_dir.name) / "legacy.sqlite3"
        legacy_db = sqlite3.connect(legacy_path)
        legacy_db.execute(
            "CREATE TABLE documents ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL, "
            "original_filename TEXT NOT NULL, extracted_text TEXT NOT NULL DEFAULT '', "
            "uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        legacy_db.execute(
            "INSERT INTO documents (filename, original_filename) VALUES (?, ?)",
            ("legacy.pdf", "Legacy notes.pdf"),
        )
        legacy_db.execute(
            "CREATE TABLE summaries ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, document_id INTEGER NOT NULL, "
            "title TEXT NOT NULL, content TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        legacy_db.execute(
            "INSERT INTO summaries (document_id, title, content) VALUES (?, ?, ?)",
            (1, "Legacy summary", "{}"),
        )
        legacy_db.commit()
        legacy_db.close()

        migrated_app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": str(legacy_path),
                "UPLOAD_FOLDER": str(Path(self.temp_dir.name) / "legacy-uploads"),
            }
        )
        with migrated_app.app_context():
            document = get_db().execute("SELECT title FROM documents").fetchone()
            self.assertEqual(document["title"], "Legacy notes.pdf")
            summary = get_db().execute(
                "SELECT summary_length, subject, explanation_level FROM summaries"
            ).fetchone()
            self.assertEqual(summary["summary_length"], "medium")
            self.assertEqual(summary["subject"], "auto")
            self.assertEqual(summary["explanation_level"], "beginner")

    def test_existing_quiz_attempts_are_migrated_and_score_is_backfilled(self):
        legacy_path = Path(self.temp_dir.name) / "legacy-quizzes.sqlite3"
        legacy_db = sqlite3.connect(legacy_path)
        legacy_db.executescript(
            "CREATE TABLE documents ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL DEFAULT '', "
            "filename TEXT NOT NULL, original_filename TEXT NOT NULL, "
            "extracted_text TEXT NOT NULL DEFAULT '', "
            "uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
            "CREATE TABLE quiz_attempts ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, document_id INTEGER, "
            "score INTEGER NOT NULL, total_questions INTEGER NOT NULL, "
            "completed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
            "INSERT INTO documents (filename, original_filename) "
            "VALUES ('old.pdf', 'Old notes.pdf');"
            "INSERT INTO quiz_attempts (document_id, score, total_questions) "
            "VALUES (1, 3, 4);"
        )
        legacy_db.commit()
        legacy_db.close()

        migrated_app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": str(legacy_path),
                "UPLOAD_FOLDER": str(Path(self.temp_dir.name) / "legacy-uploads"),
            }
        )
        with migrated_app.app_context():
            attempt = get_db().execute(
                "SELECT quiz_name, score_percentage, review_json FROM quiz_attempts"
            ).fetchone()
            self.assertEqual(attempt["quiz_name"], "Previous quiz")
            self.assertEqual(attempt["score_percentage"], 75)
            self.assertEqual(attempt["review_json"], "[]")
            columns = {
                row["name"]
                for row in get_db().execute(
                    "PRAGMA table_info(quiz_attempts)"
                ).fetchall()
            }
            self.assertIn("review_json", columns)
            self.assertIn("quiz_id", columns)

    def test_existing_quizzes_and_decks_are_migrated_without_losing_rows(self):
        legacy_path = Path(self.temp_dir.name) / "legacy-revision-material.sqlite3"
        legacy_db = sqlite3.connect(legacy_path)
        legacy_db.executescript(
            "CREATE TABLE documents ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL DEFAULT '', "
            "filename TEXT NOT NULL, original_filename TEXT NOT NULL, "
            "extracted_text TEXT NOT NULL DEFAULT '', "
            "uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
            "INSERT INTO documents (filename, original_filename) "
            "VALUES ('old.pdf', 'Old notes.pdf');"
            "CREATE TABLE quizzes ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, document_id INTEGER NOT NULL, "
            "quiz_name TEXT NOT NULL, difficulty TEXT NOT NULL, "
            "total_questions INTEGER NOT NULL, questions_json TEXT NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
            "INSERT INTO quizzes "
            "(document_id, quiz_name, difficulty, total_questions, questions_json) "
            "VALUES (1, 'Old quiz', 'easy', 1, '{}');"
            "CREATE TABLE flashcard_decks ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, document_id INTEGER NOT NULL, "
            "deck_name TEXT NOT NULL, card_count INTEGER NOT NULL, "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
            "INSERT INTO flashcard_decks (document_id, deck_name, card_count) "
            "VALUES (1, 'Old deck', 1);"
        )
        legacy_db.commit()
        legacy_db.close()

        migrated_app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": str(legacy_path),
                "UPLOAD_FOLDER": str(Path(self.temp_dir.name) / "legacy-uploads"),
            }
        )
        with migrated_app.app_context():
            quiz_columns = {
                row["name"]
                for row in get_db().execute("PRAGMA table_info(quizzes)").fetchall()
            }
            deck_columns = {
                row["name"]
                for row in get_db()
                .execute("PRAGMA table_info(flashcard_decks)")
                .fetchall()
            }
            self.assertIn("revision_topic_id", quiz_columns)
            self.assertIn("revision_topic_id", deck_columns)
            self.assertEqual(
                get_db().execute("SELECT quiz_name FROM quizzes").fetchone()[0],
                "Old quiz",
            )
            self.assertEqual(
                get_db().execute("SELECT deck_name FROM flashcard_decks").fetchone()[0],
                "Old deck",
            )

    def test_quiz_generator_creates_grounded_quiz_without_exposing_answers(self):
        document_id = self.add_document("Photosynthesis converts light into chemical energy.")
        generated = {
            "questions": [
                {
                    "topic": "Photosynthesis",
                    "question": f"What does photosynthesis convert? ({index})",
                    "options": {
                        "A": "Light energy",
                        "B": "Sound energy",
                        "C": "Heat energy",
                        "D": "Electrical energy",
                    },
                    "correct_answer": "A",
                    "explanation": "The notes state that light becomes chemical energy.",
                }
                for index in range(5)
            ]
        }

        with patch(
            "services.quiz_service._request_completion",
            return_value=json.dumps(generated),
        ) as request_completion:
            response = self.client.post(
                "/tools/quiz-generator",
                data={
                    "document_id": str(document_id),
                    "number_of_questions": "5",
                    "difficulty": "easy",
                },
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"What does photosynthesis convert?", response.data)
        self.assertIn(b"Light energy", response.data)
        self.assertNotIn(b"correct_answer", response.data)
        self.assertNotIn(b"The notes state that light becomes chemical energy.", response.data)
        self.assertIn(
            "Photosynthesis converts light into chemical energy.",
            request_completion.call_args.args[0][1]["content"],
        )
        response_schema = request_completion.call_args.kwargs["require_json"]
        self.assertEqual(
            response_schema["properties"]["questions"]["minItems"],
            5,
        )
        self.assertEqual(
            response_schema["properties"]["questions"]["maxItems"],
            5,
        )
        with self.app.app_context():
            quiz = get_db().execute(
                "SELECT quiz_name, document_id, total_questions, questions_json FROM quizzes"
            ).fetchone()
            self.assertEqual(quiz["document_id"], document_id)
            self.assertEqual(quiz["total_questions"], 5)
            self.assertEqual(
                json.loads(quiz["questions_json"])["questions"][0]["correct_answer"],
                "A",
            )
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM quiz_attempts").fetchone()[0],
                0,
            )

    def test_quiz_generator_offers_only_supported_question_counts(self):
        self.add_document()
        response = self.client.get("/tools/quiz-generator")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn('<option value="5">5 questions</option>', page)
        self.assertIn('<option value="10" selected>10 questions</option>', page)
        self.assertIn('<option value="20">20 questions</option>', page)
        question_select = re.search(
            r'<select id="question-count".*?</select>', page, re.DOTALL
        )
        self.assertIsNotNone(question_select)
        self.assertEqual(
            re.findall(r'<option value="(\d+)"', question_select.group(0)),
            ["5", "10", "20"],
        )

    def test_quiz_submission_is_scored_on_server_and_cannot_be_submitted_twice(self):
        document_id = self.add_document()
        questions = [
            {
                "question": "First question?",
                "options": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"},
                "correct_answer": "A",
                "explanation": "Source-backed first explanation.",
            },
            {
                "question": "Second question?",
                "options": {"A": "North", "B": "South", "C": "East", "D": "West"},
                "correct_answer": "D",
                "explanation": "Source-backed second explanation.",
            },
        ]
        with self.app.app_context():
            cursor = get_db().execute(
                "INSERT INTO quizzes "
                "(document_id, quiz_name, difficulty, total_questions, questions_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    document_id,
                    "Geography practice",
                    "medium",
                    2,
                    json.dumps({"questions": questions}),
                ),
            )
            get_db().commit()
            quiz_id = cursor.lastrowid

        play_response = self.client.get(f"/quizzes/{quiz_id}")
        self.assertEqual(play_response.status_code, 200)
        self.assertIn(b"First question?", play_response.data)
        self.assertNotIn(b"Source-backed first explanation.", play_response.data)
        self.assertNotIn(b"correct_answer", play_response.data)

        result_response = self.client.post(
            f"/quizzes/{quiz_id}",
            data={
                "answer_0": "A",
                "answer_1": "B",
                "correct_answer_0": "D",
            },
            follow_redirects=True,
        )
        self.assertEqual(result_response.status_code, 200)
        self.assertIn(b"50%", result_response.data)
        self.assertIn(b"Source-backed first explanation.", result_response.data)
        self.assertIn(b"Correct answer", result_response.data)

        duplicate_response = self.client.post(
            f"/quizzes/{quiz_id}",
            data={"answer_0": "D", "answer_1": "D"},
            follow_redirects=True,
        )
        self.assertIn(b"50%", duplicate_response.data)
        with self.app.app_context():
            attempt = get_db().execute(
                "SELECT quiz_name, score, total_questions, score_percentage, review_json "
                "FROM quiz_attempts WHERE quiz_id = ?",
                (quiz_id,),
            ).fetchone()
            self.assertEqual(attempt["quiz_name"], "Geography practice")
            self.assertEqual(attempt["score"], 1)
            self.assertEqual(attempt["total_questions"], 2)
            self.assertEqual(attempt["score_percentage"], 50)
            saved_review = json.loads(attempt["review_json"])
            self.assertEqual(saved_review[1]["selected_answer"], "B")
            self.assertTrue(all(answer["topic_id"] > 0 for answer in saved_review))
            self.assertEqual(
                get_db().execute(
                    "SELECT COUNT(*) FROM topic_performance_history "
                    "WHERE quiz_attempt_id = (SELECT id FROM quiz_attempts WHERE quiz_id = ?)",
                    (quiz_id,),
                ).fetchone()[0],
                2,
            )
            self.assertEqual(
                get_db().execute(
                    "SELECT COUNT(*) FROM quiz_attempts WHERE quiz_id = ?", (quiz_id,)
                ).fetchone()[0],
                1,
            )

    def test_quiz_generator_rejects_invalid_count_and_invalid_ai_json(self):
        document_id = self.add_document()
        with patch("services.quiz_service._request_completion") as request_completion:
            response = self.client.post(
                "/tools/quiz-generator",
                data={
                    "document_id": str(document_id),
                    "number_of_questions": "3",
                    "difficulty": "medium",
                },
                follow_redirects=True,
            )
        self.assertIn(b"Choose 5, 10, or 20 questions.", response.data)
        request_completion.assert_not_called()

        with patch(
            "services.quiz_service._request_completion",
            return_value='{"questions":[]}',
        ):
            response = self.client.post(
                "/tools/quiz-generator",
                data={
                    "document_id": str(document_id),
                    "number_of_questions": "5",
                    "difficulty": "medium",
                },
                follow_redirects=True,
            )
        self.assertIn(b"returned 0 questions", response.data)

        malformed_question = {
            "question": "Question with incomplete choices?",
            "topic": "Source topic",
            "options": {"A": "Only one option"},
            "correct_answer": "A",
            "explanation": "A short source-based explanation.",
        }
        malformed_questions = {
            "questions": [
                malformed_question
                for _ in range(5)
            ]
        }
        with patch(
            "services.quiz_service._request_completion",
            return_value=json.dumps(malformed_questions),
        ):
            response = self.client.post(
                "/tools/quiz-generator",
                data={
                    "document_id": str(document_id),
                    "number_of_questions": "5",
                    "difficulty": "medium",
                },
                follow_redirects=True,
            )
        self.assertIn(b"must have four non-empty options", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM quizzes").fetchone()[0], 0
            )

    def test_quiz_generator_reports_slow_local_model(self):
        document_id = self.add_document()
        response = self.client.post(
            "/tools/quiz-generator",
            data={
                "document_id": str(document_id),
                "number_of_questions": "5",
                "difficulty": "easy",
            },
            follow_redirects=True,
        )
        self.assertIn(b"local model took too long", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM quizzes").fetchone()[0], 0
            )

    def test_summary_reports_local_model_timeout_and_does_not_save_fallback_content(self):
        with self.app.app_context():
            get_db().execute(
                "INSERT INTO documents (title, filename, original_filename, extracted_text) "
                "VALUES (?, ?, ?, ?)",
                ("Biology notes", "biology.pdf", "biology.pdf", "Source text only."),
            )
            get_db().commit()

        response = self.client.post(
            "/tools/summary",
            data={"document_id": "1"},
            follow_redirects=True,
        )
        self.assertIn(b"local model took too long", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM summaries").fetchone()[0], 0
            )

    def test_summary_page_lists_documents_and_available_lengths(self):
        with self.app.app_context():
            db = get_db()
            db.executemany(
                "INSERT INTO documents "
                "(title, filename, original_filename, extracted_text) "
                "VALUES (?, ?, ?, ?)",
                [
                    ("Lecture notes", "lecture.pdf", "lecture.pdf", "Text from notes."),
                    ("Scanned notes", "scan.pdf", "scan.pdf", ""),
                ],
            )
            db.commit()

        response = self.client.get("/tools/summary")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"lecture.pdf", response.data)
        self.assertIn(b"scan.pdf", response.data)
        self.assertIn(b"no extracted text", response.data)
        self.assertIn(b'value="short"', response.data)
        self.assertIn(b'value="medium"', response.data)
        self.assertIn(b'value="long"', response.data)
        self.assertNotIn(b"SOON", response.data)

    def test_summary_reports_missing_text_and_invalid_length(self):
        document_id = self.add_document("")
        response = self.client.post(
            "/tools/summary",
            data={"document_id": str(document_id), "summary_length": "medium"},
            follow_redirects=True,
        )
        self.assertIn(b"no extracted text to summarize", response.data)

        document_id = self.add_document("Source fact for summary.")
        response = self.client.post(
            "/tools/summary",
            data={"document_id": str(document_id), "summary_length": "extra-long"},
            follow_redirects=True,
        )
        self.assertIn(b"Choose Short, Medium, or Long summary length.", response.data)
        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM summaries").fetchone()[0], 0
            )

    def test_chapter_detection_preserves_pdf_order_and_uses_source_headings(self):
        chapters = detect_chapters(
            [
                (1, "Opening notes before the first chapter.\nChapter 1: Foundations\nA database stores information."),
                (2, "Chapter 2: Retrieval\nRetrieval finds relevant records."),
            ]
        )

        self.assertEqual(
            [chapter["title"] for chapter in chapters],
            ["Foundations", "Retrieval"],
        )
        self.assertEqual([chapter["start_page"] for chapter in chapters], [1, 2])
        self.assertIn("Opening notes", chapters[0]["text"])
        self.assertIn("Retrieval finds", chapters[1]["text"])

        sections = detect_chapters(
            [
                (
                    3,
                    "Database Design\nDatabase design organizes information in tables.\n"
                    "Normalization\nNormalization reduces repeated data across related tables.",
                )
            ]
        )
        self.assertEqual(
            [chapter["title"] for chapter in sections],
            ["Database Design", "Normalization"],
        )
        self.assertEqual(detect_chapters([(1, "Just a paragraph without a heading.")])[0]["title"], "Full document")

    def test_learning_overview_rejects_unverified_emphasis_and_formulas(self):
        source = "The notes describe a table containing related records."
        output = learning_overview_payload()
        output["topics"][0]["source_emphasis"] = True
        output["topics"][0]["source_emphasis_evidence"] = "The topic is important"
        output["formulas"] = [{"formula": "x = y + z", "meaning": "A made-up formula."}]

        validated = _validate_learning_overview(json.dumps(output), source)

        self.assertFalse(validated["topics"][0]["source_emphasis"])
        self.assertEqual(validated["formulas"], [])
        self.assertEqual(validated["diagrams"][0]["topic_title"], "Relational database")
        self.assertEqual(validated["subject_area"], "Not identified from the notes")
        self.assertEqual(validated["subject_evidence"], "")

    def test_learning_overview_is_saved_reopened_and_tracks_topic_state(self):
        source_text = (
            "Chapter 1: Database Design\n"
            "A relational database organizes data into related tables. "
            "A primary key uniquely identifies each row."
        )
        document_id = self.add_document(source_text)
        retrieved = {
            "context": "[Page 1]\n" + source_text,
            "sources": [{"page_number": 1, "chunk_index": 0}],
        }
        with (
            patch("app.retrieve_relevant_context", return_value=retrieved) as rag_retrieval,
            patch(
                "app.generate_learning_overview",
                side_effect=[
                    learning_overview_payload(),
                    learning_overview_payload("An updated source-based definition."),
                ],
            ) as generate_overview,
        ):
            response = self.client.post(
                "/tools/summary",
                data={
                    "document_id": str(document_id),
                    "summary_type": "learning_overview",
                    "chapter_index": "0",
                    "summary_length": "medium",
                    "subject": "Mathematics",
                    "explanation_level": "advanced",
                },
                follow_redirects=True,
            )

            self.assertEqual(response.status_code, 200)
            self.assertIn(b"AI SMART LEARNING OVERVIEW", response.data)
            self.assertIn(b"Relational database", response.data)
            self.assertIn(b"Tables and relationships", response.data)

            with self.app.app_context():
                saved = get_db().execute(
                    "SELECT id, summary_type, chapter_title, chapter_index, "
                    "subject, explanation_level, content "
                    "FROM summaries"
                ).fetchone()
                self.assertEqual(saved["summary_type"], "learning_overview")
                self.assertEqual(saved["chapter_title"], "Database Design")
                self.assertEqual(saved["chapter_index"], 0)
                self.assertEqual(saved["subject"], "Mathematics")
                self.assertEqual(saved["explanation_level"], "advanced")
                overview_id = saved["id"]
                stored_content = json.loads(saved["content"])
                self.assertEqual(stored_content["subject_area"], "Mathematics")
                self.assertEqual(stored_content["explanation_level"], "advanced")
                self.assertEqual(stored_content["sources"], retrieved["sources"])
                self.assertEqual(
                    stored_content["topics"][0]["sources"], retrieved["sources"]
                )

            state_response = self.client.post(
                f"/summaries/{overview_id}/topic-state",
                json={
                    "topic_title": "Relational database",
                    "action": "complete",
                    "enabled": True,
                },
            )
            self.assertEqual(state_response.status_code, 200)
            self.assertEqual(state_response.json["completed_count"], 1)

            reopened = self.client.get(f"/summaries/{overview_id}")
            self.assertEqual(reopened.status_code, 200)
            self.assertIn(b"topics completed", reopened.data)
            self.assertIn(b"Completed", reopened.data)

            download = self.client.get(f"/summaries/{overview_id}/download")
            self.assertEqual(download.status_code, 200)
            self.assertIn("attachment;", download.headers["Content-Disposition"])
            self.assertEqual(
                json.loads(download.data)["content"]["chapter_title"],
                "Database Design",
            )
            self.assertIn(b"Mathematics", reopened.data)
            self.assertIn(b"Advanced level", reopened.data)

            regenerated = self.client.post(
                f"/summaries/{overview_id}/regenerate-topic",
                data={"topic_title": "Relational database"},
                follow_redirects=True,
            )
            self.assertEqual(regenerated.status_code, 200)
            self.assertIn(b"An updated source-based definition.", regenerated.data)

        self.assertEqual(rag_retrieval.call_count, 4)
        self.assertEqual(generate_overview.call_count, 2)
        self.assertEqual(generate_overview.call_args.kwargs["focus_topic"], "Relational database")
        self.assertEqual(generate_overview.call_args.kwargs["subject"], "Mathematics")
        self.assertEqual(generate_overview.call_args.kwargs["explanation_level"], "advanced")

    def test_learning_overview_rejects_unsupported_subject_and_level(self):
        document_id = self.add_document(
            "Chapter 1: Learning\nThis section contains academic source material."
        )
        base_data = {
            "document_id": str(document_id),
            "summary_type": "learning_overview",
            "chapter_index": "0",
        }
        for invalid_data, expected_message in (
            ({"subject": "Astronomy", "explanation_level": "beginner"},
             b"Choose a supported academic subject."),
            ({"subject": "Mathematics", "explanation_level": "expert"},
             b"Choose Beginner, Intermediate, or Advanced explanation level."),
            ({"subject": "other", "custom_subject": "", "explanation_level": "beginner"},
             b"Enter an academic subject"),
        ):
            response = self.client.post(
                "/tools/summary",
                data={**base_data, **invalid_data},
                follow_redirects=True,
            )
            self.assertIn(expected_message, response.data)

        with self.app.app_context():
            self.assertEqual(
                get_db().execute("SELECT COUNT(*) FROM summaries").fetchone()[0], 0
            )

    def test_summary_is_generated_from_selected_document_and_saved(self):
        output = {
            "chapter_overview": "Plants use light energy to make sugars.",
            "important_topics": ["Photosynthesis"],
            "key_definitions": [
                {"term": "Chlorophyll", "definition": "The green pigment named in the notes."}
            ],
            "important_points": ["Light energy is converted to chemical energy."],
            "revision_notes": ["Remember the role of chlorophyll."],
        }
        with self.app.app_context():
            cursor = get_db().execute(
                "INSERT INTO documents (title, filename, original_filename, extracted_text) "
                "VALUES (?, ?, ?, ?)",
                (
                    "Plant biology",
                    "plant-biology.pdf",
                    "plant-biology.pdf",
                    "Source fact: plants use light energy.",
                ),
            )
            get_db().commit()

        with patch(
            "services.summary_service._request_completion",
            return_value=json.dumps(output),
        ) as request_completion:
            response = self.client.post(
                "/tools/summary",
                data={
                    "document_id": str(cursor.lastrowid),
                    "summary_length": "long",
                },
                follow_redirects=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Chapter overview", response.data)
        self.assertIn(b"Plants use light energy to make sugars.", response.data)
        self.assertIn(b"Key definitions", response.data)
        self.assertIn(b"Short revision notes", response.data)
        self.assertIn(b"Long summary", response.data)
        request_messages = request_completion.call_args.args[0]
        self.assertIn("Source fact: plants use light energy.", request_messages[1]["content"])
        self.assertIn("Requested length guidance", request_messages[1]["content"])
        self.assertIn("detailed overview", request_messages[1]["content"])
        self.assertEqual(request_completion.call_args.args[1], "test-model")
        self.assertEqual(
            request_completion.call_args.kwargs["require_json"]["required"],
            [
                "chapter_overview",
                "important_topics",
                "key_definitions",
                "important_points",
                "revision_notes",
            ],
        )
        with self.app.app_context():
            saved = get_db().execute(
                "SELECT document_id, title, content, summary_length FROM summaries"
            ).fetchone()
            self.assertEqual(saved["document_id"], cursor.lastrowid)
            self.assertIn("Plant biology", saved["title"])
            self.assertEqual(saved["summary_length"], "long")
            self.assertIn("chapter_overview", saved["content"])

        dashboard_response = self.client.get("/dashboard")
        self.assertIn(
            b"<strong>1</strong><p>Total summaries</p>",
            dashboard_response.data,
        )

    def test_long_summary_uses_chunk_summaries_before_final_summary(self):
        final_json = (
            '{"chapter_overview":"Source-based overview",'
            '"important_topics":[],"key_definitions":[],"important_points":[],'
            '"revision_notes":[]}'
        )
        with (
            patch("services.summary_service.CHUNK_WORD_LIMIT", 5),
            patch("services.summary_service.CHUNK_OVERLAP_WORDS", 1),
            patch(
                "services.summary_service._request_completion",
                side_effect=["chunk one digest", "chunk two digest", "chunk three digest", final_json],
            ) as request_completion,
        ):
            result = generate_summary(
                "one two three four five six seven eight nine ten eleven twelve",
                "test-model",
            )

        self.assertEqual(result["chapter_overview"], "Source-based overview")
        self.assertEqual(request_completion.call_count, 4)
        final_prompt = request_completion.call_args_list[-1].args[0][1]["content"]
        self.assertIn("chunk one digest", final_prompt)
        self.assertIn("chunk three digest", final_prompt)

    def test_ollama_completion_uses_loopback_and_json_format(self):
        response = Mock()
        response.status_code = 200
        response.ok = True
        response.json.return_value = {"message": {"content": '{"ok":true}'}}

        with patch(
            "services.ollama_service.requests.post", return_value=response
        ) as post:
            result = request_completion(
                [{"role": "user", "content": "source"}],
                "test-model",
                require_json=True,
                base_url="http://127.0.0.1:11434",
                num_ctx=2048,
                timeout_seconds=5,
            )

        self.assertEqual(result, '{"ok":true}')
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:11434/api/chat")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["format"], "json")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["num_ctx"], 2048)
        self.assertNotIn("Authorization", post.call_args.kwargs.get("headers", {}))

    def test_ollama_completion_accepts_a_json_schema(self):
        response = Mock()
        response.status_code = 200
        response.ok = True
        response.json.return_value = {"message": {"content": '{"items":[]}'}}
        schema = {
            "type": "object",
            "properties": {"items": {"type": "array", "maxItems": 0}},
            "required": ["items"],
            "additionalProperties": False,
        }

        with patch(
            "services.ollama_service.requests.post", return_value=response
        ) as post:
            request_completion(
                [{"role": "user", "content": "source"}],
                "test-model",
                require_json=schema,
                base_url="http://127.0.0.1:11434",
            )

        self.assertEqual(post.call_args.kwargs["json"]["format"], schema)

    def test_ollama_rejects_non_loopback_urls_before_sending_requests(self):
        with patch("services.ollama_service.requests.post") as post:
            with self.assertRaisesRegex(OllamaServiceError, "configured on this computer"):
                request_completion(
                    [{"role": "user", "content": "source"}],
                    "test-model",
                    base_url="http://example.com:11434",
                )
        post.assert_not_called()

    def test_ollama_reports_a_stopped_local_service(self):
        with (
            patch(
                "services.ollama_service.requests.post",
                side_effect=requests.ConnectionError,
            ),
            self.assertRaises(OllamaServiceError) as error,
        ):
            request_completion(
                [{"role": "user", "content": "source"}],
                "test-model",
                base_url="http://127.0.0.1:11434",
            )
        self.assertEqual(
            str(error.exception),
            "Local AI service is not running. Please start Ollama.",
        )

    def test_local_ai_status_reports_stopped_ollama(self):
        response = self.client.get("/api/local-ai/status")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json["connected"])
        self.assertFalse(response.json["ready"])
        self.assertEqual(
            response.json["message"],
            "Local AI service is not running. Please start Ollama.",
        )


if __name__ == "__main__":
    unittest.main()

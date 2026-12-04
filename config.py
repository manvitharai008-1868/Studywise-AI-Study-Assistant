import os
import secrets
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _secret_key_from_environment():
    configured_secret_key = os.environ.get("SECRET_KEY")
    if configured_secret_key and configured_secret_key != "replace-with-a-random-secret":
        return configured_secret_key
    return secrets.token_hex(32)


class Config:
    SECRET_KEY = _secret_key_from_environment()
    DATABASE_PATH = os.environ.get(
        "DATABASE_PATH", str(BASE_DIR / "database" / "study_assistant.sqlite3")
    )
    UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", str(BASE_DIR / "uploads"))
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    OLLAMA_BASE_URL = os.environ.get(
        "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
    ).strip()
    OLLAMA_CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "llama3.2:1b").strip()
    OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
    OLLAMA_TIMEOUT_SECONDS = float(
        os.environ.get("OLLAMA_TIMEOUT_SECONDS", "300")
    )
    SENTENCE_TRANSFORMER_MODEL = os.environ.get(
        "SENTENCE_TRANSFORMER_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    VIDEO_OUTPUT_FOLDER = os.environ.get(
        "VIDEO_OUTPUT_FOLDER",
        str(BASE_DIR / "uploads" / "generated_videos"),
    )
    FFMPEG_BINARY = os.environ.get("FFMPEG_BINARY", "").strip()
    PIPER_MODEL_PATH = os.environ.get(
        "PIPER_MODEL_PATH",
        str(BASE_DIR / "models" / "piper" / "en_US-lessac-medium.onnx"),
    )
    MERMAID_CLI_BINARY = os.environ.get("MERMAID_CLI_BINARY", "mmdc").strip()
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

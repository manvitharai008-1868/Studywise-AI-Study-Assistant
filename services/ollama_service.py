import ipaddress
from urllib.parse import urlsplit

import requests

from config import Config


STATUS_TIMEOUT_SECONDS = 2


class OllamaServiceError(ValueError):
    """Raised when the local Ollama service cannot provide a completion."""


def _local_base_url(base_url: str | None = None) -> str:
    configured_url = (base_url or Config.OLLAMA_BASE_URL).strip().rstrip("/")
    try:
        parsed_url = urlsplit(configured_url)
        hostname = parsed_url.hostname
        port = parsed_url.port
    except ValueError as error:
        raise OllamaServiceError(
            "OLLAMA_BASE_URL must be a valid local URL such as "
            "http://127.0.0.1:11434."
        ) from error

    is_loopback = False
    if hostname:
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = hostname.lower() == "localhost"

    if (
        parsed_url.scheme != "http"
        or not is_loopback
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.path not in ("", "/")
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise OllamaServiceError(
            "Ollama must be configured on this computer using "
            "http://127.0.0.1:11434 or http://localhost:11434."
        )

    netloc = parsed_url.hostname
    if ":" in netloc:
        netloc = f"[{netloc}]"
    if port is not None:
        netloc = f"{netloc}:{port}"
    return f"http://{netloc}"


def get_local_ai_status(
    base_url: str,
    chat_model: str,
    embedding_model: str,
) -> dict[str, str | bool]:
    try:
        local_url = _local_base_url(base_url)
    except OllamaServiceError as error:
        return {
            "connected": False,
            "ready": False,
            "message": str(error),
            "chat_model": chat_model,
            "embedding_model": embedding_model,
        }

    try:
        response = requests.get(
            f"{local_url}/api/tags",
            timeout=STATUS_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException:
        return {
            "connected": False,
            "ready": False,
            "message": "Local AI service is not running. Please start Ollama.",
            "chat_model": chat_model,
            "embedding_model": embedding_model,
        }
    except ValueError:
        return {
            "connected": False,
            "ready": False,
            "message": "Ollama returned an unreadable local status response.",
            "chat_model": chat_model,
            "embedding_model": embedding_model,
        }

    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return {
            "connected": False,
            "ready": False,
            "message": "Ollama returned an invalid local model list.",
            "chat_model": chat_model,
            "embedding_model": embedding_model,
        }

    available_models = {
        model_name
        for model in models
        if isinstance(model, dict)
        for model_name in (model.get("name"), model.get("model"))
        if isinstance(model_name, str)
    }
    if chat_model not in available_models:
        return {
            "connected": True,
            "ready": False,
            "message": (
                f"Ollama is running, but {chat_model} is not installed. "
                f"Run `ollama pull {chat_model}`."
            ),
            "chat_model": chat_model,
            "embedding_model": embedding_model,
        }

    return {
        "connected": True,
        "ready": True,
        "message": f"Local AI ready · {chat_model}",
        "chat_model": chat_model,
        "embedding_model": embedding_model,
    }


def request_completion(
    messages: list[dict[str, str]],
    model: str,
    require_json: bool | dict[str, object] = False,
    *,
    base_url: str | None = None,
    num_ctx: int | None = None,
    timeout_seconds: float | None = None,
) -> str:
    local_url = _local_base_url(base_url)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": num_ctx or Config.OLLAMA_NUM_CTX,
        },
    }
    if isinstance(require_json, dict):
        payload["format"] = require_json
    elif require_json:
        payload["format"] = "json"

    try:
        response = requests.post(
            f"{local_url}/api/chat",
            json=payload,
            timeout=timeout_seconds or Config.OLLAMA_TIMEOUT_SECONDS,
        )
    except requests.Timeout as error:
        raise OllamaServiceError(
            "The local model took too long to respond. Try again or use a smaller Ollama model."
        ) from error
    except requests.ConnectionError as error:
        raise OllamaServiceError(
            "Local AI service is not running. Please start Ollama."
        ) from error
    except requests.RequestException as error:
        raise OllamaServiceError(
            "Could not contact the local Ollama service."
        ) from error

    if response.status_code == 404:
        raise OllamaServiceError(
            f"The local model {model} is not installed. Run `ollama pull {model}`."
        )
    if not response.ok:
        raise OllamaServiceError(
            f"Ollama returned an error (HTTP {response.status_code}). "
            "Check the local model and try again."
        )

    try:
        response_data = response.json()
        content = response_data["message"]["content"]
    except (ValueError, KeyError, TypeError) as error:
        raise OllamaServiceError(
            "Ollama returned an unreadable or incomplete response."
        ) from error

    if not isinstance(content, str) or not content.strip():
        raise OllamaServiceError("The local model returned an empty response.")
    return content.strip()

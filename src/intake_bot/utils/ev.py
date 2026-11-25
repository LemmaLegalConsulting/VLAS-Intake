import os
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv(os.getenv("INTAKE_BOT_ENV_FILE") or None, override=True)


def require_ev(key: str) -> str:
    """
    Ensure that the specified environment variable is set to a non-empty value.

    Environment variables assigned as `VAR=` are treated as unset.

    Args:
        key (str): The name of the environment variable to check.

    Returns:
        str: The value of the environment variable.

    Raises:
        ValueError: If the environment variable is missing or empty.
    """
    if not (value := os.getenv(key)):
        raise ValueError(f"""The {key} environment variable must be set.""")
    return value


def ev_is_true(key: str, *, default: bool = False) -> bool:
    """
    Check if the specified environment variable is set to 'true' (case-insensitive) or '1'.

    When unset or blank, returns ``default``.
    """
    raw = os.getenv(key, "").strip().lower()
    if not raw:
        return default
    return raw in {"true", "1"}


def get_ev(key: str, default: str = "") -> str:
    value = os.getenv(key=key, default=default)
    if value.strip() == "":
        return default
    return value


# --------------------------------------------------------------------
# Deepgram Flux TTS Voice
# --------------------------------------------------------------------

DEEPGRAM_TTS_DEFAULT_VOICE = "flux-alexis-en"
DEEPGRAM_TTS_DEFAULT_SPANISH_VOICE = "flux-carmen-es"


def get_deepgram_tts_voice() -> str:
    """Return the configured English Deepgram Flux TTS voice."""
    return get_ev("DEEPGRAM_TTS_VOICE", DEEPGRAM_TTS_DEFAULT_VOICE).strip()


def get_deepgram_spanish_tts_voice() -> str:
    """Return the configured Spanish Deepgram Flux TTS voice."""
    return get_ev("DEEPGRAM_TTS_VOICE_ES", DEEPGRAM_TTS_DEFAULT_SPANISH_VOICE).strip()


# --------------------------------------------------------------------
# AWS Bedrock Mantle
# --------------------------------------------------------------------

DEFAULT_BEDROCK_REGION = "us-east-2"
DEFAULT_BEDROCK_PROJECT_ID = "default"


def is_bedrock_mantle_url(base_url: str) -> bool:
    """Return True if ``base_url`` targets an AWS Bedrock Mantle host."""
    hostname = urlsplit(base_url).hostname or ""
    return hostname.startswith("bedrock-mantle.")


def get_bedrock_region() -> str:
    """Return the configured AWS region for Bedrock Mantle."""
    return (
        get_ev("AWS_REGION").strip()
        or get_ev("AWS_DEFAULT_REGION").strip()
        or DEFAULT_BEDROCK_REGION
    )


def get_bedrock_mantle_base_url(
    *,
    env_var: str = "BEDROCK_MANTLE_BASE_URL",
    path: str = "/openai/v1",
) -> str:
    """Return an explicit Mantle base URL or construct the regional endpoint."""
    explicit = get_ev(env_var).strip()
    if explicit:
        return explicit
    normalized_path = "/" + path.lstrip("/")
    return f"https://bedrock-mantle.{get_bedrock_region()}.api.aws{normalized_path}"


def get_bedrock_project_id() -> str:
    """Return the configured Bedrock Mantle project ID."""
    return get_ev("BEDROCK_PROJECT_ID").strip() or DEFAULT_BEDROCK_PROJECT_ID

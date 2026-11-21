from pathlib import Path
from typing import Any

import yaml

from intake_bot.utils.globals import DATA_DIR


class NodePrompts:
    """Loader for fixed spoken infrastructure prompts."""

    def __init__(self) -> None:
        path = Path(DATA_DIR) / "node_prompts.yml"
        with path.open(encoding="utf-8") as handle:
            self.prompts: dict[str, Any] = yaml.safe_load(handle) or {}

    def get_spoken_prompt(
        self,
        key: str,
        language: str | None = None,
        **kwargs: Any,
    ) -> str:
        spoken_prompts = self.prompts.get("spoken_prompts", {})
        if key not in spoken_prompts:
            raise KeyError(f"""Spoken prompt '{key}' not found.""")

        prompt = spoken_prompts[key]
        if isinstance(prompt, str):
            template = prompt
        elif isinstance(prompt, dict):
            normalized_language = (
                "spanish"
                if (language or "").strip().lower() == "spanish"
                else "english"
            )
            if normalized_language not in prompt:
                raise KeyError(
                    f"""Spoken prompt '{key}' does not define language '{normalized_language}'."""
                )
            template = prompt[normalized_language]
        else:
            raise TypeError(
                f"""Spoken prompt '{key}' must be a string or mapping, got {type(prompt).__name__}."""
            )

        return template.format(**kwargs) if kwargs else template

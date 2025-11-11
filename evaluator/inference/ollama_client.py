import json
from typing import Any, Dict, Tuple

import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


class OllamaClient:
    """
    Thin wrapper around Ollama /api/generate (non-streaming).
    """

    def __init__(self, base_url: str, default_options: Dict[str, Any] | None = None):
        self.base_url = base_url.rstrip("/")
        self.default_options = default_options or {}

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type((requests.Timeout, requests.ConnectionError)),
    )
    def generate(
        self,
        model: str,
        prompt: str,
        timeout_s: int = 60,
        options_override: Dict[str, Any] | None = None,
    ) -> Tuple[str, Dict[str, Any]]:
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "options": {**self.default_options, **(options_override or {})},
            "stream": False,
        }
        resp = requests.post(url, data=json.dumps(payload), timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response", "")
        return text, data
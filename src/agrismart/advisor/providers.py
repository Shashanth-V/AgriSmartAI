"""Language model back-ends. Each one is tried only if it is configured, and every call has a timeout."""
from __future__ import annotations

import json
import urllib.request
from typing import Protocol

from agrismart.advisor.prompts import SYSTEM_PROMPT
from agrismart.config import Settings


class Provider(Protocol):
    name: str

    def ask(self, prompt: str) -> str: ...


class ClaudeProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.name = "Claude"

    def ask(self, prompt: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key,
                                     timeout=self.settings.llm_timeout_s, max_retries=1)
        msg = client.messages.create(
            model=self.settings.claude_model,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


class GeminiProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.name = "Gemini"

    def ask(self, prompt: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key,
                              http_options=types.HttpOptions(timeout=self.settings.llm_timeout_s * 1000))
        response = client.models.generate_content(
            model=self.settings.gemini_model, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        )
        return response.text or ""


class OllamaProvider:
    """Local model served by Ollama (https://ollama.com) over its HTTP API."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.name = f"Ollama ({settings.ollama_model})"

    def ask(self, prompt: str) -> str:
        body = json.dumps({
            "model": self.settings.ollama_model,
            "stream": False,
            "think": False,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(f"{self.settings.ollama_host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        # Local models can take a while to load into memory on the first request.
        with urllib.request.urlopen(req, timeout=self.settings.llm_timeout_s * 4) as r:
            return json.load(r)["message"]["content"]


def configured_providers(settings: Settings) -> list[Provider]:
    """Providers in priority order, only those the user has set up."""
    providers: list[Provider] = []
    if settings.anthropic_api_key:
        providers.append(ClaudeProvider(settings))
    if settings.gemini_api_key:
        providers.append(GeminiProvider(settings))
    if settings.ollama_model:
        providers.append(OllamaProvider(settings))
    return providers

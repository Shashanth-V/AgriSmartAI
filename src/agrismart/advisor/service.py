"""The advisor: try each configured language model in turn, fall back to template advice. Never raises."""
from __future__ import annotations

from dataclasses import dataclass

from agrismart.advisor import prompts, templates
from agrismart.advisor.providers import Provider, configured_providers
from agrismart.config import Settings, get_settings
from agrismart.logging_setup import get_logger

log = get_logger(__name__)
TEMPLATE_SOURCE = "Template"


@dataclass(frozen=True)
class Advice:
    text: str
    source: str     # "Claude", "Gemini", "Ollama (model)" or "Template"


class Advisor:
    def __init__(self, settings: Settings | None = None, providers: list[Provider] | None = None):
        self.settings = settings or get_settings()
        self.providers = providers if providers is not None else configured_providers(self.settings)

    @property
    def source_names(self) -> list[str]:
        return [p.name for p in self.providers]

    def _ask_llm(self, prompt: str) -> Advice | None:
        for provider in self.providers:
            try:
                text = (provider.ask(prompt) or "").strip()
            except Exception as e:  # bad key, no network, timeout, model not pulled...
                log.warning("%s failed (%s: %s); trying the next option", provider.name, type(e).__name__, e)
                continue
            if text:
                return Advice(text, provider.name)
            log.warning("%s returned an empty answer; trying the next option", provider.name)
        return None

    def crop(self, crops: list[tuple[str, float]], inputs: dict[str, float]) -> Advice:
        try:
            advice = self._ask_llm(prompts.crop_prompt(crops, inputs))
        except Exception:
            log.exception("Unexpected advisor error")
            advice = None
        return advice or Advice(templates.crop_advice(crops, inputs), TEMPLATE_SOURCE)

    def disease(self, disease: str, confidence: float) -> Advice:
        try:
            advice = self._ask_llm(prompts.disease_prompt(disease, confidence))
        except Exception:
            log.exception("Unexpected advisor error")
            advice = None
        return advice or Advice(templates.disease_advice(disease, confidence), TEMPLATE_SOURCE)

    def field(self, summary: dict) -> Advice:
        try:
            advice = self._ask_llm(prompts.field_prompt(summary))
        except Exception:
            log.exception("Unexpected advisor error")
            advice = None
        return advice or Advice(templates.field_advice(summary), TEMPLATE_SOURCE)

"""Graph extraction, the only place an LLM is used. Server or in-process."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from .triples import Triple, parse_triples

QUESTION = "question"
DOCUMENT = "document"
THINK = "think"

SYSTEM_PROMPTS: Dict[str, str] = {
    DOCUMENT: (
        "You are a knowledge graph extraction expert. "
        "Extract all factual triples from the given document. "
        "Output one triple per line using the format: subject [SEP] relation [SEP] object"
    ),
    QUESTION: (
        "You are a knowledge graph extraction expert. "
        "Given a multi-hop question, extract the reasoning triples that represent "
        "the relationships needed to answer it. "
        "Do not output generic entity definition/type triples such as "
        "(ENT1) [SEP] is [SEP] a person, location, country, or entity. "
        "Use placeholders only inside relation triples that are necessary for "
        "solving the question. "
        "Output one triple per line using the format: subject [SEP] relation [SEP] object"
    ),
    THINK: (
        "You are a knowledge graph extraction expert. "
        "Given a reasoning step from a chain-of-thought, extract the factual triples "
        "it asserts. "
        "Output one triple per line using the format: subject [SEP] relation [SEP] object"
    ),
}

USER_PREFIX: Dict[str, str] = {
    QUESTION: "Question: ",
    DOCUMENT: "Document: ",
    THINK: "Reasoning step: ",
}

_CODE_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*$|^\s*```\s*$")


def parse_output(text: str) -> List[Triple]:
    """Turn raw generation into triples, dropping fences and prose."""
    lines = [ln.strip() for ln in (text or "").splitlines()]
    lines = [ln for ln in lines if ln and not _CODE_FENCE.match(ln)]
    return parse_triples(lines)


@dataclass
class ExtractorConfig:
    """Model id (or served LoRA adapter name) per extraction task."""

    question: str
    document: str
    think: str
    max_new_tokens: int = 512
    temperature: float = 0.0

    def model_for(self, task: str) -> str:
        if task == QUESTION:
            return self.question
        if task == DOCUMENT:
            return self.document
        if task == THINK:
            return self.think
        raise ValueError(f"unknown extraction task: {task}")


class BaseExtractor:
    def __init__(self, config: ExtractorConfig) -> None:
        self.config = config

    def _generate(self, task: str, text: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    # -- public API -------------------------------------------------------
    def extract(self, task: str, text: str) -> List[Triple]:
        if not (text or "").strip():
            return []
        return parse_output(self._generate(task, text))

    def question_graph(self, question: str) -> List[Triple]:
        return self.extract(QUESTION, question)

    def document_graph(self, document: str) -> List[Triple]:
        return self.extract(DOCUMENT, document)

    def think_graph(self, step: str) -> List[Triple]:
        """The triples this reasoning step asserts."""
        return self.extract(THINK, step)


class OpenAIExtractor(BaseExtractor):
    """Any OpenAI-compatible ``/chat/completions`` endpoint (e.g. vLLM)."""

    def __init__(
        self,
        config: ExtractorConfig,
        base_url: str,
        api_key: str = "EMPTY",
        timeout: int = 120,
        retries: int = 3,
    ) -> None:
        super().__init__(config)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = int(timeout)
        self.retries = max(1, int(retries))

    def _generate(self, task: str, text: str) -> str:
        payload = {
            "model": self.config.model_for(task),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPTS[task]},
                {"role": "user", "content": USER_PREFIX[task] + text},
            ],
            "max_tokens": self.config.max_new_tokens,
            "temperature": self.config.temperature,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        last: Optional[Exception] = None
        for _ in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.load(response)
                return body["choices"][0]["message"]["content"]
            except (urllib.error.URLError, KeyError, TimeoutError, json.JSONDecodeError) as exc:
                last = exc
        raise RuntimeError(f"extraction request failed: {last}")

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", timeout=10) as response:
                return '"data"' in response.read().decode()
        except Exception:
            return False


class LocalExtractor(BaseExtractor):
    """transformers in-process, with one optional PEFT adapter per task."""

    def __init__(
        self,
        config: ExtractorConfig,
        base_model: str,
        device: str = "auto",
        dtype: str = "bfloat16",
    ) -> None:
        super().__init__(config)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=getattr(torch, dtype),
            device_map=device,
        )
        self.model.eval()
        self._adapters: set[str] = set()
        for task in (QUESTION, DOCUMENT, THINK):
            name = config.model_for(task)
            if name and name != base_model:
                self._load_adapter(task, name)

    def _load_adapter(self, task: str, name: str) -> None:
        from peft import PeftModel

        if isinstance(self.model, PeftModel):
            self.model.load_adapter(name, adapter_name=task)
        else:
            self.model = PeftModel.from_pretrained(self.model, name, adapter_name=task)
        self._adapters.add(task)

    def _generate(self, task: str, text: str) -> str:
        import torch

        adapter = task
        if adapter in self._adapters:
            self.model.set_adapter(adapter)
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPTS[task]},
                {"role": "user", "content": USER_PREFIX[task] + text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0,
                temperature=self.config.temperature or None,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )


def build_extractor(settings: dict) -> BaseExtractor:
    """Construct an extractor from a config dict (see ``configs/default.yaml``).

    The openai backend asks the server for ``*_model`` (the names it was
    started with); the local backend loads ``*_adapter`` as PEFT adapters,
    falling back to ``*_model`` when no adapter is given.
    """
    backend = str(settings.get("backend", "openai")).lower()
    if backend not in ("openai", "local"):
        raise ValueError(f"unknown extractor backend: {backend}")
    local = backend == "local"

    def name_for(task: str) -> str:
        """Adapter id for the local backend, served model name otherwise."""
        if local and settings.get(f"{task}_adapter"):
            return str(settings[f"{task}_adapter"])
        return str(settings[f"{task}_model"])

    config = ExtractorConfig(
        question=name_for("question"),
        document=name_for("document"),
        think=name_for("think"),
        max_new_tokens=int(settings.get("max_new_tokens", 512)),
        temperature=float(settings.get("temperature", 0.0)),
    )
    if local:
        return LocalExtractor(
            config,
            base_model=settings["base_model"],
            device=settings.get("device", "auto"),
            dtype=settings.get("dtype", "bfloat16"),
        )
    return OpenAIExtractor(
        config,
        base_url=settings["base_url"],
        api_key=settings.get("api_key", "EMPTY"),
        timeout=int(settings.get("timeout", 120)),
    )

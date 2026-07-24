"""
Model interfaces for mini-swe-rag.

Primary: NVIDIA AI Endpoints (ChatNVIDIA / minimaxai/minimax-m3)
Also supported:
  - Azure OpenAI
  - Any OpenAI-compatible endpoint
  - Offline MockModel
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any


class BaseModel(ABC):
    @abstractmethod
    def complete(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Return the assistant's content string."""
        ...

    def complete_with_meta(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        """
        Optional richer interface that can also return reasoning / metadata.
        Default implementation just wraps .complete().
        """
        content = self.complete(messages, **kwargs)
        return {"content": content, "reasoning": None, "raw": None}


# ---------------------------------------------------------------------------
# Offline mock (always available)
# ---------------------------------------------------------------------------

class MockModel(BaseModel):
    """
    Deterministic mock for offline demos / CI.
    Keeps a simple step counter so multi-step scripts work.
    """

    def __init__(self):
        self.step = 0

    def complete(self, messages: List[Dict[str, str]], **kwargs) -> str:
        self.step += 1
        full = " ".join(m["content"] for m in messages).lower()

        if self.step == 1 and ("list" in full or "ls" in full or "create" in full or "hello" in full):
            return (
                "First I will list the files in the current directory.\n\n"
                "```bash\nls -la\n```"
            )
        if self.step == 2:
            return (
                "Now I will create the hello.py file.\n\n"
                "```bash\necho 'print(\"Hello from mini-swe-rag!\")' > hello.py\n```"
            )
        if self.step == 3:
            return (
                "Running the newly created file.\n\n"
                "```bash\npython hello.py\n```"
            )
        if self.step >= 4:
            return (
                "The task is complete – hello.py was created and executed successfully.\n\n"
                "```bash\necho SUBMIT\n```"
            )

        lower = messages[-1]["content"].lower() if messages else ""
        if "list files" in lower or "ls" in lower:
            return "I will list the current directory.\n\n```bash\nls -la\n```"
        if "create" in lower and "file" in lower:
            return "Creating a simple hello world file.\n\n```bash\necho 'print(\"Hello from mini-swe-rag\")' > hello.py\n```"
        if "run" in lower and ("python" in lower or "hello" in lower):
            return "Running the Python file.\n\n```bash\npython hello.py\n```"

        return (
            "I will inspect the current working directory.\n\n"
            "```bash\npwd && ls -la\n```"
        )


# ---------------------------------------------------------------------------
# Primary: NVIDIA AI Endpoints (langchain_nvidia_ai_endpoints)
# ---------------------------------------------------------------------------

class NVIDIAChatModel(BaseModel):
    """
    Wrapper around langchain_nvidia_ai_endpoints.ChatNVIDIA.

    Default model: mistralai/mistral-medium-3.5-128b
    API key is read from NVIDIA_API_KEY or NVAPI_KEY environment variable.
    Never hard-code API keys in source.
    """

    def __init__(
        self,
        model: str = "mistralai/mistral-medium-3.5-128b",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 16384,
        timeout: int = 300,
        max_retries: int = 2,
    ):
        try:
            from langchain_nvidia_ai_endpoints import ChatNVIDIA
        except ImportError as e:
            raise ImportError(
                "langchain_nvidia_ai_endpoints is required for NVIDIAChatModel.\n"
                "Install with:  pip install langchain-nvidia-ai-endpoints"
            ) from e

        self.api_key = (
            api_key
            or os.getenv("NVIDIA_API_KEY")
            or os.getenv("NVAPI_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "NVIDIA API key not found. Set NVIDIA_API_KEY (or NVAPI_KEY) "
                "environment variable or pass api_key=..."
            )

        self.timeout = int(os.getenv("NVIDIA_TIMEOUT", timeout))
        self.max_retries = max_retries
        self.model_name = model

        # Some versions of the package use max_tokens, others max_completion_tokens.
        # We try the modern name first.
        try:
            self.client = ChatNVIDIA(
                model=model,
                api_key=self.api_key,
                temperature=temperature,
                top_p=top_p,
                max_completion_tokens=max_tokens,
                timeout=self.timeout,
            )
        except TypeError:
            self.client = ChatNVIDIA(
                model=model,
                api_key=self.api_key,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                timeout=self.timeout,
            )

    def complete(self, messages: List[Dict[str, str]], **kwargs) -> str:
        result = self.complete_with_meta(messages, **kwargs)
        return result["content"]

    def complete_with_meta(self, messages: List[Dict[str, str]], **kwargs) -> Dict[str, Any]:
        import time
        last_err = None

        for attempt in range(1, self.max_retries + 2):  # e.g. 3 total tries
            try:
                response = self.client.invoke(messages)

                content = getattr(response, "content", None) or ""
                reasoning = None
                additional = getattr(response, "additional_kwargs", None) or {}
                if "reasoning_content" in additional:
                    reasoning = additional["reasoning_content"]

                return {
                    "content": content,
                    "reasoning": reasoning,
                    "raw": response,
                }
            except Exception as e:
                last_err = e
                err_name = type(e).__name__
                if "Timeout" in err_name or "timeout" in str(e).lower():
                    if attempt <= self.max_retries:
                        wait = 5 * attempt
                        print(f"[NVIDIA] Timeout (attempt {attempt}/{self.max_retries + 1}). "
                              f"Retrying in {wait}s ...")
                        time.sleep(wait)
                        continue
                # Non-timeout or final attempt → raise
                raise

        raise last_err  # type: ignore


# ---------------------------------------------------------------------------
# Azure OpenAI
# ---------------------------------------------------------------------------

class AzureOpenAIModel(BaseModel):
    """
    Azure OpenAI via the official openai package (AzureOpenAI client).

    Required environment variables (or constructor args):
      AZURE_OPENAI_API_KEY
      AZURE_OPENAI_ENDPOINT          e.g. https://YOUR_RESOURCE.openai.azure.com/
      AZURE_OPENAI_DEPLOYMENT        the deployment name
      AZURE_OPENAI_API_VERSION       e.g. 2024-12-01-preview (optional)
    """

    def __init__(
        self,
        deployment: Optional[str] = None,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_version: str = "2024-12-01-preview",
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ):
        try:
            from openai import AzureOpenAI
        except ImportError as e:
            raise ImportError(
                "The openai package is required for AzureOpenAIModel.\n"
                "Install with:  pip install openai"
            ) from e

        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
        self.endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        self.deployment = deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION", api_version)
        self.temperature = temperature
        self.max_tokens = max_tokens

        if not all([self.api_key, self.endpoint, self.deployment]):
            raise ValueError(
                "Azure OpenAI requires AZURE_OPENAI_API_KEY, "
                "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_DEPLOYMENT "
                "(or pass them as constructor arguments)."
            )

        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint,
        )

    def complete(self, messages: List[Dict[str, str]], **kwargs) -> str:
        resp = self.client.chat.completions.create(
            model=self.deployment,          # deployment name
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
        )
        return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Generic OpenAI-compatible (OpenAI, OpenRouter, vLLM, etc.)
# ---------------------------------------------------------------------------

class OpenAICompatibleModel(BaseModel):
    """Works with any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ):
        import requests  # already a dependency

        self.model_name = model_name
        self.api_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
        )
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._requests = requests

        if not self.api_key:
            raise ValueError(
                "No API key found. Set OPENAI_API_KEY / OPENROUTER_API_KEY "
                "or pass api_key=..."
            )

    def complete(self, messages: List[Dict[str, str]], **kwargs) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter" in self.base_url:
            headers["HTTP-Referer"] = "https://github.com/mini-swe-rag"
            headers["X-Title"] = "mini-swe-rag"

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }

        resp = self._requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

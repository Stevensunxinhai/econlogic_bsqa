#!/usr/bin/env python3
"""
Fast, thread-safe OpenAI-compatible HTTP/1.1 client supporting:
  1. Native OpenAI API (`OPENAI_API_KEY` + `OPENAI_BASE_URL` from OS environment)
  2. Native Alibaba Qwen DashScope API (`QWENCLOUD_TOKEN_PLAN_API_KEY` + `QWEN_BASE_URL` from OS environment)
  3. Native DeepSeek API (`OPENAI_API_KEY` + `OPENAI_BASE_URL=https://api.deepseek.com` from `.env`)
  4. Vercel AI Gateway (`AI_GATEWAY_API_KEY` from `.env.local`) for Gemini, Llama, GLM, Verifiers & JEV.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parent.parent
RETRY_AFTER_RE = re.compile(r"Retry after\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)


@dataclass
class _Msg:
    content: str
    reasoning_content: str | None = None


@dataclass
class _Choice:
    message: _Msg
    finish_reason: str | None = None


@dataclass
class _Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass
class _ChatResp:
    model: str
    choices: list[_Choice]
    usage: _Usage


class _CompletionsEndpoint:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = 90.0,
        use_proxy: bool = True,
        provider_kind: str = "generic",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.provider_kind = provider_kind
        if use_proxy:
            reg_fn = getattr(urllib.request, "getproxies_registry", urllib.request.getproxies)
            proxies = reg_fn() or {}
            if os.environ.get("HTTPS_PROXY"):
                proxies["https"] = os.environ["HTTPS_PROXY"]
            if os.environ.get("HTTP_PROXY"):
                proxies["http"] = os.environ["HTTP_PROXY"]
            self._proxies = {k: v for k, v in proxies.items() if k in {"http", "https"} and v}
        else:
            self._proxies = {}
        self._use_proxy = use_proxy

    def create(self, **kwargs: Any) -> _ChatResp:
        timeout = float(kwargs.pop("timeout", self.timeout))
        max_429_retries = int(kwargs.pop("max_429_retries", 6))
        payload = dict(kwargs)
        model_lower = str(payload.get("model") or "").lower()

        # Provider-specific parameter normalization
        if self.provider_kind == "openai_native":
            if any(model_lower.startswith(p) for p in ("gpt-5", "gpt-6", "o1", "o3", "o4")):
                if "max_tokens" in payload:
                    mt = int(payload.pop("max_tokens"))
                    payload.setdefault("max_completion_tokens", max(mt, 2500))
                if (
                    model_lower in {"gpt-5", "gpt-5-mini", "gpt-5-nano"}
                    or model_lower.startswith("gpt-6")
                    or any(model_lower.startswith(p) for p in ("gpt-5-2025", "gpt-5-mini-", "gpt-5-nano-", "o1", "o3", "o4"))
                ):
                    payload.pop("temperature", None)
                    if model_lower.startswith(("gpt-5", "gpt-6")):
                        payload.setdefault("reasoning_effort", "low")
        elif self.provider_kind == "vercel_gateway":
            if model_lower.startswith("zai/glm-4"):
                payload.setdefault("reasoning_effort", "none")
        elif self.provider_kind == "qwen_native":
            # Normalize Bailian Token Plan aliases (e.g., kimi/kimi-k3.1-pro -> kimi-k3.1-pro)
            if model_lower.startswith("kimi/"):
                payload["model"] = str(payload["model"]).split("/", 1)[1]
                model_lower = str(payload["model"]).lower()
            elif model_lower.startswith("zhipu/"):
                payload["model"] = str(payload["model"]).split("/", 1)[1].lower()
                model_lower = str(payload["model"]).lower()

            if model_lower.startswith(("glm-5", "minimax")):
                payload["enable_thinking"] = True
            else:
                payload.setdefault("enable_thinking", False)

        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        raw = ""
        for attempt in range(max_429_retries + 1):
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "econlogic-bsqa-eval/2.1",
                },
                method="POST",
            )
            opener = (
                urllib.request.build_opener(urllib.request.ProxyHandler(self._proxies))
                if (self._use_proxy and self._proxies)
                else urllib.request.build_opener(urllib.request.ProxyHandler({}))
            )
            try:
                with opener.open(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8")
                break
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                if e.code == 429 and attempt < max_429_retries:
                    m = RETRY_AFTER_RE.search(err_body)
                    wait_s = float(m.group(1)) + random.uniform(1.0, 3.0) if m else (6.0 * (attempt + 1))
                    time.sleep(min(wait_s, 65.0))
                    continue
                if e.code in {500, 502, 503, 504} and attempt < max_429_retries:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"HTTP {e.code}: {err_body[:400]}") from e

        data = json.loads(raw)
        ch0 = (data.get("choices") or [{}])[0]
        msg_obj = ch0.get("message") or {}
        usage_obj = data.get("usage") or {}
        return _ChatResp(
            model=str(data.get("model") or payload.get("model") or ""),
            choices=[
                _Choice(
                    message=_Msg(
                        content=str(msg_obj.get("content") or ""),
                        reasoning_content=msg_obj.get("reasoning") or msg_obj.get("reasoning_content"),
                    ),
                    finish_reason=ch0.get("finish_reason"),
                )
            ],
            usage=_Usage(
                prompt_tokens=usage_obj.get("prompt_tokens"),
                completion_tokens=usage_obj.get("completion_tokens"),
                total_tokens=usage_obj.get("total_tokens"),
            ),
        )


class _ChatNamespace:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = 90.0,
        use_proxy: bool = True,
        provider_kind: str = "generic",
    ) -> None:
        self.completions = _CompletionsEndpoint(
            api_key, base_url, timeout=timeout, use_proxy=use_proxy, provider_kind=provider_kind
        )


class FastOpenAIClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float = 90.0,
        use_proxy: bool = True,
        provider_kind: str = "generic",
    ) -> None:
        self.chat = _ChatNamespace(
            api_key, base_url, timeout=timeout, use_proxy=use_proxy, provider_kind=provider_kind
        )


def build_gateway_client(timeout: float = 90.0) -> FastOpenAIClient:
    env_local = dotenv_values(REPO_ROOT / ".env.local")
    api_key = env_local.get("AI_GATEWAY_API_KEY") or os.environ.get("AI_GATEWAY_API_KEY")
    base_url = (
        env_local.get("AI_GATEWAY_BASE_URL")
        or os.environ.get("AI_GATEWAY_BASE_URL")
        or "https://ai-gateway.vercel.sh/v1"
    )
    if not api_key:
        raise RuntimeError("Missing AI_GATEWAY_API_KEY in .env.local or environment.")
    return FastOpenAIClient(
        api_key=api_key, base_url=base_url, timeout=timeout, use_proxy=True, provider_kind="vercel_gateway"
    )


def build_openai_native_client(timeout: float = 120.0) -> FastOpenAIClient:
    """Reads native OpenAI key & base_url strictly from OS environment (before .env DeepSeek override)."""
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    if not api_key or "deepseek" in base_url.lower():
        raise RuntimeError("Missing native OPENAI_API_KEY / OPENAI_BASE_URL in OS environment.")
    return FastOpenAIClient(
        api_key=api_key, base_url=base_url, timeout=timeout, use_proxy=True, provider_kind="openai_native"
    )


def build_qwen_native_client(timeout: float = 120.0) -> FastOpenAIClient:
    """Reads native Alibaba DashScope Qwen key & base_url from OS environment."""
    api_key = (
        os.environ.get("QWENCLOUD_TOKEN_PLAN_API_KEY")
        or os.environ.get("QWEN_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or ""
    )
    base_url = os.environ.get("QWEN_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    if not api_key:
        raise RuntimeError("Missing QWENCLOUD_TOKEN_PLAN_API_KEY in OS environment.")
    return FastOpenAIClient(
        api_key=api_key, base_url=base_url, timeout=timeout, use_proxy=False, provider_kind="qwen_native"
    )


def build_deepseek_native_client(timeout: float = 160.0) -> FastOpenAIClient:
    """Reads native DeepSeek key & base_url from .env (or DEEPSEEK_API_KEY if set)."""
    env_main = dotenv_values(REPO_ROOT / ".env")
    api_key = os.environ.get("DEEPSEEK_API_KEY") or env_main.get("OPENAI_API_KEY") or ""
    base_url = os.environ.get("DEEPSEEK_BASE_URL") or env_main.get("OPENAI_BASE_URL") or "https://api.deepseek.com"
    if not api_key:
        raise RuntimeError("Missing DeepSeek API key in .env.")
    return FastOpenAIClient(
        api_key=api_key, base_url=base_url, timeout=timeout, use_proxy=False, provider_kind="deepseek_native"
    )


def build_direct_client(timeout: float = 150.0) -> FastOpenAIClient | None:
    """Backward-compatible alias for DeepSeek native client."""
    try:
        return build_deepseek_native_client(timeout=timeout)
    except Exception:
        return None

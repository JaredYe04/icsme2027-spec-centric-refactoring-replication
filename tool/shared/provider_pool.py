"""Unified 6-account llm-gateway LLM pool with round-robin routing and telemetry."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_ENDPOINT = "https://llm-gateway.example/open/api/anthropic/v1/messages"
OPENAI_FALLBACK_ENDPOINT = "https://llm-gateway.example/open/api/v1/chat/completions"
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}
AUTH_HTTP_CODES = {401, 402}

CANONICAL_MODELS = {
    "deepseek": {
        "api_model": "deepseek-v4.1-flash",
        "display_name": "DeepSeek V4.1 Flash",
    },
    "qwen": {
        "api_model": "qwen-3.8-flash-next",
        "display_name": "Qwen 3.8 Flash Next",
    },
}

ALIAS_TO_API_MODEL = {
    "deepseek": "deepseek-v4.1-flash",
    "deepseek-v4.1-flash": "deepseek-v4.1-flash",
    "DeepSeek V4.1 Flash": "deepseek-v4.1-flash",
    "qwen": "qwen-3.8-flash-next",
    "qwen-3.8-flash-next": "qwen-3.8-flash-next",
    "Qwen 3.8 Flash Next": "qwen-3.8-flash-next",
}

API_MODEL_TO_DISPLAY = {
    "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "qwen-3.8-flash-next": "Qwen 3.8 Flash Next",
}


class PoolError(RuntimeError):
    """Raised when no healthy account remains or request permanently fails."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class PoolResponse:
    text: str
    model: str
    display_name: str
    account_slot: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    retries: int


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_env_keys(env_path: Path | None = None) -> dict[str, str]:
    """Load distinct llm-gateway keys from .env.keys and environment variables."""
    target = env_path or (_repo_root() / ".env.keys")
    raw: dict[str, str] = {}
    if target.is_file():
        for line in target.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and (k.startswith("PROVIDER_API_KEY_") or k.startswith("REFACTORSEAL_KEY_")):
                raw[k] = v
    for k, v in os.environ.items():
        if (k.startswith("PROVIDER_API_KEY_") or k.startswith("REFACTORSEAL_KEY_")) and v.strip():
            raw.setdefault(k, v.strip())

    # Deduplicate by token value while keeping deterministic slot ordering
    ordered_accounts: dict[str, str] = {}
    seen_tokens: set[str] = set()
    for k, v in raw.items():
        if v in seen_tokens:
            continue
        seen_tokens.add(v)
        slot = k.replace("PROVIDER_API_KEY_", "").replace("REFACTORSEAL_KEY_", "").lower()
        ordered_accounts[slot] = v
    return ordered_accounts


class UnifiedProviderPool:
    """Thread-safe round-robin API pool across all configured llm-gateway accounts."""

    def __init__(
        self,
        accounts: dict[str, str] | None = None,
        endpoint: str = DEFAULT_ENDPOINT,
        wire: str = "anthropic",
        per_account_total: int = 8,
        per_model_limits: dict[str, int] | None = None,
        timeout_s: float = 360.0,
        max_retries: int = 24,
    ):
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme != "https" and parsed.hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("Endpoint must be HTTPS or localhost.")
        if wire not in ("anthropic", "openai-chat"):
            raise ValueError("wire must be 'anthropic' or 'openai-chat'")

        self.accounts = accounts if accounts is not None else load_env_keys()
        if not self.accounts:
            raise PoolError("No llm-gateway keys found in .env.keys or environment.")
        if parsed.hostname == "llm-gateway.example":
            self._prefilter_zero_quota_slots()

        self.endpoint = endpoint
        self.wire = wire
        self.per_account_total = per_account_total
        self.per_model_limits = per_model_limits or {"deepseek-v4.1-flash": 2, "qwen-3.8-flash-next": 4}
        self.timeout_s = timeout_s
        self.max_retries = max_retries

        self.slots = list(self.accounts.keys())
        self._rr_index = 0
        self._cond = threading.Condition()
        self._active_total: Counter[str] = Counter()
        self._active_model: Counter[tuple[str, str]] = Counter()
        self._disabled: set[tuple[str, str | None]] = set()
        self._transient_failures: Counter[tuple[str, str]] = Counter()
        self._cooldown_until: dict[tuple[str, str], float] = {}
        self._telemetry_lock = threading.Lock()
        self.stats: dict[str, Any] = {
            "requests": 0,
            "retries": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "by_slot": Counter(),
        }

    @staticmethod
    def resolve_model(model_name: str) -> str:
        if model_name in ALIAS_TO_API_MODEL:
            return ALIAS_TO_API_MODEL[model_name]
        raise ValueError(f"Unsupported model: {model_name}")

    def _prefilter_zero_quota_slots(self) -> None:
        """Query llm-gateway /quota once at startup and skip keys with 0 remaining credits."""
        active: dict[str, str] = {}
        checked_any = False
        for slot, token in self.accounts.items():
            try:
                req = urllib.request.Request(
                    "https://llm-gateway.example/open/api/v1/quota",
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    data = json.load(resp)
                checked_any = True
                rem = 0.0
                for win in data.get("windows") or ():
                    rem += float(win.get("remaining") or 0.0)
                for pack in data.get("resource_packs") or ():
                    rem += float(pack.get("remaining_credits") or 0.0)
                if rem > 1.0:
                    active[slot] = token
            except Exception:
                active[slot] = token
        if checked_any and active:
            self.accounts = active

    def _acquire_slot(self, api_model: str, prefer_different_from: str | None = None) -> str:
        limit = self.per_model_limits.get(api_model, 3)
        with self._cond:
            while True:
                eligible = [
                    slot
                    for slot in self.slots
                    if (slot, None) not in self._disabled and (slot, api_model) not in self._disabled
                ]
                if not eligible:
                    raise PoolError(f"All llm-gateway accounts disabled for model {api_model}.")

                n = len(self.slots)
                ordered = [self.slots[(self._rr_index + offset) % n] for offset in range(n)]
                now = time.monotonic()
                candidates = [
                    s for s in ordered if s in eligible and now >= self._cooldown_until.get((s, api_model), 0.0)
                ]
                if not candidates:
                    # Wait briefly until an account finishes or cooldown expires
                    self._cond.wait(timeout=0.5)
                    continue
                if prefer_different_from and len(candidates) > 1:
                    candidates = [s for s in candidates if s != prefer_different_from] + [
                        s for s in candidates if s == prefer_different_from
                    ]

                for slot in candidates:
                    if self._active_total[slot] < self.per_account_total and self._active_model[slot, api_model] < limit:
                        self._active_total[slot] += 1
                        self._active_model[slot, api_model] += 1
                        self._rr_index = (self.slots.index(slot) + 1) % n
                        return slot
                self._cond.wait(timeout=0.5)

    def _release_slot(self, slot: str, api_model: str) -> None:
        with self._cond:
            self._active_total[slot] = max(0, self._active_total[slot] - 1)
            self._active_model[slot, api_model] = max(0, self._active_model[slot, api_model] - 1)
            self._cond.notify_all()

    def _post_once(
        self,
        slot: str,
        api_model: str,
        prompt: str,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        token = self.accounts[slot]
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }
        if self.wire == "anthropic":
            headers.update({"x-api-key": token, "anthropic-version": "2023-06-01"})
            payload: dict[str, Any] = {
                "model": api_model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                payload["system"] = system
        else:
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            payload = {
                "model": api_model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": messages,
            }

        req = urllib.request.Request(
            self.endpoint,
            headers=headers,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
        )
        opener = urllib.request.build_opener(_NoRedirect())
        with opener.open(req, timeout=self.timeout_s) as resp:
            data = json.load(resp)

        if self.wire == "anthropic":
            text = "".join(
                blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text"
            )
            usage = data.get("usage", {})
            pt = int(usage.get("input_tokens", 0) or 0)
            ct = int(usage.get("output_tokens", 0) or 0)
            return text, pt, ct

        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        return choice, pt, ct

    def ask(
        self,
        model: str,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 6500,
    ) -> PoolResponse:
        api_model = self.resolve_model(model)
        display_name = API_MODEL_TO_DISPLAY.get(api_model, api_model)
        last_slot: str | None = None
        last_err: Exception | None = None
        overall_start = time.monotonic()

        for attempt in range(self.max_retries):
            slot = self._acquire_slot(api_model, prefer_different_from=last_slot)
            last_slot = slot
            backoff = 0.0
            try:
                text, pt, ct = self._post_once(slot, api_model, prompt, system, temperature, max_tokens)
                elapsed = round(time.monotonic() - overall_start, 3)
                with self._cond:
                    self._transient_failures[slot, api_model] = 0
                    self._cooldown_until.pop((slot, api_model), None)
                with self._telemetry_lock:
                    self.stats["requests"] += 1
                    self.stats["retries"] += attempt
                    self.stats["prompt_tokens"] += pt
                    self.stats["completion_tokens"] += ct
                    self.stats["by_slot"][slot] += 1
                return PoolResponse(
                    text=text,
                    model=api_model,
                    display_name=display_name,
                    account_slot=slot,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_s=elapsed,
                    retries=attempt,
                )
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code in AUTH_HTTP_CODES:
                    with self._cond:
                        self._disabled.add((slot, None))
                elif err.code == 403:
                    with self._cond:
                        self._transient_failures[slot, api_model] += 1
                        if self._transient_failures[slot, api_model] >= 3:
                            self._disabled.add((slot, None))
                        else:
                            self._cooldown_until[slot, api_model] = time.monotonic() + 15.0
                    backoff = min(20.0, 2.0 * (attempt + 1)) + random.uniform(0.2, 1.5)
                elif err.code in TRANSIENT_HTTP_CODES:
                    with self._cond:
                        self._transient_failures[slot, api_model] += 1
                        cool_s = min(30.0, 2.0 * self._transient_failures[slot, api_model])
                        self._cooldown_until[slot, api_model] = time.monotonic() + cool_s
                    backoff = min(20.0, 1.5 * (attempt + 1)) + random.uniform(0.2, 1.5)
                else:
                    raise PoolError(f"HTTP {err.code} from {slot}/{api_model}: {err.reason}") from err
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
                TimeoutError,
                json.JSONDecodeError,
                KeyError,
            ) as err:
                last_err = err
                backoff = min(15.0, 1.0 * (attempt + 1)) + random.uniform(0.1, 0.8)
            finally:
                self._release_slot(slot, api_model)
            if backoff > 0.0:
                time.sleep(backoff)

        raise PoolError(f"Exhausted {self.max_retries} retries for {api_model}: {last_err}")

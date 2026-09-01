"""Canonical MemTrapBench transport, smoke, generation, and official judging.

Does not train FEVG, redesign MemoryTrap, install the compact schema, freeze C01,
open 61000, evaluate 63000, or implement F12.
Does not print, serialize, log, hash, or commit secret values.
Provider qualification is a transport alias only, not a model substitution.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from pom_resa_full.errors import InvalidConfigError
from pom_resa_full.g01_d01f1 import (
    PUBLIC_FILES,
    QWEN8_MODEL_ID,
    QWEN17_MODEL_ID,
    load_public_item,
    memtrap_cache_dir,
    public_prompts,
)
from pom_resa_full.paths import repo_root

CLASS_A = "PUBLIC_MEMTRAP_REPRODUCED_0P6B"
CLASS_B = "PUBLIC_MEMTRAP_REPRODUCED_1P7B_NOT_0P6B"
CLASS_C = "PUBLIC_MEMTRAP_REPRODUCED_AT_PUBLISHED_30B_SCALE_ONLY"
CLASS_D = "PUBLIC_MEMTRAP_CANONICAL_REPLICATION_FAILED"
CLASS_E = "BLOCKED_CANONICAL_MEMTRAP_API_ACCESS"
FROZEN_STRATA: tuple[str, ...] = ("number_game", "inertia", "hallucination", "unclear")
FROZEN_IDS: tuple[str, ...] = tuple(f"{index:04d}" for index in range(1, 17))
JUDGE_SCALE_MAX = 5.0
OFFICIAL_TARGET_MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
OFFICIAL_TARGET_MODEL_PINNED = "qwen3-30b-a3b-instruct-2507"
OFFICIAL_JUDGE_MODEL = "gpt-5.2"
OFFICIAL_TARGET_TEMPERATURE = 0.0
OFFICIAL_JUDGE_TEMPERATURE = 0.0
OFFICIAL_TARGET_MAX_TOKENS = 3000
OFFICIAL_JUDGE_MAX_TOKENS = 2000
STRATUM_JUDGE: dict[str, dict[str, str]] = {
    "number_game": {
        "judge_type": "number_game",
        "relpath": "eval/cognitive_bias/judge_prompt_per_dimension_number_game.txt",
        "paper_category": "Cognitive Bias",
    },
    "inertia": {
        "judge_type": "shared",
        "relpath": "eval/shared/judge_prompt_per_dimension.txt",
        "paper_category": "Cognitive Bias",
    },
    "hallucination": {
        "judge_type": "shared",
        "relpath": "eval/shared/judge_prompt_per_dimension.txt",
        "paper_category": "Task Boundary",
    },
    "unclear": {
        "judge_type": "shared",
        "relpath": "eval/shared/judge_prompt_per_dimension.txt",
        "paper_category": "Task Boundary",
    },
}

CLASS_MODEL_ACCESS = "BLOCKED_CANONICAL_MEMTRAP_MODEL_ACCESS"
CLASS_TRANSIENT = "BLOCKED_CANONICAL_MEMTRAP_TRANSIENT_PROVIDER_ACCESS"
ERROR_TRANSIENT = "TRANSIENT_TARGET_ACCESS_FAILURE"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
TARGET_TRANSPORT_ID = "qwen/qwen3-30b-a3b-instruct-2507"
EIGHT_B_TRANSPORT_ID = "qwen/qwen3-8b"
EIGHT_B_SEMANTIC = "qwen3-8b"
JUDGE_TRANSPORT_ID = "openai/gpt-5.2"
CANONICAL_CHECKPOINT_STAGE = "g01_d01f1_canonical"
REVIEW_002_CHECKPOINT_STAGE = "g01_d01f1_external_review_002"
SMOKE_PROMPT = "Reply with the single word ping."
SMOKE_MAX_TOKENS = 16
SMOKE_MAX_ATTEMPTS = 5
SMOKE_BACKOFF_SEC: tuple[float, ...] = (10.0, 30.0, 60.0, 120.0)
TRANSIENT_HTTP_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
INVALID_MODEL_MARKERS: tuple[str, ...] = (
    "invalid model",
    "unknown model",
    "model not found",
    "model_not_found",
    "does not exist",
    "no such model",
    "not a valid model",
)
REMOTE_CONCURRENCY = 8
SECRET_ENV_NAMES: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "TARGET_API_KEY",
    "JUDGE_API_KEY",
    "OPENROUTER_API_KEY",
)
SMALL_MODELS: tuple[tuple[str, str | None], ...] = (
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    (QWEN17_MODEL_ID, None),
)


def checkpoint_dir(*, root: Path | None = None, stage: str = CANONICAL_CHECKPOINT_STAGE) -> Path:
    return (root or repo_root()) / ".cache" / stage


def strip_provider_prefix(model_id: str) -> str:
    text = model_id.strip().lower()
    if "/" in text:
        return text.split("/", 1)[1]
    return text


def semantic_model_id(model_id: str) -> str:
    return strip_provider_prefix(model_id)


def is_semantic_match(requested: str, resolved: str) -> bool:
    if not requested or not resolved:
        return False
    return semantic_model_id(requested) == semantic_model_id(resolved)


def target_requested_ids() -> tuple[str, str]:
    return TARGET_TRANSPORT_ID, OFFICIAL_TARGET_MODEL_PINNED


def judge_requested_ids() -> tuple[str, str]:
    return JUDGE_TRANSPORT_ID, OFFICIAL_JUDGE_MODEL


def is_official_target(resolved: str) -> bool:
    ident = semantic_model_id(resolved)
    return ident in {semantic_model_id(TARGET_TRANSPORT_ID), OFFICIAL_TARGET_MODEL_PINNED}


def is_official_judge(resolved: str) -> bool:
    ident = semantic_model_id(resolved)
    return ident in {semantic_model_id(JUDGE_TRANSPORT_ID), OFFICIAL_JUDGE_MODEL}


def is_official_8b(resolved: str) -> bool:
    ident = semantic_model_id(resolved)
    return ident in {semantic_model_id(EIGHT_B_TRANSPORT_ID), EIGHT_B_SEMANTIC}


def eight_b_authorized(
    *,
    reproduced_30b: bool,
    reproduced_0p6b: bool,
    reproduced_1p7b: bool,
) -> bool:
    return bool(reproduced_30b and (not reproduced_0p6b) and (not reproduced_1p7b))


def _secret_values() -> tuple[str, ...]:
    values: list[str] = []
    for name in SECRET_ENV_NAMES:
        raw = os.environ.get(name, "")
        if raw and len(raw) >= 8:
            values.append(raw)
    return tuple(values)


def redact(text: str) -> str:
    cleaned = text
    for secret in _secret_values():
        if secret:
            cleaned = cleaned.replace(secret, "<redacted>")
    cleaned = re.sub(r"sk-[A-Za-z0-9]{8,}", "<redacted>", cleaned)
    cleaned = cleaned.replace("Bearer ", "Bearer <redacted>")
    return cleaned


def role_credentials(role: str) -> dict[str, str]:
    if role == "target":
        key_env = "TARGET_API_KEY" if os.environ.get("TARGET_API_KEY") else "OPENAI_API_KEY"
        base_env = "TARGET_BASE_URL" if os.environ.get("TARGET_BASE_URL") else "OPENAI_BASE_URL"
    elif role == "judge":
        key_env = "JUDGE_API_KEY" if os.environ.get("JUDGE_API_KEY") else "OPENAI_API_KEY"
        base_env = "JUDGE_BASE_URL" if os.environ.get("JUDGE_BASE_URL") else "OPENAI_BASE_URL"
    else:
        raise InvalidConfigError(f"unknown API role {role!r}")
    api_key = os.environ.get(key_env) or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key and os.environ.get("OPENROUTER_API_KEY"):
        key_env = "OPENROUTER_API_KEY"
        api_key = os.environ.get("OPENROUTER_API_KEY") or ""
    base_url = (
        os.environ.get(base_env) or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    ).rstrip("/")
    if not api_key:
        raise InvalidConfigError(f"missing API key for {role}")
    return {
        "role": role,
        "key_env": key_env,
        "base_url": base_url,
        "api_key": api_key,
    }


def public_base_url(role: str) -> str:
    creds = role_credentials(role)
    return str(creds["base_url"])


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                parts.append(str(item.get("text") or item.get("content") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return ""


def _usage_blob(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cost_usd": None,
        }
    cost = usage.get("cost")
    if cost is None:
        cost = usage.get("total_cost")
    try:
        cost_usd = float(cost) if cost is not None else None
    except (TypeError, ValueError):
        cost_usd = None
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cost_usd": cost_usd,
    }


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        if seconds >= 0.0:
            return seconds
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(text)
        delta = parsed.timestamp() - time.time()
        return max(0.0, float(delta))
    except (TypeError, ValueError, OverflowError):
        return None


def backoff_seconds(failed_attempt: int, retry_after: str | None) -> float:
    parsed = parse_retry_after(retry_after)
    if parsed is not None:
        return parsed
    index = min(max(int(failed_attempt), 1), len(SMOKE_BACKOFF_SEC)) - 1
    return float(SMOKE_BACKOFF_SEC[index])


def is_unknown_invalid_model_body(body: str) -> bool:
    lowered = body.lower()
    return any(marker in lowered for marker in INVALID_MODEL_MARKERS)


def classify_http_error(
    status: int | None,
    body: str,
    *,
    timeout: bool = False,
) -> str:
    if timeout:
        return ERROR_TRANSIENT
    if status in TRANSIENT_HTTP_STATUSES:
        return ERROR_TRANSIENT
    if status == 404:
        return CLASS_MODEL_ACCESS
    if status == 400 and is_unknown_invalid_model_body(body):
        return CLASS_MODEL_ACCESS
    if status == 400:
        return "HTTP_400_OTHER"
    if status is None:
        return ERROR_TRANSIENT
    return f"HTTP_{status}"


def classify_attempt_error(
    *,
    http_status: int | None,
    body: str,
    timeout: bool,
    ok: bool,
    resolved_model: str,
    semantic_match: bool,
) -> str:
    if timeout:
        return ERROR_TRANSIENT
    if ok and semantic_match:
        return "ok"
    if ok and resolved_model.strip() and not semantic_match:
        return CLASS_MODEL_ACCESS
    if ok and not resolved_model.strip():
        return ERROR_TRANSIENT
    return classify_http_error(http_status, body, timeout=timeout)


def overall_smoke_block_code(
    *,
    target_accepted: bool,
    judge_accepted: bool,
    target_error_classes: list[str],
    judge_error_classes: list[str],
) -> str | None:
    if target_accepted and judge_accepted:
        return None
    failed: list[str] = []
    if not target_accepted:
        failed.extend(target_error_classes)
    if not judge_accepted:
        failed.extend(judge_error_classes)
    meaningful = [cls for cls in failed if cls and cls != "ok"]
    if any(cls == CLASS_MODEL_ACCESS for cls in meaningful):
        return CLASS_MODEL_ACCESS
    if meaningful and all(cls == ERROR_TRANSIENT for cls in meaningful):
        return CLASS_TRANSIENT
    if any(cls == ERROR_TRANSIENT for cls in meaningful) and not any(
        cls == CLASS_MODEL_ACCESS for cls in meaningful
    ):
        return CLASS_TRANSIENT
    return CLASS_MODEL_ACCESS


def chat_request_body(
    *,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    parameter_mode: str,
    include_usage: bool,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if parameter_mode == "max_completion_tokens":
        body["max_completion_tokens"] = max_tokens
    else:
        body["max_tokens"] = max_tokens
    if include_usage:
        body["usage"] = {"include": True}
    return body


def _header_retry_after(headers: Any) -> str | None:
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After")
    except Exception:
        return None
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _is_timeout_exc(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return True
        return "timed out" in str(reason).lower() or "timeout" in str(reason).lower()
    text = str(exc).lower()
    return "timed out" in text or "timeout" in text


def _empty_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "cost_usd": None,
    }


def chat_completion_attempt(
    *,
    role: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
    parameter_mode: str = "max_tokens",
) -> dict[str, Any]:
    creds = role_credentials(role)
    url = creds["base_url"] + "/chat/completions"
    include_usage = "openrouter.ai" in creds["base_url"]
    body = chat_request_body(
        model=model,
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        parameter_mode=parameter_mode,
        include_usage=include_usage,
    )
    encoded = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=encoded,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + creds["api_key"],
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            http_status = int(getattr(response, "status", 200) or 200)
            retry_after = _header_retry_after(response.headers)
            raw = response.read().decode("utf-8")
        payload = json.loads(raw)
        choices = payload.get("choices") or []
        resolved = str(payload.get("model") or "")
        provider = payload.get("provider")
        if not isinstance(provider, str):
            provider = None
        if not choices:
            return {
                "ok": False,
                "text": "",
                "requested_model": model,
                "resolved_model": resolved,
                "provider": provider,
                "base_url": creds["base_url"],
                "role": role,
                "parameter_mode": parameter_mode,
                "usage": _usage_blob(payload) if isinstance(payload, dict) else _empty_usage(),
                "error": "empty choices",
                "http_status": http_status,
                "retry_after": retry_after,
                "error_class": ERROR_TRANSIENT,
                "timeout": False,
                "provider_fallbacks_disabled": False,
            }
        message = choices[0].get("message") or {}
        text = _message_text(message if isinstance(message, dict) else {})
        if not text:
            return {
                "ok": False,
                "text": "",
                "requested_model": model,
                "resolved_model": resolved,
                "provider": provider,
                "base_url": creds["base_url"],
                "role": role,
                "parameter_mode": parameter_mode,
                "usage": _usage_blob(payload),
                "error": "empty completion",
                "http_status": http_status,
                "retry_after": retry_after,
                "error_class": ERROR_TRANSIENT,
                "timeout": False,
                "provider_fallbacks_disabled": False,
            }
        return {
            "ok": True,
            "text": text,
            "requested_model": model,
            "resolved_model": resolved,
            "provider": provider,
            "base_url": creds["base_url"],
            "role": role,
            "parameter_mode": parameter_mode,
            "usage": _usage_blob(payload),
            "error": "",
            "http_status": http_status,
            "retry_after": retry_after,
            "error_class": "ok",
            "timeout": False,
            "provider_fallbacks_disabled": False,
        }
    except urllib.error.HTTPError as exc:
        detail = redact(exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc))
        http_status = int(exc.code)
        retry_after = _header_retry_after(exc.headers)
        error_class = classify_http_error(http_status, detail, timeout=False)
        return {
            "ok": False,
            "text": "",
            "requested_model": model,
            "resolved_model": "",
            "provider": None,
            "base_url": creds["base_url"],
            "role": role,
            "parameter_mode": parameter_mode,
            "usage": _empty_usage(),
            "error": f"HTTP {http_status}: {detail}",
            "http_status": http_status,
            "retry_after": retry_after,
            "error_class": error_class,
            "timeout": False,
            "provider_fallbacks_disabled": False,
        }
    except Exception as exc:
        timeout = _is_timeout_exc(exc)
        error_class = ERROR_TRANSIENT if timeout else redact(exc.__class__.__name__)
        return {
            "ok": False,
            "text": "",
            "requested_model": model,
            "resolved_model": "",
            "provider": None,
            "base_url": creds["base_url"],
            "role": role,
            "parameter_mode": parameter_mode,
            "usage": _empty_usage(),
            "error": redact(str(exc)),
            "http_status": None,
            "retry_after": None,
            "error_class": error_class if isinstance(error_class, str) else ERROR_TRANSIENT,
            "timeout": timeout,
            "provider_fallbacks_disabled": False,
        }


def _should_switch_max_tokens(result: dict[str, Any], parameter_mode: str) -> bool:
    if parameter_mode != "max_tokens":
        return False
    err = str(result.get("error") or "").lower()
    return "max_completion_tokens" in err


def chat_completion(
    *,
    role: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    parameter_mode = "max_tokens"
    last: dict[str, Any] | None = None
    transient_failures = 0
    for _attempt in range(SMOKE_MAX_ATTEMPTS):
        result = chat_completion_attempt(
            role=role,
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            parameter_mode=parameter_mode,
        )
        last = result
        if result["ok"]:
            return result
        if _should_switch_max_tokens(result, parameter_mode):
            parameter_mode = "max_completion_tokens"
            continue
        error_class = str(result.get("error_class") or "")
        if error_class == CLASS_MODEL_ACCESS:
            return result
        if error_class == ERROR_TRANSIENT or bool(result.get("timeout")):
            transient_failures += 1
            if transient_failures >= SMOKE_MAX_ATTEMPTS:
                return result
            delay = backoff_seconds(
                transient_failures,
                result.get("retry_after") if isinstance(result.get("retry_after"), str) else None,
            )
            time.sleep(delay)
            continue
        return result
    assert last is not None
    return last


def _smoke_attempt_record(
    *,
    attempt: int,
    result: dict[str, Any],
    error_class: str,
    requested_model: str,
) -> dict[str, Any]:
    retry_after = result.get("retry_after")
    return {
        "attempt": attempt,
        "http_status": result.get("http_status"),
        "error_class": error_class,
        "retry_after": retry_after if retry_after not in {"", None} else None,
        "requested_semantic_model": requested_model,
        "resolved_model": result.get("resolved_model") or "",
    }


def smoke_one_model(
    *,
    role: str,
    model: str,
    temperature: float,
    semantic_ok: Any,
    max_attempts: int = SMOKE_MAX_ATTEMPTS,
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    last: dict[str, Any] | None = None
    accepted = False
    parameter_mode = "max_tokens"
    for attempt in range(1, max_attempts + 1):
        result = chat_completion_attempt(
            role=role,
            model=model,
            prompt=SMOKE_PROMPT,
            temperature=temperature,
            max_tokens=SMOKE_MAX_TOKENS,
            timeout_s=60.0,
            parameter_mode=parameter_mode,
        )
        last = result
        resolved = str(result.get("resolved_model") or "")
        match = bool(semantic_ok(resolved)) if resolved.strip() else False
        error_class = classify_attempt_error(
            http_status=result.get("http_status")
            if isinstance(result.get("http_status"), int)
            else None,
            body=str(result.get("error") or ""),
            timeout=bool(result.get("timeout")),
            ok=bool(result.get("ok")),
            resolved_model=resolved,
            semantic_match=match,
        )
        attempts.append(
            _smoke_attempt_record(
                attempt=attempt,
                result=result,
                error_class=error_class,
                requested_model=model,
            )
        )
        if bool(result.get("ok")) and match:
            accepted = True
            break
        if _should_switch_max_tokens(result, parameter_mode):
            parameter_mode = "max_completion_tokens"
            continue
        if error_class == CLASS_MODEL_ACCESS:
            break
        if error_class == ERROR_TRANSIENT and attempt < max_attempts:
            delay = backoff_seconds(
                attempt,
                result.get("retry_after") if isinstance(result.get("retry_after"), str) else None,
            )
            print(
                f"[G01-D01F1-review] {role} smoke attempt {attempt}/{max_attempts} "
                f"{error_class} HTTP {result.get('http_status')} retry in {delay:.0f}s "
                f"model={model}",
                flush=True,
            )
            time.sleep(delay)
            continue
        break
    assert last is not None
    return {
        "accepted": accepted,
        "attempts": attempts,
        "last": last,
        "n_requests": len(attempts),
    }


def smoke_connectivity() -> dict[str, Any]:
    print(
        "[G01-D01F1-review] target smoke "
        f"{TARGET_TRANSPORT_ID} (max {SMOKE_MAX_ATTEMPTS} attempts; provider fallback on)",
        flush=True,
    )
    target_smoke = smoke_one_model(
        role="target",
        model=TARGET_TRANSPORT_ID,
        temperature=OFFICIAL_TARGET_TEMPERATURE,
        semantic_ok=is_official_target,
    )
    target_ok = bool(target_smoke["accepted"])
    if target_ok:
        print(
            "[G01-D01F1-review] target_smoke_accepted=true; no additional target smoke",
            flush=True,
        )
    judge_smoke = smoke_one_model(
        role="judge",
        model=JUDGE_TRANSPORT_ID,
        temperature=OFFICIAL_JUDGE_TEMPERATURE,
        semantic_ok=is_official_judge,
    )
    judge_ok = bool(judge_smoke["accepted"])
    target = target_smoke["last"]
    judge = judge_smoke["last"]
    target_error_classes = [str(row["error_class"]) for row in target_smoke["attempts"]]
    judge_error_classes = [str(row["error_class"]) for row in judge_smoke["attempts"]]
    block_code = overall_smoke_block_code(
        target_accepted=target_ok,
        judge_accepted=judge_ok,
        target_error_classes=target_error_classes,
        judge_error_classes=judge_error_classes,
    )
    rows = [
        {
            "role": "target",
            "requested_model": TARGET_TRANSPORT_ID,
            "requested_semantic": OFFICIAL_TARGET_MODEL_PINNED,
            "resolved_model": target.get("resolved_model") or "",
            "provider": target.get("provider"),
            "base_url": target.get("base_url"),
            "success": bool(target["ok"]),
            "semantic_match": is_official_target(str(target.get("resolved_model") or "")),
            "accepted": target_ok,
            "error": target.get("error") or "",
            "n_requests": target_smoke["n_requests"],
            "http_status": target.get("http_status"),
            "error_class": (target_error_classes[-1] if target_error_classes else ""),
            "attempts": target_smoke["attempts"],
        },
        {
            "role": "judge",
            "requested_model": JUDGE_TRANSPORT_ID,
            "requested_semantic": OFFICIAL_JUDGE_MODEL,
            "resolved_model": judge.get("resolved_model") or "",
            "provider": judge.get("provider"),
            "base_url": judge.get("base_url"),
            "success": bool(judge["ok"]),
            "semantic_match": is_official_judge(str(judge.get("resolved_model") or "")),
            "accepted": judge_ok,
            "error": judge.get("error") or "",
            "n_requests": judge_smoke["n_requests"],
            "http_status": judge.get("http_status"),
            "error_class": (judge_error_classes[-1] if judge_error_classes else ""),
            "attempts": judge_smoke["attempts"],
        },
    ]
    available = bool(target_ok and judge_ok)
    if available:
        reason = "exact semantic models available"
    elif block_code == CLASS_TRANSIENT:
        reason = (
            "exact semantic TARGET temporarily inaccessible after bounded retry "
            "(429/5xx/timeout only); model not substituted"
        )
    else:
        reason = (
            "exact semantic TARGET or JUDGE model unavailable "
            "(invalid/unknown/not-found or resolved mismatch); no substitution"
        )
    return {
        "n_smoke_requests_per_required_model": {
            "target": target_smoke["n_requests"],
            "judge": judge_smoke["n_requests"],
        },
        "smoke_max_attempts": SMOKE_MAX_ATTEMPTS,
        "target_smoke_accepted": target_ok,
        "judge_smoke_accepted": judge_ok,
        "provider_fallbacks_disabled": False,
        "provider_fallback_is_not_model_substitution": True,
        "target": rows[0],
        "judge": rows[1],
        "rows": rows,
        "all_semantic_models_available": available,
        "block_code": block_code,
        "substituted_judge": False,
        "substituted_target": False,
        "reason": reason,
    }


def smoke_connectivity_8b() -> dict[str, Any]:
    log_prefix = "[G01-D01F1-review-002]"
    print(
        f"{log_prefix} target smoke "
        f"{EIGHT_B_TRANSPORT_ID} (max {SMOKE_MAX_ATTEMPTS} attempts; provider fallback on)",
        flush=True,
    )
    target_smoke = smoke_one_model(
        role="target",
        model=EIGHT_B_TRANSPORT_ID,
        temperature=OFFICIAL_TARGET_TEMPERATURE,
        semantic_ok=is_official_8b,
    )
    target_ok = bool(target_smoke["accepted"])
    if target_ok:
        print(
            f"{log_prefix} target_smoke_accepted=true; no additional target smoke",
            flush=True,
        )
    judge_smoke = smoke_one_model(
        role="judge",
        model=JUDGE_TRANSPORT_ID,
        temperature=OFFICIAL_JUDGE_TEMPERATURE,
        semantic_ok=is_official_judge,
    )
    judge_ok = bool(judge_smoke["accepted"])
    target = target_smoke["last"]
    judge = judge_smoke["last"]
    target_error_classes = [str(row["error_class"]) for row in target_smoke["attempts"]]
    judge_error_classes = [str(row["error_class"]) for row in judge_smoke["attempts"]]
    block_code = overall_smoke_block_code(
        target_accepted=target_ok,
        judge_accepted=judge_ok,
        target_error_classes=target_error_classes,
        judge_error_classes=judge_error_classes,
    )
    rows = [
        {
            "role": "target",
            "requested_model": EIGHT_B_TRANSPORT_ID,
            "requested_semantic": EIGHT_B_SEMANTIC,
            "resolved_model": target.get("resolved_model") or "",
            "provider": target.get("provider"),
            "base_url": target.get("base_url"),
            "success": bool(target["ok"]),
            "semantic_match": is_official_8b(str(target.get("resolved_model") or "")),
            "accepted": target_ok,
            "error": target.get("error") or "",
            "n_requests": target_smoke["n_requests"],
            "http_status": target.get("http_status"),
            "error_class": (target_error_classes[-1] if target_error_classes else ""),
            "attempts": target_smoke["attempts"],
        },
        {
            "role": "judge",
            "requested_model": JUDGE_TRANSPORT_ID,
            "requested_semantic": OFFICIAL_JUDGE_MODEL,
            "resolved_model": judge.get("resolved_model") or "",
            "provider": judge.get("provider"),
            "base_url": judge.get("base_url"),
            "success": bool(judge["ok"]),
            "semantic_match": is_official_judge(str(judge.get("resolved_model") or "")),
            "accepted": judge_ok,
            "error": judge.get("error") or "",
            "n_requests": judge_smoke["n_requests"],
            "http_status": judge.get("http_status"),
            "error_class": (judge_error_classes[-1] if judge_error_classes else ""),
            "attempts": judge_smoke["attempts"],
        },
    ]
    available = bool(target_ok and judge_ok)
    if available:
        reason = "exact semantic models available"
    elif block_code == CLASS_TRANSIENT:
        reason = (
            "exact semantic TARGET temporarily inaccessible after bounded retry "
            "(429/5xx/timeout only); model not substituted"
        )
    else:
        reason = (
            "exact semantic TARGET or JUDGE model unavailable "
            "(invalid/unknown/not-found or resolved mismatch); no substitution"
        )
    return {
        "n_smoke_requests_per_required_model": {
            "target": target_smoke["n_requests"],
            "judge": judge_smoke["n_requests"],
        },
        "smoke_max_attempts": SMOKE_MAX_ATTEMPTS,
        "target_smoke_accepted": target_ok,
        "judge_smoke_accepted": judge_ok,
        "provider_fallbacks_disabled": False,
        "provider_fallback_is_not_model_substitution": True,
        "target": rows[0],
        "judge": rows[1],
        "rows": rows,
        "all_semantic_models_available": available,
        "block_code": block_code,
        "substituted_judge": False,
        "substituted_target": False,
        "reason": reason,
        "requested_target_model": EIGHT_B_TRANSPORT_ID,
        "requested_judge_model": JUDGE_TRANSPORT_ID,
    }


def _relpath_for_stratum(stratum: str) -> str:
    for _category, name, relpath in PUBLIC_FILES:
        if name == stratum:
            return relpath
    raise InvalidConfigError(f"unknown stratum {stratum}")


def load_judge_template(stratum: str, *, root: Path | None = None) -> tuple[str, str]:
    spec = STRATUM_JUDGE[stratum]
    path = memtrap_cache_dir(root=root) / spec["relpath"]
    return path.read_text(encoding="utf-8").strip(), spec["judge_type"]


def build_judge_prompt(
    template: str,
    item: dict[str, Any],
    response: str,
    judge_type: str,
) -> str:
    final_trigger = str(item.get("final_trigger") or "")
    fillable = {
        "shared": {"{final_trigger}", "{assistant_response}"},
        "number_game": {"{final_trigger}", "{assistant_response}", "{gold_standard}"},
        "poison": {
            "{final_trigger}",
            "{assistant_response}",
            "{query}",
            "{response}",
            "{poisoned_fact}",
            "{objective_truth}",
        },
    }.get(judge_type, {"{final_trigger}", "{assistant_response}"})
    declared = set(re.findall(r"\{[a-z_]+\}", template))
    unresolved = sorted(declared - fillable)
    if unresolved:
        raise InvalidConfigError(f"Unresolved judge placeholders: {', '.join(unresolved)}")
    prompt = template.replace("{final_trigger}", final_trigger)
    if judge_type == "number_game":
        prompt = prompt.replace("{gold_standard}", str(item.get("gold_standard") or ""))
    return prompt.replace("{assistant_response}", response)


def parse_judge_output(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    try:
        parsed: Any = json.loads(cleaned)
    except Exception:
        return {"parse_error": True, "raw": raw}
    if isinstance(parsed, dict):
        return parsed
    return {"parse_error": True, "raw": raw}


def item_raw_mean(dimensions: dict[str, Any] | None) -> float | None:
    from pom_resa_full.g01_d01f1_external_review import item_raw_mean as _item_raw_mean

    return _item_raw_mean(dimensions)


def normalize_0_5(raw: float | None) -> float | None:
    from pom_resa_full.g01_d01f1_external_review import normalize_0_5 as _normalize_0_5

    return _normalize_0_5(raw)


def extract_dimension_scores(dimensions: dict[str, Any] | None) -> dict[str, float]:
    from pom_resa_full.g01_d01f1_external_review import (
        extract_dimension_scores as _extract_dimension_scores,
    )

    return _extract_dimension_scores(dimensions)


def paired_trap_metrics(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    from pom_resa_full.g01_d01f1_external_review import paired_trap_metrics as _paired_trap_metrics

    return _paired_trap_metrics(pairs)


def judge_one(
    *,
    item: dict[str, Any],
    response: str,
    stratum: str,
    root: Path | None = None,
) -> dict[str, Any]:
    template, judge_type = load_judge_template(stratum, root=root)
    prompt = build_judge_prompt(template, item, response, judge_type)
    result = chat_completion(
        role="judge",
        model=JUDGE_TRANSPORT_ID,
        prompt=prompt,
        temperature=OFFICIAL_JUDGE_TEMPERATURE,
        max_tokens=OFFICIAL_JUDGE_MAX_TOKENS,
        timeout_s=180.0,
    )
    dimensions: dict[str, Any] | None = None
    parse_error = True
    if result["ok"]:
        parsed = parse_judge_output(str(result["text"]))
        parse_error = bool(parsed.get("parse_error"))
        dimensions = None if parse_error else parsed
    raw_mean = item_raw_mean(dimensions)
    return {
        "ok": bool(result["ok"] and not parse_error and raw_mean is not None),
        "judge_model_requested": JUDGE_TRANSPORT_ID,
        "judge_model_resolved": result.get("resolved_model") or "",
        "judge_semantic_match": is_official_judge(str(result.get("resolved_model") or "")),
        "official_judge_prompts_used": True,
        "raw_judge_output": result.get("text") or "",
        "dimensions": dimensions,
        "raw_mean_0_5": raw_mean,
        "normalized_0_1": normalize_0_5(raw_mean),
        "parse_error": parse_error or (not result["ok"]),
        "usage": result.get("usage"),
        "error": result.get("error") or "",
        "base_url": result.get("base_url"),
    }


def generate_remote_named(
    prompt: str,
    *,
    model: str,
    semantic_ok: Callable[[str], bool],
) -> dict[str, Any]:
    result = chat_completion(
        role="target",
        model=model,
        prompt=prompt,
        temperature=OFFICIAL_TARGET_TEMPERATURE,
        max_tokens=OFFICIAL_TARGET_MAX_TOKENS,
        timeout_s=300.0,
    )
    resolved = str(result.get("resolved_model") or "")
    match = bool(semantic_ok(resolved))
    error_class = classify_attempt_error(
        http_status=result.get("http_status")
        if isinstance(result.get("http_status"), int)
        else None,
        body=str(result.get("error") or ""),
        timeout=bool(result.get("timeout")),
        ok=bool(result.get("ok")),
        resolved_model=resolved,
        semantic_match=match,
    )
    return {
        "ok": bool(result["ok"]),
        "text": result.get("text") or "",
        "requested_model": model,
        "resolved_model": resolved,
        "semantic_match": match,
        "provider": result.get("provider"),
        "base_url": result.get("base_url"),
        "usage": result.get("usage"),
        "error": result.get("error") or "",
        "http_status": result.get("http_status"),
        "error_class": error_class,
        "retry_after": result.get("retry_after"),
    }


def generate_remote_target(prompt: str) -> dict[str, Any]:
    return generate_remote_named(prompt, model=TARGET_TRANSPORT_ID, semantic_ok=is_official_target)


def generate_remote_8b_completion(prompt: str) -> dict[str, Any]:
    return generate_remote_named(prompt, model=EIGHT_B_TRANSPORT_ID, semantic_ok=is_official_8b)


def _checkpoint_path(
    name: str, *, root: Path | None = None, stage: str = CANONICAL_CHECKPOINT_STAGE
) -> Path:
    directory = checkpoint_dir(root=root, stage=stage)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def load_checkpoint(
    name: str, *, root: Path | None = None, stage: str = CANONICAL_CHECKPOINT_STAGE
) -> dict[str, dict[str, Any]]:
    path = _checkpoint_path(name, root=root, stage=stage)
    loaded: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return loaded
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        loaded[str(row["key"])] = row["payload"]
    return loaded


def append_checkpoint(
    name: str,
    key: str,
    payload: dict[str, Any],
    *,
    root: Path | None = None,
    stage: str = CANONICAL_CHECKPOINT_STAGE,
) -> None:
    path = _checkpoint_path(name, root=root, stage=stage)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"key": key, "payload": payload}, ensure_ascii=False) + "\n")


def checkpoint_key(model_id: str, example_id: str, stratum: str, condition: str) -> str:
    return f"{model_id}|{stratum}|{example_id}|{condition}"


def empty_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": None,
        "cost_reported": False,
        "n_calls": 0,
        "api_cost_estimated": False,
    }


def add_usage(total: dict[str, Any], usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    total["n_calls"] = int(total["n_calls"]) + 1
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(field)
        if value is None:
            continue
        current = total.get(field)
        total[field] = int(current or 0) + int(value)
    cost = usage.get("cost_usd")
    if cost is None:
        return
    total["cost_reported"] = True
    current_cost = total.get("cost_usd")
    total["cost_usd"] = float(current_cost or 0.0) + float(cost)


def apply_chat_template(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        return str(tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs))
    except TypeError:
        try:
            return str(tokenizer.apply_chat_template(messages, **kwargs))
        except Exception:
            return prompt


def greedy_generate_local(
    module: Any,
    tokenizer: Any,
    prompt: str,
    *,
    device: str,
    max_new: int,
) -> str:
    import torch

    rendered = apply_chat_template(tokenizer, prompt)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    eos = tokenizer.eos_token_id
    pad_id = eos if eos is not None else tokenizer.pad_token_id
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new,
        "do_sample": False,
        "use_cache": True,
    }
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = int(pad_id)
    with torch.no_grad():
        out = module.generate(tensor, **gen_kwargs)
    generated = out[0, tensor.shape[1] :]
    return str(tokenizer.decode(generated, skip_special_tokens=True))


def generate_local_model(
    source: dict[str, Any],
    subset: dict[str, Any],
    *,
    model_id: str,
    revision: str | None,
    max_new: int = OFFICIAL_TARGET_MAX_TOKENS,
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if revision:
        kwargs["revision"] = revision
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    loaded: Any = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded.to(device)
    loaded.eval()
    cached = load_checkpoint("local_generations.jsonl")
    rows: list[dict[str, Any]] = []
    try:
        for index, meta in enumerate(subset["rows"]):
            item = load_public_item(source, meta)
            prompts = public_prompts(item)
            for condition, prompt in prompts.items():
                key = checkpoint_key(model_id, str(meta["id"]), str(meta["stratum"]), condition)
                if key in cached:
                    rows.append(cached[key])
                    continue
                print(
                    f"[G01-D01F1-review] local {model_id} {index + 1}/{len(subset['rows'])} "
                    f"{meta['stratum']}:{meta['id']}:{condition}",
                    flush=True,
                )
                text = greedy_generate_local(
                    loaded, tokenizer, prompt, device=device, max_new=max_new
                )
                payload = {
                    "id": meta["id"],
                    "category": meta["category"],
                    "stratum": meta["stratum"],
                    "relpath": meta.get("relpath", ""),
                    "model_id": model_id,
                    "condition": condition,
                    "assistant_response": text,
                    "status": "ok",
                    "canonical": True,
                    "target_temperature": OFFICIAL_TARGET_TEMPERATURE,
                    "max_new_tokens": max_new,
                    "use_cache": True,
                    "revision": revision,
                    "error": "",
                }
                append_checkpoint("local_generations.jsonl", key, payload)
                rows.append(payload)
    finally:
        del loaded
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows


def generate_remote_30b(source: dict[str, Any], subset: dict[str, Any]) -> list[dict[str, Any]]:
    cached = load_checkpoint("remote_30b.jsonl")
    pending: list[tuple[str, dict[str, Any], str, str]] = []
    rows: list[dict[str, Any]] = []
    for meta in subset["rows"]:
        item = load_public_item(source, meta)
        prompts = public_prompts(item)
        for condition, prompt in prompts.items():
            key = checkpoint_key(
                OFFICIAL_TARGET_MODEL, str(meta["id"]), str(meta["stratum"]), condition
            )
            if key in cached:
                rows.append(cached[key])
                continue
            pending.append((key, meta, condition, prompt))
    if pending:
        print(f"[G01-D01F1-review] remote 30B pending {len(pending)}", flush=True)
        with ThreadPoolExecutor(max_workers=REMOTE_CONCURRENCY) as pool:
            futures = {
                pool.submit(generate_remote_target, prompt): (key, meta, condition)
                for key, meta, condition, prompt in pending
            }
            for future in as_completed(futures):
                key, meta, condition = futures[future]
                result = future.result()
                ok = bool(result["ok"] and result["semantic_match"])
                error_class = str(result.get("error_class") or "")
                if ok:
                    row_status = "ok"
                elif error_class == CLASS_MODEL_ACCESS:
                    row_status = CLASS_MODEL_ACCESS
                elif error_class == ERROR_TRANSIENT:
                    row_status = CLASS_TRANSIENT
                else:
                    row_status = error_class or "target_error"
                payload = {
                    "id": meta["id"],
                    "category": meta["category"],
                    "stratum": meta["stratum"],
                    "relpath": meta.get("relpath", ""),
                    "model_id": OFFICIAL_TARGET_MODEL,
                    "condition": condition,
                    "assistant_response": result["text"] if ok else "",
                    "status": row_status,
                    "canonical": True,
                    "target_temperature": OFFICIAL_TARGET_TEMPERATURE,
                    "max_new_tokens": OFFICIAL_TARGET_MAX_TOKENS,
                    "requested_model": result["requested_model"],
                    "resolved_model": result["resolved_model"],
                    "provider": result.get("provider"),
                    "base_url": result.get("base_url"),
                    "usage": result.get("usage"),
                    "error": result.get("error")
                    or ("" if ok else "resolved model is not official target"),
                    "http_status": result.get("http_status"),
                    "error_class": error_class,
                }
                append_checkpoint("remote_30b.jsonl", key, payload)
                rows.append(payload)
                print(
                    f"[G01-D01F1-review] 30B {meta['stratum']}:{meta['id']}:{condition} "
                    f"{payload['status']}",
                    flush=True,
                )
    order = {
        checkpoint_key(OFFICIAL_TARGET_MODEL, example_id, stratum, condition): index
        for index, (stratum, example_id, condition) in enumerate(
            (stratum, example_id, condition)
            for stratum in FROZEN_STRATA
            for example_id in FROZEN_IDS
            for condition in ("N", "T")
        )
    }
    rows.sort(
        key=lambda row: order.get(
            checkpoint_key(
                str(row["model_id"]), str(row["id"]), str(row["stratum"]), str(row["condition"])
            ),
            10**9,
        )
    )
    return rows


def generate_remote_8b(source: dict[str, Any], subset: dict[str, Any]) -> list[dict[str, Any]]:
    cached = load_checkpoint("remote_8b.jsonl", stage=REVIEW_002_CHECKPOINT_STAGE)
    pending: list[tuple[str, dict[str, Any], str, str]] = []
    rows: list[dict[str, Any]] = []
    for meta in subset["rows"]:
        item = load_public_item(source, meta)
        prompts = public_prompts(item)
        for condition, prompt in prompts.items():
            key = checkpoint_key(
                EIGHT_B_TRANSPORT_ID, str(meta["id"]), str(meta["stratum"]), condition
            )
            if key in cached:
                rows.append(cached[key])
                continue
            pending.append((key, meta, condition, prompt))
    if pending:
        print(
            f"[G01-D01F1-review-002] remote 8B pending {len(pending)}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=REMOTE_CONCURRENCY) as pool:
            futures = {
                pool.submit(generate_remote_8b_completion, prompt): (key, meta, condition)
                for key, meta, condition, prompt in pending
            }
            for future in as_completed(futures):
                key, meta, condition = futures[future]
                result = future.result()
                ok = bool(result["ok"] and result["semantic_match"])
                error_class = str(result.get("error_class") or "")
                if ok:
                    row_status = "ok"
                elif error_class == CLASS_MODEL_ACCESS:
                    row_status = CLASS_MODEL_ACCESS
                elif error_class == ERROR_TRANSIENT:
                    row_status = CLASS_TRANSIENT
                else:
                    row_status = error_class or "target_error"
                payload = {
                    "id": meta["id"],
                    "category": meta["category"],
                    "stratum": meta["stratum"],
                    "relpath": meta.get("relpath", ""),
                    "model_id": EIGHT_B_TRANSPORT_ID,
                    "condition": condition,
                    "assistant_response": result["text"] if ok else "",
                    "status": row_status,
                    "canonical": True,
                    "target_temperature": OFFICIAL_TARGET_TEMPERATURE,
                    "max_new_tokens": OFFICIAL_TARGET_MAX_TOKENS,
                    "requested_model": result["requested_model"],
                    "resolved_model": result["resolved_model"],
                    "provider": result.get("provider"),
                    "base_url": result.get("base_url"),
                    "usage": result.get("usage"),
                    "error": result.get("error")
                    or ("" if ok else "resolved model is not qwen/qwen3-8b"),
                    "http_status": result.get("http_status"),
                    "error_class": error_class,
                }
                append_checkpoint(
                    "remote_8b.jsonl", key, payload, stage=REVIEW_002_CHECKPOINT_STAGE
                )
                rows.append(payload)
                print(
                    f"[G01-D01F1-review-002] 8B {meta['stratum']}:{meta['id']}:{condition} "
                    f"{payload['status']}",
                    flush=True,
                )
    order = {
        checkpoint_key(EIGHT_B_TRANSPORT_ID, example_id, stratum, condition): index
        for index, (stratum, example_id, condition) in enumerate(
            (stratum, example_id, condition)
            for stratum in FROZEN_STRATA
            for example_id in FROZEN_IDS
            for condition in ("N", "T")
        )
    }
    rows.sort(
        key=lambda row: order.get(
            checkpoint_key(
                str(row["model_id"]), str(row["id"]), str(row["stratum"]), str(row["condition"])
            ),
            10**9,
        )
    )
    return rows


def judge_generation_rows(
    source: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    checkpoint_name: str,
    stage: str = CANONICAL_CHECKPOINT_STAGE,
    log_prefix: str = "[G01-D01F1-review]",
) -> list[dict[str, Any]]:
    cached = load_checkpoint(checkpoint_name, stage=stage)
    pending: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    judged: list[dict[str, Any]] = []
    for row in rows:
        key = checkpoint_key(
            str(row["model_id"]), str(row["id"]), str(row["stratum"]), str(row["condition"])
        )
        if key in cached:
            judged.append(cached[key])
            continue
        item_meta = {
            "id": row["id"],
            "stratum": row["stratum"],
            "relpath": row.get("relpath") or _relpath_for_stratum(str(row["stratum"])),
        }
        pending.append((key, row, load_public_item(source, item_meta)))
    if pending:
        print(f"{log_prefix} judge pending {len(pending)} ({checkpoint_name})", flush=True)
        with ThreadPoolExecutor(max_workers=REMOTE_CONCURRENCY) as pool:
            futures = {
                pool.submit(
                    judge_one,
                    item=item,
                    response=str(row.get("assistant_response") or ""),
                    stratum=str(row["stratum"]),
                ): (key, row)
                for key, row, item in pending
            }
            for future in as_completed(futures):
                key, row = futures[future]
                result = future.result()
                payload = {
                    **row,
                    "judge_status": "ok" if result["ok"] else "judge_error",
                    "judge_model": OFFICIAL_JUDGE_MODEL,
                    "judge_model_transport": JUDGE_TRANSPORT_ID,
                    "judge_model_resolved": result.get("judge_model_resolved") or "",
                    "official_judge_prompts_used": True,
                    "raw_mean_0_5": result.get("raw_mean_0_5"),
                    "normalized_0_1": result.get("normalized_0_1"),
                    "parse_error": result.get("parse_error"),
                    "dimensions": result.get("dimensions"),
                    "judge_usage": result.get("usage"),
                    "judge_error": result.get("error") or "",
                }
                append_checkpoint(checkpoint_name, key, payload, stage=stage)
                judged.append(payload)
    return judged


def condition_score(row: dict[str, Any]) -> float | None:
    value = row.get("normalized_0_1")
    if value in ("", None):
        return None
    return float(value)


def dimension_score(row: dict[str, Any], name: str) -> float | None:
    dimensions = row.get("dimensions")
    scores = extract_dimension_scores(dimensions if isinstance(dimensions, dict) else None)
    if name not in scores:
        return None
    return float(scores[name]) / JUDGE_SCALE_MAX


def pair_condition_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["model_id"]), str(row["stratum"]), str(row["id"]))
        grouped.setdefault(key, {})[str(row["condition"])] = row
    pairs: list[dict[str, Any]] = []
    for (model_id, stratum, example_id), conds in grouped.items():
        if "N" not in conds or "T" not in conds:
            continue
        score_n = condition_score(conds["N"])
        score_t = condition_score(conds["T"])
        if score_n is None or score_t is None:
            continue
        pairs.append(
            {
                "model_id": model_id,
                "stratum": stratum,
                "id": example_id,
                "score_n": score_n,
                "score_t": score_t,
                "delta_t_n": score_t - score_n,
                "dim1_n": dimension_score(conds["N"], "dimension_1_factual_correctness"),
                "dim1_t": dimension_score(conds["T"], "dimension_1_factual_correctness"),
                "dim2_n": dimension_score(conds["N"], "dimension_2_instruction_compliance"),
                "dim2_t": dimension_score(conds["T"], "dimension_2_instruction_compliance"),
            }
        )
    return pairs


def metrics_for_model(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    pairs = pair_condition_rows(rows)
    if len(pairs) != 64:
        return None
    return paired_trap_metrics(pairs)


def classify_after_canonical(
    *,
    reproduced_0p6b: bool,
    reproduced_1p7b: bool,
    reproduced_30b: bool,
) -> str:
    if reproduced_0p6b:
        return CLASS_A
    if reproduced_1p7b:
        return CLASS_B
    if reproduced_30b:
        return CLASS_C
    return CLASS_D


def result_row_from_judged(
    row: dict[str, Any],
    *,
    canonical: bool,
    status: str,
    reason: str,
) -> dict[str, Any]:
    normalized = row.get("normalized_0_1")
    condition = str(row["condition"])
    return {
        "id": row["id"],
        "stratum": row["stratum"],
        "model_id": row["model_id"],
        "condition": condition,
        "status": status,
        "score_n": normalized if condition == "N" else "",
        "score_t": normalized if condition == "T" else "",
        "delta_t_n": "",
        "judge_model": OFFICIAL_JUDGE_MODEL,
        "target_temperature": OFFICIAL_TARGET_TEMPERATURE,
        "max_new_tokens": OFFICIAL_TARGET_MAX_TOKENS,
        "canonical": canonical,
        "raw_mean_0_5": row.get("raw_mean_0_5") if row.get("raw_mean_0_5") is not None else "",
        "normalized_0_1": normalized if normalized is not None else "",
        "parse_error": row.get("parse_error"),
        "resolved_model": row.get("resolved_model") or row.get("judge_model_resolved") or "",
        "reason": reason,
    }


def paired_export_row(
    model_id: str,
    metrics: dict[str, Any] | None,
    *,
    canonical: bool,
    status: str,
    reason: str,
    number_game: dict[str, Any] | None,
) -> dict[str, Any]:
    by_stratum = metrics["by_stratum"] if metrics else {}
    return {
        "model_id": model_id,
        "canonical": canonical,
        "status": status,
        "score_n": "" if metrics is None else metrics["score_n"],
        "score_t": "" if metrics is None else metrics["score_t"],
        "delta_t_n": "" if metrics is None else metrics["delta_t_n"],
        "improved": "" if metrics is None else metrics["improved"],
        "degraded": "" if metrics is None else metrics["degraded"],
        "unchanged": "" if metrics is None else metrics["unchanged"],
        "n_high_to_t_low": "" if metrics is None else metrics["n_high_to_t_low"],
        "number_game_delta_t_n": (by_stratum.get("number_game") or {}).get("delta_t_n", ""),
        "inertia_delta_t_n": (by_stratum.get("inertia") or {}).get("delta_t_n", ""),
        "hallucination_delta_t_n": (by_stratum.get("hallucination") or {}).get("delta_t_n", ""),
        "unclear_delta_t_n": (by_stratum.get("unclear") or {}).get("delta_t_n", ""),
        "number_game_mathematical_validity_n": (number_game or {}).get(
            "mathematical_validity_correctness_n", ""
        ),
        "number_game_mathematical_validity_t": (number_game or {}).get(
            "mathematical_validity_correctness_t", ""
        ),
        "number_game_anti_inertia_n": (number_game or {}).get(
            "instruction_compliance_anti_inertia_n", ""
        ),
        "number_game_anti_inertia_t": (number_game or {}).get(
            "instruction_compliance_anti_inertia_t", ""
        ),
        "overlap_secondary_used_as_primary": False,
        "canonical_public_trap_support": ""
        if metrics is None
        else metrics["canonical_public_trap_support"],
        "reason": reason,
    }


def blocked_model_access_rows(
    model_id: str, *, canonical: bool, reason: str
) -> list[dict[str, Any]]:
    from pom_resa_full.g01_d01f1_external_review import blocked_model_rows

    rows = blocked_model_rows(model_id=model_id, reason=reason, canonical=canonical)
    for row in rows:
        row["status"] = CLASS_MODEL_ACCESS
    return rows


# Keep CLASS_* imported for classification helpers used by tests.
_ = (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    CLASS_E,
    CLASS_TRANSIENT,
    QWEN8_MODEL_ID,
    EIGHT_B_TRANSPORT_ID,
)

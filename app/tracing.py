"""
CVInsight Tracing & Observability Module
----------------------------------------
Supports both LangSmith (LANGCHAIN_TRACING_V2=true) and Langfuse (@observe)
to trace retrieval and generation steps, logging latency, token usage, and
estimated per-query cost.
"""
from __future__ import annotations

import functools
import logging
import os
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("CVInsight.Tracing")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# Pricing Constants (Google Gemini 3.8 Flash standard tier rates)
COST_PER_INPUT_TOKEN = 0.75 / 1_000_000
COST_PER_OUTPUT_TOKEN = 3.75 / 1_000_000


def calculate_token_cost(input_tokens: int, output_tokens: int) -> float:
    """Calculate estimated LLM query cost in USD based on Gemini 3.8 Flash pricing."""
    return (input_tokens * COST_PER_INPUT_TOKEN) + (output_tokens * COST_PER_OUTPUT_TOKEN)


LANGSMITH_AVAILABLE = False
try:
    from langsmith import traceable

    LANGSMITH_AVAILABLE = True
except ImportError:

    def traceable(name: Optional[str] = None, **kwargs):  # type: ignore[misc]
        def decorator(func: Callable):
            return func

        return decorator


def is_langsmith_enabled() -> bool:
    """Return True when LangSmith tracing is enabled in environment variables."""
    return os.getenv("LANGCHAIN_TRACING_V2", "false").lower() in ("true", "1", "yes")


LANGFUSE_AVAILABLE = False
_langfuse_observe = None
try:
    from langfuse.decorators import observe as lf_observe

    _langfuse_observe = lf_observe
    LANGFUSE_AVAILABLE = True
except ImportError:
    pass


def observe(name: Optional[str] = None, as_type: Optional[str] = None):
    """
    Decorator for tracing pipeline functions with latency, token metrics,
    and optional Langfuse / LangSmith instrumentation.
    """

    def decorator(func: Callable):
        span_name = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            error_occurred = None
            result = None

            try:
                result = func(*args, **kwargs)
                return result
            except Exception as exc:
                error_occurred = exc
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                input_tokens = 0
                output_tokens = 0
                total_tokens = 0

                if result is not None:
                    usage_meta = getattr(result, "usage_metadata", None)
                    if not isinstance(usage_meta, dict) and isinstance(result, dict):
                        usage_meta = result.get("usage_metadata")
                    if isinstance(usage_meta, dict):
                        input_tokens = usage_meta.get("input_tokens", 0)
                        output_tokens = usage_meta.get("output_tokens", 0)
                        total_tokens = usage_meta.get("total_tokens", input_tokens + output_tokens)

                cost = calculate_token_cost(input_tokens, output_tokens)
                metrics_info = f"latency={elapsed_ms:.2f}ms"
                if total_tokens > 0:
                    metrics_info += (
                        f" | tokens=[in:{input_tokens}, out:{output_tokens}, total:{total_tokens}]"
                        f" | est_cost=${cost:.6f}"
                    )

                status = "FAILED" if error_occurred else "SUCCESS"
                logger.info("[%s] status=%s | %s", span_name, status, metrics_info)

        if LANGFUSE_AVAILABLE and _langfuse_observe:
            try:
                wrapper = _langfuse_observe(name=span_name, as_type=as_type)(wrapper)
            except Exception:
                pass

        if LANGSMITH_AVAILABLE and is_langsmith_enabled():
            try:
                wrapper = traceable(name=span_name)(wrapper)
            except Exception:
                pass

        return wrapper

    return decorator


class TraceSpan:
    """Context manager for measuring and logging latency and counts of code blocks."""

    def __init__(self, name: str, extra: Optional[Dict[str, Any]] = None):
        self.name = name
        self.extra = extra or {}
        self.count: Optional[int] = None
        self.start_time: float = 0.0
        self.elapsed_ms: float = 0.0

    def record_count(self, count: int) -> None:
        self.count = count

    def __enter__(self) -> TraceSpan:
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000
        status = "FAILED" if exc_type else "SUCCESS"
        extra_str = f" | count={self.count}" if self.count is not None else ""
        if self.extra:
            extra_str += " | " + " ".join(f"{k}={v}" for k, v in self.extra.items())
        logger.info("[TraceSpan:%s] status=%s | latency=%.2fms%s", self.name, status, self.elapsed_ms, extra_str)

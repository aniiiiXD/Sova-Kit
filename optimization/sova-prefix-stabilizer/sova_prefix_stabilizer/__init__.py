"""Prefix stabilizer: keep the start of agent prompts byte-identical so prefix caches can reuse it.

    from sova_prefix_stabilizer import stabilize, analyze

    new_request, report = stabilize(request, provider="anthropic")
    summary = analyze(requests, provider="openai")
"""
from .analyze import analyze, classify_divergence, common_prefix_len, pooled_prefix_lengths
from .formats import Rendered, canonical_json, render
from .stabilize import Rules, StabilizeReport, missing_text, normalize_text, stabilize
from .tokens import as_encoder, load_tokenizer
from .volatile import Span, find_movable_fragments, find_volatile_spans

__version__ = "0.1.0"

__all__ = [
    "Rendered", "Rules", "Span", "StabilizeReport", "analyze", "as_encoder", "canonical_json",
    "classify_divergence", "common_prefix_len", "find_movable_fragments", "find_volatile_spans",
    "load_tokenizer", "missing_text", "normalize_text", "pooled_prefix_lengths", "render", "stabilize",
]

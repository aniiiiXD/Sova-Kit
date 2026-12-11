"""Measure how much of each request a prefix cache could reuse, and why it stops.

Two measures, both as fractions of the prompt:

* pairwise: for each pair ``(a, b)``, the common prefix of ``a`` and ``b``
  over the length of ``b``. By default the pairs are consecutive requests.
* pooled: for each request, the longest common prefix with any earlier
  request, over its length. The first request counts as fully cold. This is
  what a shared prefix cache with unlimited room and no expiry could reuse.
"""
from bisect import bisect_left, insort
from collections import Counter

from .formats import TOOL_KEYS, canonical_json, check_provider, raw_json, render, tool_name
from .stabilize import coerce_rules, normalize_text, stabilize
from .tokens import as_encoder
from .volatile import find_movable_fragments, find_volatile_spans

_WINDOW = 240


def common_prefix_len(a, b):
    """Length of the common prefix of two strings or sequences."""
    high = min(len(a), len(b))
    if a[:high] == b[:high]:
        return high
    low = 0  # a[:low] == b[:low] and a[:high] != b[:high]
    while high - low > 1:
        middle = (low + high) // 2
        if a[:middle] == b[:middle]:
            low = middle
        else:
            high = middle
    return low


def pooled_prefix_lengths(items):
    """For each item, the longest common prefix with any earlier item.

    In sorted order the best match is always a neighbour, so this needs two
    comparisons per item.
    """
    seen, lengths = [], []
    for item in items:
        index = bisect_left(seen, item)
        best = 0
        if index > 0:
            best = common_prefix_len(item, seen[index - 1])
        if index < len(seen):
            best = max(best, common_prefix_len(item, seen[index]))
        lengths.append(best)
        insort(seen, item)
    return lengths


def _fraction(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def _measure(sequences, pairs):
    total = sum(len(item) for item in sequences)
    pair_lengths = [common_prefix_len(sequences[a], sequences[b]) for a, b in pairs]
    pair_total = sum(len(sequences[b]) for _a, b in pairs)
    pooled = pooled_prefix_lengths(sequences)
    return {
        "total": total,
        "pairwise": {"reusable": sum(pair_lengths), "of": pair_total,
                     "fraction": _fraction(sum(pair_lengths), pair_total)},
        "pooled": {"reusable": sum(pooled), "of": total, "fraction": _fraction(sum(pooled), total)},
    }, pair_lengths


def _tools(request, label):
    key, _, rest = label.partition("[")
    tools = request.get(key) if key in TOOL_KEYS else None
    index = int(rest.rstrip("]")) if rest else -1
    return (tools if isinstance(tools, list) else []), index


def _at_update_block(rendered, position, tag):
    """True if ``position`` is inside the moved block, or in the same message just before it."""
    text, opening, closing = rendered.text, f"<{tag}>", f"</{tag}>"
    start = text.rfind(opening, 0, position + len(opening))
    if start >= 0:
        end = text.find(closing, start)
        if end < 0 or position < end + len(closing):
            return True
    for segment_start, segment_end, _label in rendered.segments:
        if segment_start <= position < segment_end:
            return opening in text[position:segment_end]
    return False


def classify_divergence(request_a, request_b, rendered_a, rendered_b, position, *, update_tag="context_update"):
    """Name the most likely reason two rendered requests differ at ``position``.

    ``context_update`` means the requests part where a stabilized request holds
    its moved block: the earlier request had the block where the later one
    continues the conversation, or the blocks differ.
    """
    text_a, text_b = rendered_a.text, rendered_b.text
    if text_a == text_b:
        return "identical"
    if position >= len(text_a):
        return "append"
    if position >= len(text_b):
        return "truncated"
    if _at_update_block(rendered_a, position, update_tag) or _at_update_block(rendered_b, position, update_tag):
        return "context_update"
    label_a, label_b = rendered_a.location(position), rendered_b.location(position)
    if label_b.split("[")[0] in TOOL_KEYS and label_a.split("[")[0] in TOOL_KEYS:
        tools_a, index_a = _tools(request_a, label_a)
        tools_b, index_b = _tools(request_b, label_b)
        names_a, names_b = [tool_name(t) for t in tools_a], [tool_name(t) for t in tools_b]
        if names_a != names_b and sorted(names_a) == sorted(names_b):
            return "tool_order"
        if index_a == index_b and 0 <= index_a < min(len(tools_a), len(tools_b)):
            tool_a, tool_b = tools_a[index_a], tools_b[index_b]
            if raw_json(tool_a) != raw_json(tool_b) and canonical_json(tool_a) == canonical_json(tool_b):
                return "json_key_order"
    for text in (text_b, text_a):
        start = max(0, position - _WINDOW)
        for span in find_volatile_spans(text[start:position + _WINDOW]):
            if span.start + start <= position < span.end + start:
                return span.kind
    for rendered in (rendered_b, rendered_a):
        for segment_start, segment_end, _label in rendered.segments:
            if segment_start <= position < segment_end:
                segment = rendered.text[segment_start:segment_end]
                for start, end, kind in find_movable_fragments(segment):
                    if start <= position - segment_start < end:
                        return kind
    segment_a, segment_b = rendered_a.segment_text(label_a), rendered_b.segment_text(label_b)
    if label_a == label_b and segment_a is not None and segment_b is not None \
            and normalize_text(segment_a) == normalize_text(segment_b):
        return "whitespace"
    return "content"


def _span_inventory(requests, renders, max_examples):
    """Volatile spans in the system prompt and tools, and in each request's newest message."""
    prompt_counts, message_counts, examples, seen = Counter(), Counter(), [], set()
    for index, rendered in enumerate(renders):
        message_segments = [s for s in rendered.segments if s[2].startswith("messages")]
        newest = message_segments[-1][2] if message_segments else None
        for start, end, label in rendered.segments:
            is_prompt = not label.startswith("messages") or _is_leading_system(requests[index], label)
            if not is_prompt and label != newest:
                continue
            for span in find_volatile_spans(rendered.text[start:end]):
                (prompt_counts if is_prompt else message_counts)[span.kind] += 1
                key = (label, span.kind, span.text)
                if key not in seen and len(examples) < max_examples:
                    seen.add(key)
                    examples.append({"request": index, "location": label, "kind": span.kind, "text": span.text})
    return {"system_and_tools": dict(sorted(prompt_counts.items())),
            "newest_message": dict(sorted(message_counts.items())), "examples": examples}


def _is_leading_system(request, label):
    messages = request.get("messages") if isinstance(request.get("messages"), list) else []
    try:
        index = int(label.split("[")[1].split("]")[0])
    except (IndexError, ValueError):
        return False
    return all(isinstance(m, dict) and m.get("role") in ("system", "developer") for m in messages[:index + 1])


def analyze(requests, *, provider="openai", rules=None, tokenizer=None, pairs=None, compare=True,
            max_examples=50):
    """Report where related requests diverge and how much prefix a cache could reuse.

    ``requests`` is a sequence of chat requests in time order. ``pairs`` lists
    ``(earlier, later)`` index pairs to compare; the default is each request
    with the one before it. With ``compare=True`` every request is also
    stabilized with ``rules`` and measured again. ``tokenizer`` is optional: a
    callable returning token IDs, or a tiktoken or Hugging Face tokenizer.
    """
    check_provider(provider)
    rules = coerce_rules(rules)
    requests = list(requests)
    count = len(requests)
    pairs = [(i - 1, i) for i in range(1, count)] if pairs is None else [tuple(pair) for pair in pairs]
    for a, b in pairs:
        if not (0 <= a < count and 0 <= b < count):
            raise IndexError(f"pair {(a, b)} is outside the {count} requests")
    encoder = as_encoder(tokenizer)

    variants = {"before": requests}
    if compare:
        variants["after"] = [stabilize(request, provider=provider, rules=rules)[0] for request in requests]

    result = {"provider": provider, "requests": count, "pairs": len(pairs),
              "tokenizer": encoder[1] if encoder else None, "pair_details": [], "divergence_causes": {}}
    details = [{"a": a, "b": b} for a, b in pairs]
    for name, items in variants.items():
        renders = [render(item, provider=provider) for item in items]
        texts = [rendered.text for rendered in renders]
        measured, pair_lengths = _measure(texts, pairs)
        summary = {"chars": measured}
        token_lengths = None
        if encoder:
            encoded = [tuple(encoder[0](text)) for text in texts]
            summary["tokens"], token_lengths = _measure(encoded, pairs)
        result[name] = summary
        causes = Counter()
        for index, ((a, b), position) in enumerate(zip(pairs, pair_lengths)):
            cause = classify_divergence(items[a], items[b], renders[a], renders[b], position,
                                        update_tag=rules.update_tag)
            causes[cause] += 1
            entry = {"diverge_char": position, "fraction": _fraction(position, len(texts[b])),
                     "location": renders[b].location(position) if position < len(texts[b]) else "end",
                     "cause": cause}
            if token_lengths is not None:
                entry["diverge_token"] = token_lengths[index]
            details[index][name] = entry
        result["divergence_causes"][name] = dict(causes.most_common())
        result.setdefault("volatile_spans", {})[name] = _span_inventory(items, renders, max_examples)
    result["pair_details"] = details
    return result

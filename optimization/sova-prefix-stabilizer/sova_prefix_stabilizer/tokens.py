"""Optional tokenizers. Nothing here is required; every loader returns None when it cannot run offline."""
import hashlib
import os
import tempfile

_TIKTOKEN_FILES = {
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
}


def as_encoder(tokenizer):
    """Return ``(encode, label)`` for a callable, a tiktoken encoding, or a Hugging Face tokenizer.

    ``encode(text)`` returns a tuple of token IDs. ``None`` stays ``None``.
    """
    if tokenizer is None:
        return None
    if isinstance(tokenizer, tuple) and len(tokenizer) == 2 and callable(tokenizer[0]):
        return tokenizer
    method = getattr(tokenizer, "encode", None)
    module = type(tokenizer).__module__ or ""
    label = str(getattr(tokenizer, "name_or_path", None) or getattr(tokenizer, "name", None)
                or getattr(tokenizer, "__name__", None) or type(tokenizer).__name__)
    if method is None:
        if not callable(tokenizer):
            raise TypeError("tokenizer must be callable or have an encode method")
        return (lambda text: tuple(tokenizer(text))), label
    if module.startswith("tiktoken"):
        return (lambda text: tuple(method(text, disallowed_special=()))), label
    if module.startswith("transformers"):
        return (lambda text: tuple(method(text, add_special_tokens=False))), label

    def encode(text):
        result = method(text)
        return tuple(getattr(result, "ids", result))

    return encode, label


def _tiktoken_cached(name):
    url = _TIKTOKEN_FILES.get(name)
    if url is None:
        return False
    cache_dir = (os.environ.get("TIKTOKEN_CACHE_DIR") or os.environ.get("DATA_GYM_CACHE_DIR")
                 or os.path.join(tempfile.gettempdir(), "data-gym-cache"))
    return os.path.exists(os.path.join(cache_dir, hashlib.sha1(url.encode()).hexdigest()))


def load_tokenizer(name=None, *, allow_download=False):
    """Find an installed tokenizer without touching the network by default.

    ``name`` (or the ``SOVA_TOKENIZER`` environment variable) is tried first as a
    local Hugging Face tokenizer. Otherwise tiktoken's ``o200k_base`` is used if
    its file is already cached. Returns ``(encode, label)`` or ``None``.
    """
    name = name or os.environ.get("SOVA_TOKENIZER")
    if name and name not in _TIKTOKEN_FILES:
        try:
            from transformers import AutoTokenizer
            return as_encoder(AutoTokenizer.from_pretrained(name, local_files_only=not allow_download))
        except Exception:
            return None
    try:
        import tiktoken
    except ImportError:
        return None
    encoding = name or "o200k_base"
    if not allow_download and not _tiktoken_cached(encoding):
        return None
    try:
        return as_encoder(tiktoken.get_encoding(encoding))
    except Exception:
        return None

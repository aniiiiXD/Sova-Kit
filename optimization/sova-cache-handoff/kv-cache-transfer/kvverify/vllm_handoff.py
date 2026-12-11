"""Private, single-host cache artifacts shared by vLLM and the mapper."""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time

from .data import json_digest


VALID_DTYPES = {"float16": "F16", "bfloat16": "BF16"}
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _validate_identifier(value):
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError("Scope and handoff ID must be 1–128 letters, digits, dots, underscores, or hyphens")


def _validate_digest(value):
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError("Expected a lowercase SHA-256 digest")


@dataclass(frozen=True)
class CacheKey:
    scope: str
    handoff_id: str
    prefix_sha256: str
    tokens: int
    model_sha256: str
    tokenizer_sha256: str
    mapper_sha256: str = ""

    def __post_init__(self):
        _validate_identifier(self.scope)
        _validate_identifier(self.handoff_id)
        for value in (self.prefix_sha256, self.model_sha256, self.tokenizer_sha256):
            _validate_digest(value)
        if self.mapper_sha256 != "":
            _validate_digest(self.mapper_sha256)
        if type(self.tokens) is not int or self.tokens <= 0:
            raise ValueError("Cache token count must be positive")

    @classmethod
    def from_tokens(cls, scope, handoff_id, tokens, model_sha256, tokenizer_sha256, mapper_sha256=""):
        tokens = tuple(tokens)
        if not tokens or any(type(token) is not int or not 0 <= token < 2**32 for token in tokens):
            raise ValueError("Cache prefixes require unsigned 32-bit token IDs")
        digest = hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()
        return cls(scope, handoff_id, digest, len(tokens), model_sha256, tokenizer_sha256, mapper_sha256)


@dataclass(frozen=True)
class CacheGeometry:
    heads: int
    head_dim: int
    layers: int
    dtype: str

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (self.heads, self.head_dim, self.layers)):
            raise ValueError("Cache geometry must be positive")
        if self.dtype not in VALID_DTYPES:
            raise ValueError("The connector supports FP16 and BF16 KV caches")

    def tensor_shape(self, tokens):
        return (2, tokens, self.heads, self.head_dim)

    def names(self):
        return tuple(f"layer_{index}" for index in range(self.layers))


class CacheStore:
    """Atomic safetensors files in a directory shared by trusted local processes."""

    def __init__(self, root, *, ttl_seconds=900):
        self.root = Path(root).expanduser().resolve()
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError("Cache lifetime must be a positive number of seconds")
        self.ttl_seconds = ttl_seconds
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.root.stat().st_mode & 0o077:
            raise ValueError("Cache directory must be private to the serving user (chmod 700)")

    def path(self, key):
        return self.root / (json_digest(asdict(key)) + ".safetensors")

    @staticmethod
    def _metadata(key, geometry):
        return {"format": "sova-kv-v1", "key": json.dumps(asdict(key), sort_keys=True),
                "geometry": json.dumps(asdict(geometry), sort_keys=True)}

    def put(self, key, geometry, rows):
        from safetensors.torch import save_file

        rows = tuple(rows)
        names = geometry.names()
        if len(rows) != len(names) or any(
            tuple(row.shape) != geometry.tensor_shape(key.tokens)
            or str(row.dtype) != f"torch.{geometry.dtype}"
            for row in rows
        ):
            raise ValueError("Cache layers do not match the declared geometry")
        path = self.path(key)
        handle = tempfile.NamedTemporaryFile(dir=self.root, prefix=".kv-", delete=False)
        handle.close()
        temp_path = Path(handle.name)
        try:
            save_file({name: row.detach().cpu().contiguous() for name, row in zip(names, rows)},
                      str(temp_path), metadata=self._metadata(key, geometry))
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return path

    def _inspect(self, file, key, geometry):
        names = geometry.names()
        if file.metadata() != self._metadata(key, geometry) or set(file.keys()) != set(names):
            raise ValueError("Cache artifact identity or layer list differs")
        for name in names:
            header = file.get_slice(name)
            if (tuple(header.get_shape()) != geometry.tensor_shape(key.tokens)
                    or header.get_dtype() != VALID_DTYPES[geometry.dtype]):
                raise ValueError("Cache tensor shape or dtype differs")
        return names

    def _fresh_path(self, key):
        path = self.path(key)
        if time.time() - path.stat().st_mtime >= self.ttl_seconds:
            raise FileNotFoundError("Cache artifact expired")
        return path

    def available(self, key, geometry):
        from safetensors import SafetensorError, safe_open

        try:
            with safe_open(self._fresh_path(key), framework="pt", device="cpu") as file:
                self._inspect(file, key, geometry)
        except (OSError, ValueError, SafetensorError):
            return False
        return True

    def read(self, key, geometry):
        from safetensors import safe_open

        with safe_open(self._fresh_path(key), framework="pt", device="cpu") as file:
            return tuple(file.get_tensor(name) for name in self._inspect(file, key, geometry))


    def prune(self, max_bytes=None):
        """Delete expired artifacts, then the oldest ones above max_bytes.

        Returns the number of bytes removed. Files being written use a
        hidden temporary name and are never touched.
        """
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("The cache size limit must be a nonnegative integer")
        now = time.time()
        entries, removed = [], 0
        for path in self.root.glob("*.safetensors"):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            if now - stat.st_mtime >= self.ttl_seconds:
                path.unlink(missing_ok=True)
                removed += stat.st_size
            else:
                entries.append((stat.st_mtime, stat.st_size, path))
        if max_bytes is not None:
            total = sum(size for _, size, _ in entries)
            for _, size, path in sorted(entries):
                if total <= max_bytes:
                    break
                path.unlink(missing_ok=True)
                total -= size
                removed += size
        return removed

    def layout(self, key, geometry):
        """Validate an artifact's header without safetensors and return its file layout."""
        path = self._fresh_path(key)
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("Truncated cache artifact")
            (length,) = struct.unpack("<Q", prefix)
            if not 0 < length <= 1 << 20:
                raise ValueError("Cache artifact header has an invalid length")
            header = json.loads(stream.read(length))
            size = os.fstat(stream.fileno()).st_size
        return ArtifactLayout.from_header(header, path, 8 + length, size, self._metadata(key, geometry),
                                          geometry, key.tokens)

    def create_writer(self, key, geometry):
        """Open a hidden file holding a valid header; ArtifactWriter.commit publishes it."""
        layout = ArtifactLayout.build(self._metadata(key, geometry), geometry, key.tokens)
        handle = tempfile.NamedTemporaryFile(dir=self.root, prefix=".kv-", delete=False)
        handle.write(layout.header_bytes)
        handle.flush()
        return ArtifactWriter(handle, Path(handle.name), self.path(key), layout)


_ST_DTYPES = {"float16": "F16", "bfloat16": "BF16"}
_DTYPE_SIZE = 2


@dataclass(frozen=True)
class ArtifactLayout:
    """Byte offsets of each layer inside a sova-kv-v1 safetensors artifact."""

    path: Path
    data_start: int
    spans: tuple
    header_bytes: bytes = b""

    @classmethod
    def build(cls, metadata, geometry, tokens):
        shape = list(geometry.tensor_shape(tokens))
        nbytes = 2 * tokens * geometry.heads * geometry.head_dim * _DTYPE_SIZE
        header = {"__metadata__": metadata}
        spans = []
        for index, name in enumerate(geometry.names()):
            begin = index * nbytes
            header[name] = {"dtype": _ST_DTYPES[geometry.dtype], "shape": shape,
                            "data_offsets": [begin, begin + nbytes]}
            spans.append((begin, nbytes))
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-(8 + len(encoded)) % 8)
        return cls(Path(), 8 + len(encoded), tuple(spans), struct.pack("<Q", len(encoded)) + encoded)

    @classmethod
    def from_header(cls, header, path, data_start, file_size, metadata, geometry, tokens):
        if header.pop("__metadata__", None) != metadata or set(header) != set(geometry.names()):
            raise ValueError("Cache artifact identity or layer list differs")
        shape = list(geometry.tensor_shape(tokens))
        nbytes = 2 * tokens * geometry.heads * geometry.head_dim * _DTYPE_SIZE
        spans = []
        for name in geometry.names():
            entry = header[name]
            begin, end = entry.get("data_offsets", (None, None))
            if (entry.get("dtype") != _ST_DTYPES[geometry.dtype] or entry.get("shape") != shape
                    or type(begin) is not int or end != begin + nbytes):
                raise ValueError("Cache tensor shape or dtype differs")
            spans.append((begin, nbytes))
        ordered = sorted(spans)
        if (ordered[0][0] != 0 or any(a + n != b for (a, n), (b, _) in zip(ordered, ordered[1:]))
                or data_start + ordered[-1][0] + nbytes != file_size):
            raise ValueError("Cache artifact data region is not complete")
        return cls(path, data_start, tuple(spans))


class ArtifactWriter:
    def __init__(self, handle, temp_path, final_path, layout):
        self._handle = handle
        self._temp_path = temp_path
        self._final_path = final_path
        self.layout = layout

    def fileno(self):
        return self._handle.fileno()

    def commit(self):
        self._handle.close()
        os.chmod(self._temp_path, 0o600)
        os.replace(self._temp_path, self._final_path)
        return self._final_path

    def abort(self):
        self._handle.close()
        self._temp_path.unlink(missing_ok=True)


def _full_pread(fd, view, offset):
    while len(view):
        count = os.preadv(fd, [view], offset)
        if count <= 0:
            raise OSError("Cache artifact ended early")
        view, offset = view[count:], offset + count


def _full_pwrite(fd, view, offset):
    while len(view):
        count = os.pwrite(fd, view, offset)
        view, offset = view[count:], offset + count


class PinnedTransfer:
    """Reusable page-locked host slots for overlapped artifact I/O.

    Loads read one layer per slot on background threads while the GPU copies
    and scatters the previous layers. Exports gather on the GPU, copy into a
    slot asynchronously and write it with pwrite. Slots are reused only after
    the CUDA event recorded for their last copy has completed.
    """

    def __init__(self, slot_bytes, device, *, slots=4, threads=3):
        from concurrent.futures import ThreadPoolExecutor
        import torch

        if type(slot_bytes) is not int or slot_bytes <= 0 or slots < 2 or threads < 1:
            raise ValueError("Pinned transfer needs a positive slot size and at least two slots")
        self._torch = torch
        self._device = torch.device(device)
        cuda = self._device.type == "cuda"
        self._slots = [torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=cuda) for _ in range(slots)]
        self._events = [None] * slots
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="sova-kv-io")
        self.slot_bytes = slot_bytes

    def _event(self):
        if self._device.type != "cuda":
            return None
        event = self._torch.cuda.Event()
        event.record()
        return event

    def _wait(self, slot):
        if self._events[slot] is not None:
            self._events[slot].synchronize()
            self._events[slot] = None

    def load(self, layout, layers, block_ids, geometry, tokens, *, after_layer=None):
        """Read each layer of the artifact and scatter it into its paged vLLM layer.

        after_layer(index, event) runs once a layer's copies are enqueued; the
        CUDA event (None on CPU) completes when that layer is in place.
        """
        dtype = getattr(self._torch, geometry.dtype)
        shape = geometry.tensor_shape(tokens)
        if len(layers) != len(layout.spans) or any(nbytes > self.slot_bytes for _, nbytes in layout.spans):
            raise ValueError("Cache artifact does not fit the pinned slots or layer list")
        count, pending = len(self._slots), {}

        def fill(slot, index):
            self._wait(slot)
            begin, nbytes = layout.spans[index]
            _full_pread(fd, memoryview(self._slots[slot].numpy())[:nbytes], layout.data_start + begin)

        fd = os.open(layout.path, os.O_RDONLY)
        try:
            for index in range(min(count, len(layers))):
                pending[index] = self._pool.submit(fill, index % count, index)
            for index, layer in enumerate(layers):
                slot = index % count
                pending.pop(index).result()
                _, nbytes = layout.spans[index]
                host = self._slots[slot][:nbytes].view(dtype).view(shape)
                write_pages(layer, block_ids, host.to(self._device, non_blocking=True))
                self._events[slot] = self._event()
                if after_layer is not None:
                    after_layer(index, self._events[slot])
                if index + count < len(layers):
                    pending[index + count] = self._pool.submit(fill, slot, index + count)
        except BaseException:
            for future in pending.values():
                future.cancel()
            raise
        finally:
            for future in list(pending.values()):
                try:
                    future.result()
                except Exception:
                    pass
            os.close(fd)

    def export(self, writer, layers, block_ids):
        """Gather each layer on the GPU and write it into a prepared artifact."""
        fd, layout, count = writer.fileno(), writer.layout, len(self._slots)
        pending = [None] * count

        def flush(slot, index):
            self._wait(slot)
            begin, nbytes = layout.spans[index]
            _full_pwrite(fd, memoryview(self._slots[slot].numpy())[:nbytes], layout.data_start + begin)

        try:
            for index, layer in enumerate(layers):
                slot = index % count
                if pending[slot] is not None:
                    pending[slot].result()
                row = read_pages(layer, block_ids)
                _, nbytes = layout.spans[index]
                if row.numel() * row.element_size() != nbytes or nbytes > self.slot_bytes:
                    raise ValueError("Exported layer does not match the artifact layout")
                self._slots[slot][:nbytes].view(row.dtype).view(row.shape).copy_(row, non_blocking=True)
                self._events[slot] = self._event()
                pending[slot] = self._pool.submit(flush, slot, index)
        finally:
            for future in pending:
                if future is not None:
                    future.result()

    def close(self):
        self._pool.shutdown(wait=True)


def _block_indices(layer, block_ids):
    import torch

    if (layer.ndim != 4 or not block_ids
            or len(set(block_ids)) != len(block_ids)
            or any(not 0 <= value < layer.shape[0] for value in block_ids)):
        raise ValueError("Expected distinct block IDs in a [blocks, heads, block_size, 2 * dim] KV layer")
    return torch.tensor(block_ids, dtype=torch.long, device=layer.device)


def read_pages(layer, block_ids):
    """Gather vLLM 0.34 pages [blocks, heads, block_size, K|V] as [2, tokens, heads, dim].

    vLLM 0.34 gives connectors the logical per-layer view [B, H, N, C] where C
    packs the key and the value of one head. The physical order follows the
    resolved layout (LBNHC for the NHD layout this connector requests).
    """
    import torch

    indices = _block_indices(layer, block_ids)
    pages = layer.index_select(0, indices)
    blocks, heads, block_size, packed = pages.shape
    tokens = pages.permute(0, 2, 1, 3).reshape(blocks * block_size, heads, packed)
    dim = packed // 2
    return torch.stack((tokens[..., :dim], tokens[..., dim:]))


def write_pages(layer, block_ids, row):
    """Scatter [2, tokens, heads, dim] into whole blocks of one paged vLLM 0.34 layer."""
    import torch

    indices = _block_indices(layer, block_ids)
    blocks, heads, block_size, packed = len(block_ids), layer.shape[1], layer.shape[2], layer.shape[3]
    if (tuple(row.shape) != (2, blocks * block_size, heads, packed // 2)
            or row.dtype != layer.dtype or packed % 2):
        raise ValueError("Cannot import a different block shape or dtype")
    row = row.to(device=layer.device)
    pages = torch.empty((blocks, block_size, heads, packed), dtype=layer.dtype, device=layer.device)
    dim = packed // 2
    pages[..., :dim] = row[0].view(blocks, block_size, heads, dim)
    pages[..., dim:] = row[1].view(blocks, block_size, heads, dim)
    layer.index_copy_(0, indices, pages.permute(0, 2, 1, 3))

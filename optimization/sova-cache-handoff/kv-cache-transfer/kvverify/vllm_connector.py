"""vLLM 0.34.0 V1 connector for single-host SOVA cache handoffs."""
from contextlib import nullcontext
from dataclasses import dataclass, field
from importlib.metadata import version
import logging
from pathlib import Path
import re
import threading
from time import perf_counter

import torch
from safetensors import SafetensorError
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec

from .vllm_handoff import (
    ArtifactRefused,
    CacheGeometry,
    CacheKey,
    CacheStore,
    PinnedTransfer,
    read_pages,
    write_pages,
)


logger = logging.getLogger("vllm.sova_cache_handoff")

_VLLM_VERSION = "0.34.0"
_ARTIFACT_ERRORS = (OSError, ValueError, SafetensorError, RuntimeError)
_TRANSFERS = ("baseline", "pinned", "layered")
_LAYER_WAIT_SECONDS = 120


class _LayeredLoad:
    """One step's background load; each layer has a host flag and a CUDA event."""

    def __init__(self, layers):
        self.ready = [threading.Event() for _ in range(layers)]
        self.events = [None] * layers
        self.thread = None
        self.failed = False



@dataclass(frozen=True)
class BlockTransfer:
    key: CacheKey
    blocks: tuple[int, ...]
    request_id: str = ""


def _failure_reason(error):
    return error.reason if isinstance(error, ArtifactRefused) else "load_error"


@dataclass
class SovaWorkerMetadata(KVConnectorWorkerMetadata):
    """Load failures seen by the worker this step, keyed by request ID."""

    failures: dict = field(default_factory=dict)

    def aggregate(self, other):
        return SovaWorkerMetadata({**self.failures, **other.failures})


@dataclass
class SovaMetadata(KVConnectorMetadata):
    loads: list[BlockTransfer] = field(default_factory=list)
    exports: list[BlockTransfer] = field(default_factory=list)


class SovaKVConnector(KVConnectorBase_V1):
    """Load ready prefixes and export complete native blocks after a forward.

    The mapper prepares translated artifacts separately from the GPU scheduler.
    Disable vLLM APC on receivers so translated state cannot populate its
    native prefix cache.
    """

    def __init__(self, vllm_config, role, kv_cache_config):
        if version("vllm").split("+", 1)[0] != _VLLM_VERSION:
            raise ValueError(f"SovaKVConnector requires vLLM {_VLLM_VERSION}")
        super().__init__(vllm_config, role, kv_cache_config)
        config = self._kv_transfer_config
        extra = config.kv_connector_extra_config
        self._can_export = config.is_kv_producer
        self._can_load = config.is_kv_consumer
        if self._can_load and (vllm_config.cache_config.enable_prefix_caching
                               or config.kv_load_failure_policy != "recompute"):
            raise ValueError("SOVA receivers require disabled prefix caching and recompute on load failure")
        parallel = vllm_config.parallel_config
        if (any(getattr(parallel, field, 1) != 1 for field in (
                "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
                "decode_context_parallel_size", "prefill_context_parallel_size"))
                or vllm_config.speculative_config is not None
                or vllm_config.scheduler_config.async_scheduling):
            raise ValueError("SOVA expects one worker per model with synchronous scheduling")

        model = vllm_config.model_config
        groups = kv_cache_config.kv_cache_groups
        if (model.hf_text_config.model_type != "qwen3"
                or len(groups) != 1 or not groups[0].enable_kv_transfer
                or type(groups[0].kv_cache_spec) is not FullAttentionSpec):
            raise ValueError("SOVA expects one dense Qwen3 full-attention KV group")
        if Path(model.model).resolve() != Path(extra["checkpoint"]).resolve():
            raise ValueError("vLLM must serve the exact local checkpoint in the connector config")
        spec = groups[0].kv_cache_spec
        self._block_size = spec.block_size
        self._num_blocks = kv_cache_config.num_blocks
        layer_numbers = {}
        for name in groups[0].layer_names:
            match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
            if match is None or int(match[1]) in layer_numbers:
                raise ValueError("Could not identify unique Qwen3 layer indices")
            layer_numbers[int(match[1])] = name
        if sorted(layer_numbers) != list(range(len(layer_numbers))):
            raise ValueError("Qwen3 KV layers must start at zero and be contiguous")
        self._layers = tuple(layer_numbers[index] for index in range(len(layer_numbers)))
        self._geometry = CacheGeometry(spec.num_kv_heads, spec.head_size, len(self._layers),
                                       str(spec.dtype).removeprefix("torch."))
        if spec.head_size_v != spec.head_size:
            raise ValueError("SOVA expects matching key and value head sizes")
        self._scope = extra["scope"]
        self._model_sha = extra["model_sha256"]
        self._tokenizer_sha = extra["tokenizer_sha256"]
        self._mapper_sha = extra.get("mapper_sha256", "")
        CacheKey.from_tokens(self._scope, "config-check", (0,), self._model_sha,
                             self._tokenizer_sha, self._mapper_sha)
        self._max_tokens = extra.get("max_prefix_tokens", 8192)
        if type(self._max_tokens) is not int or self._max_tokens < self._block_size:
            raise ValueError("max_prefix_tokens must allow at least one KV block")
        self._store = CacheStore(extra["cache_directory"], ttl_seconds=extra.get("ttl_seconds", 900))
        self._transfer_mode = extra.get("transfer", "layered")
        if self._transfer_mode not in _TRANSFERS:
            raise ValueError(f"transfer must be one of {_TRANSFERS}")
        self._max_cache_bytes = extra.get("max_cache_bytes")
        if self._max_cache_bytes is not None and (type(self._max_cache_bytes) is not int
                                                  or self._max_cache_bytes < 0):
            raise ValueError("max_cache_bytes must be a nonnegative integer")
        self._timing = extra.get("timing", False) is True
        self._pinned = None
        self._side_stream = None
        self._layered = None

        self._loads = {}
        self._outcomes = {}
        self._exports = {}
        self._attempted = set()
        self._invalid_blocks = set()
        self._failures = {}
        self._cache_layers = {}

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return "NHD"

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config):
        return False

    @property
    def requires_kv_delivery(self):
        return False

    @staticmethod
    def _requested_op(request):
        transfer = request.kv_transfer_params
        params = transfer.get("sova") if isinstance(transfer, dict) else None
        return params.get("op") if isinstance(params, dict) else None

    def _key(self, request, op):
        return self._key_or_reason(request, op)[0]

    def _key_or_reason(self, request, op):
        """Return (key, None) or (None, reason) for a request asking for op."""
        transfer = request.kv_transfer_params
        params = transfer.get("sova") if isinstance(transfer, dict) else None
        if not isinstance(params, dict) or params.get("op") != op:
            return None, "not_requested"
        if request.cache_salt != self._scope:
            return None, "scope"
        if (request.mm_features or request.lora_request is not None
                or request.prompt_embeds is not None or request.sampling_params is None
                or request.sampling_params.prompt_logprobs is not None):
            return None, "unsupported_request"
        tokens = request.prompt_token_ids or []
        count = params.get("prefix_tokens")
        if (type(count) is not int or not 0 < count < len(tokens)
                or count > self._max_tokens or count % self._block_size):
            return None, "prefix_length"
        try:
            return CacheKey.from_tokens(self._scope, params.get("id"), tokens[:count],
                                        self._model_sha, self._tokenizer_sha,
                                        self._mapper_sha if op == "load" else ""), None
        except ValueError:
            return None, "invalid_id"

    def _record_miss(self, request, reason):
        self._outcomes[request.request_id] = {"op": "load", "status": "miss", "reason": reason}
        logger.info("SOVA load miss reason=%s request_id=%s", reason, request.request_id)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if request.request_id in self._attempted:
            return 0, False
        if self._requested_op(request) != "load":
            return 0, False
        if not self._can_load:
            self._record_miss(request, "not_a_receiver")
            return 0, False
        if num_computed_tokens:
            self._record_miss(request, "already_computed")
            return 0, False
        key, reason = self._key_or_reason(request, "load")
        if key is None:
            self._record_miss(request, reason)
            return 0, False
        refusal = self._store.check(key, self._geometry)
        if refusal is not None:
            self._record_miss(request, refusal)
            return 0, False
        self._outcomes[request.request_id] = {"op": "load", "status": "hit", "tokens": key.tokens}
        return key.tokens, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        request_id = request.request_id
        if num_external_tokens:
            key = self._key(request, "load")
            if key is None or key.tokens != num_external_tokens:
                raise ValueError("vLLM allocated a different external prefix length")
            self._loads[request_id] = BlockTransfer(key, self._prefix_blocks(blocks.get_block_ids(), key),
                                                    request_id)
            self._attempted.add(request_id)
        elif self._can_export and self._requested_op(request) == "export":
            key, reason = self._key_or_reason(request, "export")
            if key is not None:
                self._exports[request_id] = key
                self._outcomes[request_id] = {"op": "export", "status": "pending", "tokens": key.tokens}
            else:
                self._outcomes[request_id] = {"op": "export", "status": "rejected", "reason": reason}

    def _prefix_blocks(self, groups, key):
        count = key.tokens // self._block_size
        if len(groups) != 1 or len(groups[0]) < count:
            raise ValueError("vLLM did not allocate enough blocks for the requested prefix")
        return tuple(groups[0][:count])

    def build_connector_meta(self, scheduler_output):
        cached = scheduler_output.scheduled_cached_reqs
        starts = dict(zip(cached.req_ids, cached.num_computed_tokens))
        starts.update((row.req_id, row.num_computed_tokens) for row in scheduler_output.scheduled_new_reqs)
        block_state = scheduler_output.kv_connector_block_state
        meta = SovaMetadata()
        for request_id, scheduled in scheduler_output.num_scheduled_tokens.items():
            load = self._loads.pop(request_id, None)
            if load is not None:
                meta.loads.append(load)
            elif (key := self._exports.get(request_id)) is not None:
                if starts[request_id] + scheduled < key.tokens:
                    continue
                groups = block_state.get_block_ids(request_id) if block_state is not None else None
                if groups is not None:
                    meta.exports.append(BlockTransfer(key, self._prefix_blocks(groups, key)))
                    self._exports.pop(request_id)
                    self._outcomes[request_id]["status"] = "scheduled"
        return meta

    def update_connector_output(self, connector_output):
        """Turn a worker-side load failure into an explicit miss for the client."""
        meta = connector_output.kv_connector_worker_meta
        for request_id, reason in (meta.failures.items() if isinstance(meta, SovaWorkerMetadata) else ()):
            outcome = self._outcomes.get(request_id)
            if outcome is not None and outcome.get("op") == "load":
                self._outcomes[request_id] = {"op": "load", "status": "miss", "reason": reason,
                                              "fallback": "recompute"}
                logger.info("SOVA load miss reason=%s request_id=%s fallback=recompute", reason, request_id)

    def build_connector_worker_meta(self):
        failures, self._failures = self._failures, {}
        return SovaWorkerMetadata(failures) if failures else None

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config):
        # Layered loads wait per layer inside the forward; that must run outside a captured graph.
        return extra_config.get("transfer", "layered") == "layered"

    def request_finished(self, request, block_ids):
        """Return the SOVA outcome in the response's kv_transfer_params."""
        self._loads.pop(request.request_id, None)
        self._exports.pop(request.request_id, None)
        self._attempted.discard(request.request_id)
        outcome = self._outcomes.pop(request.request_id, None)
        return False, ({"sova": outcome} if outcome is not None else None)

    def register_kv_caches(self, kv_caches):
        # vLLM 0.34 passes the logical per-layer view [blocks, heads, block_size, K|V].
        shape = (self._num_blocks, self._geometry.heads, self._block_size, 2 * self._geometry.head_dim)
        for name in self._layers:
            layer = kv_caches[name]
            if tuple(layer.shape) != shape or str(layer.dtype) != f"torch.{self._geometry.dtype}":
                raise ValueError(f"Unexpected vLLM KV layout for {name}: {tuple(layer.shape)}, "
                                 f"expected {shape} [blocks, heads, block_size, K|V]")
        self._cache_layers = {name: kv_caches[name] for name in self._layers}
        self._layer_index = {name: index for index, name in enumerate(self._layers)}
        if self._transfer_mode in ("pinned", "layered"):
            first = self._cache_layers[self._layers[0]]
            slot = 2 * self._max_tokens * self._geometry.heads * self._geometry.head_dim * first.element_size()
            self._pinned = PinnedTransfer(slot, first.device)
            if self._transfer_mode == "layered" and first.device.type == "cuda":
                self._side_stream = torch.cuda.Stream(first.device)

    def _layer_list(self):
        return [self._cache_layers[name] for name in self._layers]

    def _elapsed_ms(self, started):
        if self._timing and torch.cuda.is_available():
            torch.cuda.synchronize()
        return (perf_counter() - started) * 1_000

    @torch.inference_mode()
    def start_load_kv(self, forward_context, **kwargs):
        if not self.has_connector_metadata():
            return
        loads = self._get_connector_metadata().loads
        if self._transfer_mode == "layered" and loads:
            self._start_layered(loads)
            return
        for transfer in loads:
            started = perf_counter()
            try:
                hash_ms = 0.0
                if self._pinned is not None:
                    layout = self._store.layout(transfer.key, self._geometry)
                    self._pinned.load(layout, self._layer_list(), transfer.blocks, self._geometry,
                                      transfer.key.tokens)
                    hash_ms = self._pinned.last_hash_seconds * 1_000
                else:
                    rows = self._store.read(transfer.key, self._geometry)
                    for name, row in zip(self._layers, rows):
                        write_pages(self._cache_layers[name], transfer.blocks, row)
                logger.info("SOVA loaded %d external KV tokens transfer=%s ms=%.2f hash_ms=%.2f handoff_id=%s",
                            transfer.key.tokens, self._transfer_mode, self._elapsed_ms(started), hash_ms,
                            transfer.key.handoff_id)
            except _ARTIFACT_ERRORS as error:
                self._load_failed(transfer, error)

    def _load_failed(self, transfer, error):
        reason = _failure_reason(error)
        self._invalid_blocks.update(transfer.blocks)
        if transfer.request_id:
            self._failures[transfer.request_id] = reason
        logger.warning("SOVA cache load failed reason=%s (%s); vLLM will recompute handoff_id=%s",
                       reason, type(error).__name__, transfer.key.handoff_id)

    def _start_layered(self, loads):
        """Load in a background thread on a side stream; the forward waits per layer."""
        state = _LayeredLoad(len(self._layers))
        layers = self._layer_list()
        remaining = [len(loads)] * len(self._layers)
        cuda = self._side_stream is not None
        ready_on_main = None
        if cuda:
            # Blocks zeroed earlier on the main stream must be cleared before we write them.
            ready_on_main = torch.cuda.Event()
            ready_on_main.record()

        def finished_layer(index, event):
            state.events[index] = event
            remaining[index] -= 1
            if remaining[index] == 0:
                state.ready[index].set()

        def work():
            started = perf_counter()
            try:
                if cuda:
                    torch.cuda.set_device(layers[0].device)
                    self._side_stream.wait_event(ready_on_main)
                for transfer in loads:
                    try:
                        with torch.inference_mode(), (torch.cuda.stream(self._side_stream) if cuda
                                                      else nullcontext()):
                            layout = self._store.layout(transfer.key, self._geometry)
                            self._pinned.load(layout, layers, transfer.blocks, self._geometry,
                                              transfer.key.tokens, after_layer=finished_layer)
                        if self._timing and cuda:
                            self._side_stream.synchronize()
                        logger.info("SOVA loaded %d external KV tokens transfer=layered ms=%.2f hash_ms=%.2f "
                                    "handoff_id=%s", transfer.key.tokens, (perf_counter() - started) * 1_000,
                                    self._pinned.last_hash_seconds * 1_000, transfer.key.handoff_id)
                    except _ARTIFACT_ERRORS as error:
                        state.failed = True
                        self._load_failed(transfer, error)
            finally:
                for flag in state.ready:
                    flag.set()

        state.thread = threading.Thread(target=work, name="sova-kv-layered", daemon=True)
        self._layered = state
        state.thread.start()

    def _finish_layered(self):
        state, self._layered = self._layered, None
        if state is not None and state.thread is not None:
            state.thread.join()
            if self._side_stream is not None:
                torch.cuda.current_stream().wait_stream(self._side_stream)

    def get_block_ids_with_load_errors(self):
        self._finish_layered()
        errors, self._invalid_blocks = self._invalid_blocks, set()
        return errors

    def wait_for_layer_load(self, layer_name):
        state = self._layered
        index = self._layer_index.get(layer_name) if state is not None else None
        if index is None:
            return
        if not state.ready[index].wait(_LAYER_WAIT_SECONDS):
            logger.warning("SOVA layer %s did not load in time; vLLM will recompute", layer_name)
            for transfer in self._get_connector_metadata().loads:
                self._invalid_blocks.update(transfer.blocks)
                if transfer.request_id:
                    self._failures[transfer.request_id] = "timeout"
            return
        event = state.events[index]
        if event is not None and not state.failed:
            torch.cuda.current_stream().wait_event(event)

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    @torch.inference_mode()
    def wait_for_save(self):
        self._finish_layered()
        if not self.has_connector_metadata():
            return
        for transfer in self._get_connector_metadata().exports:
            started = perf_counter()
            try:
                if self._pinned is not None:
                    writer = self._store.create_writer(transfer.key, self._geometry)
                    try:
                        digests = self._pinned.export(writer, self._layer_list(), transfer.blocks)
                    except BaseException:
                        writer.abort()
                        raise
                    writer.commit(digests)
                else:
                    rows = tuple(read_pages(self._cache_layers[name], transfer.blocks).cpu()
                                 for name in self._layers)
                    self._store.put(transfer.key, self._geometry, rows)
                logger.info("SOVA exported %d native KV tokens transfer=%s ms=%.2f hash_ms=%.2f handoff_id=%s",
                            transfer.key.tokens, self._transfer_mode, self._elapsed_ms(started),
                            self._pinned.last_hash_seconds * 1_000 if self._pinned is not None else 0.0,
                            transfer.key.handoff_id)
                if self._max_cache_bytes is not None:
                    self._store.prune(self._max_cache_bytes)
            except _ARTIFACT_ERRORS as error:
                logger.warning("SOVA cache export failed (%s) handoff_id=%s",
                               type(error).__name__, transfer.key.handoff_id)

    def shutdown(self):
        self._finish_layered()
        if self._pinned is not None:
            self._pinned.close()

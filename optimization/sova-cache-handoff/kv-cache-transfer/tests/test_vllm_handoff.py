"""Connector lifecycle and mapper tests with CPU pages and a vLLM interface double."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kvverify.vllm_handoff import CacheGeometry, CacheKey, CacheStore, read_pages


class ConnectorBase:
    def __init__(self, vllm_config, role, kv_cache_config):
        self._kv_transfer_config = vllm_config.kv_transfer_config
        self.metadata = None

    def has_connector_metadata(self):
        return self.metadata is not None

    def _get_connector_metadata(self):
        return self.metadata


class AttentionSpec(SimpleNamespace):
    pass


def connector_type():
    name = "kvverify._vllm_connector_fixture"
    path = Path(__file__).resolve().parents[1] / "kvverify" / "vllm_connector.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        name: module,
        "vllm.distributed.kv_transfer.kv_connector.v1.base": SimpleNamespace(
            KVConnectorBase_V1=ConnectorBase, KVConnectorMetadata=object, KVConnectorWorkerMetadata=object),
        "vllm.v1.kv_cache_interface": SimpleNamespace(FullAttentionSpec=AttentionSpec),
    }):
        spec.loader.exec_module(module)
    module.version = lambda package: "0.34.0"
    return module.SovaKVConnector


@unittest.skipUnless(os.environ.get("KVVERIFY_TORCH_SMOKE") == "1", "Explicit tiny Torch fixtures")
class VllmHandoffTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.store = CacheStore(self.root.name)
        self.layer_names = ("model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn")
        self.geometry = CacheGeometry(1, 4, 2, "float16")

    def engine(self, *, producer=False, consumer=False, **extra):
        import torch

        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"scope": "tenant-a", "checkpoint": "/models/test",
                                           "model_sha256": "a" * 64, "tokenizer_sha256": "b" * 64,
                                           "cache_directory": self.root.name, **extra},
                is_kv_producer=producer, is_kv_consumer=consumer, kv_load_failure_policy="recompute",
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            parallel_config=SimpleNamespace(),
            speculative_config=None,
            scheduler_config=SimpleNamespace(async_scheduling=False),
            model_config=SimpleNamespace(model="/models/test", hf_text_config=SimpleNamespace(model_type="qwen3")),
        )
        spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=4, head_size_v=4, dtype=torch.float16)
        groups = [SimpleNamespace(kv_cache_spec=spec, layer_names=self.layer_names[::-1], enable_kv_transfer=True)]
        return connector_type()(config, None, SimpleNamespace(kv_cache_groups=groups, num_blocks=8))

    @staticmethod
    def request(op, *, scope="tenant-a", tokens=(1, 2, 3, 4, 5), request_id="req"):
        return SimpleNamespace(
            request_id=request_id, cache_salt=scope, mm_features=[], lora_request=None, prompt_embeds=None,
            sampling_params=SimpleNamespace(prompt_logprobs=None), prompt_token_ids=tokens,
            kv_transfer_params={"sova": {"op": op, "id": "handoff", "prefix_tokens": 4}},
        )

    @staticmethod
    def step(request_id, start, count, blocks, *, new):
        cached = SimpleNamespace(req_ids=[] if new else [request_id], num_computed_tokens=[] if new else [start])
        added = [SimpleNamespace(req_id=request_id, num_computed_tokens=start)] if new else []
        return SimpleNamespace(scheduled_new_reqs=added, scheduled_cached_reqs=cached,
                               num_scheduled_tokens={request_id: count},
                               kv_connector_block_state=SimpleNamespace(get_block_ids=lambda _: (blocks,)))

    @staticmethod
    def receive(target, request_id, timeout=10):
        """One engine step after the background load: (finished ids, invalid blocks) of that pass.

        vLLM requires failed blocks no later than the pass that reports the request finished.
        """
        import time

        deadline = time.time() + timeout
        while time.time() < deadline:
            _, finished = target.get_finished(set())
            errors = target.get_block_ids_with_load_errors()
            if finished:
                return finished, errors
            if errors:
                raise AssertionError("Load errors reported before the request finished receiving")
            time.sleep(0.01)
        raise AssertionError(f"{request_id} never finished receiving")

    @staticmethod
    def pages(values):
        """A vLLM 0.34 layer view: logical [B, H, N, K|V] over physical [B, N, H, K|V] (LBNHC)."""
        return values.reshape(8, 2, 1, 8).permute(0, 2, 1, 3)

    def test_rejects_the_pre_034_block_layout(self):
        import torch

        engine = self.engine(producer=True)
        old = {name: torch.zeros((8, 2, 2, 1, 4), dtype=torch.float16) for name in self.layer_names}
        with self.assertRaisesRegex(ValueError, "Unexpected vLLM KV layout"):
            engine.register_kv_caches(old)

    def test_pages_round_trip_keys_and_values(self):
        import torch

        from kvverify.vllm_handoff import write_pages

        layer = self.pages(torch.arange(128, dtype=torch.float16))
        row = read_pages(layer, [3, 1])
        self.assertEqual(tuple(row.shape), (2, 4, 1, 4))
        # Token 0 of block 3 holds K then V for head 0 in its packed last dimension.
        torch.testing.assert_close(row[0, 0, 0], layer[3, 0, 0, :4])
        torch.testing.assert_close(row[1, 0, 0], layer[3, 0, 0, 4:])
        torch.testing.assert_close(row[0, 3, 0], layer[1, 0, 1, :4])
        target = self.pages(torch.zeros(128, dtype=torch.float16))
        write_pages(target, [6, 0], row)
        torch.testing.assert_close(read_pages(target, [6, 0]), row)
        torch.testing.assert_close(target[6], layer[3])
        self.assertEqual(int(torch.count_nonzero(target[1])), 0)

    def test_chunked_native_export_receiving_blocks_and_recompute(self):
        for transfer in ("baseline", "pinned", "layered"):
            with self.subTest(transfer=transfer):
                self.root = tempfile.TemporaryDirectory()
                self.addCleanup(self.root.cleanup)
                self._export_and_load(transfer)

    def _export_and_load(self, transfer):
        import torch

        source_layers = {name: self.pages(torch.arange(128, dtype=torch.float16) + i)
                         for i, name in enumerate(self.layer_names)}
        target_layers = {name: self.pages(torch.zeros(128, dtype=torch.float16)) for name in self.layer_names}
        source = self.engine(producer=True, transfer=transfer)
        target = self.engine(consumer=True, transfer=transfer)
        source.register_kv_caches(source_layers)
        target.register_kv_caches(target_layers)

        export = self.request("export")
        source.update_state_after_alloc(export, None, 0)
        source.metadata = source.build_connector_meta(self.step("req", 0, 2, [2], new=True))
        self.assertEqual(source.metadata.exports, [])
        source.metadata = source.build_connector_meta(self.step("req", 2, 3, [2, 5, 6], new=False))
        source.wait_for_save()
        self.assertEqual(source.request_finished(export, [])[1],
                         {"sova": {"op": "export", "status": "scheduled", "tokens": 4}})

        receive = self.request("load")
        # Loads are asynchronous, so a failed load is undone before the worker runs the request.
        self.assertEqual(target.get_num_new_matched_tokens(receive, 0), (4, True))
        for request, reason in ((self.request("load", scope="tenant-b", request_id="scope"), "scope"),
                                (self.request("load", tokens=(1, 99, 3, 4, 5), request_id="hash"), "no_artifact")):
            with self.assertLogs("vllm.sova_cache_handoff", level="INFO") as logs:
                self.assertEqual(target.get_num_new_matched_tokens(request, 0), (0, False))
            self.assertIn(f"SOVA load miss reason={reason}", logs.output[0])
            self.assertEqual(target.request_finished(request, [])[1],
                             {"sova": {"op": "load", "status": "miss", "reason": reason}})
        blocks = SimpleNamespace(get_block_ids=lambda: ([1, 4, 7],))
        target.update_state_after_alloc(receive, blocks, 4)
        # The waiting request is not scheduled this step, but its load is in the metadata.
        waiting = self.step("other", 0, 1, [0], new=True)
        target.metadata = target.build_connector_meta(waiting)
        self.assertEqual([load.request_id for load in target.metadata.loads], ["req"])
        target.start_load_kv(None)
        self.assertEqual(self.receive(target, "req"), ({"req"}, set()))
        for name in self.layer_names:
            torch.testing.assert_close(read_pages(target_layers[name], [1, 4]), read_pages(source_layers[name], [2, 5]))
            self.assertEqual(int(torch.count_nonzero(target_layers[name][7])), 0)
        self.assertEqual(target.request_finished(receive, [])[1],
                         {"sova": {"op": "load", "status": "hit", "tokens": 4}})

        retry = self.request("load", request_id="retry")
        target.update_state_after_alloc(retry, blocks, 4)
        target.metadata = target.build_connector_meta(waiting)
        target._store.path(target.metadata.loads[0].key).unlink()
        with self.assertLogs("vllm.sova_cache_handoff", level="WARNING"):
            target.start_load_kv(None)
            finished, errors = self.receive(target, "retry")
        self.assertEqual((finished, errors), ({"retry"}, {1, 4}))
        self.assertEqual(target.get_block_ids_with_load_errors(), set())
        self.assertEqual(target.get_num_new_matched_tokens(retry, 0), (0, False))
        self.assertEqual(target.build_connector_worker_meta().failures, {"retry": "no_artifact"})
        self.assertIsNone(target.build_connector_worker_meta())
        target.request_finished(retry, [])
        self.assertNotIn("retry", target._attempted)

        # A tampered layer passes the header check but is refused while loading.
        for damage in ("zero", "flip"):
            source.update_state_after_alloc(export, None, 0)
            source.metadata = source.build_connector_meta(self.step("req", 0, 5, [2, 5, 6], new=True))
            source.wait_for_save()
            source.request_finished(export, [])
            layout = target._store.layout(CacheKey.from_tokens("tenant-a", "handoff", (1, 2, 3, 4),
                                                               "a" * 64, "b" * 64), self.geometry)
            begin, nbytes = layout.spans[1]
            with open(layout.path, "r+b") as stream:
                stream.seek(layout.data_start + begin)
                data = bytearray(stream.read(nbytes))
                data = bytearray(nbytes) if damage == "zero" else bytes([data[0] ^ 1]) + data[1:]
                stream.seek(layout.data_start + begin)
                stream.write(data)
            tampered = self.request("load", request_id=f"tampered-{damage}")
            self.assertEqual(target.get_num_new_matched_tokens(tampered, 0), (4, True))
            target.update_state_after_alloc(tampered, blocks, 4)
            target.metadata = target.build_connector_meta(waiting)
            with self.assertLogs("vllm.sova_cache_handoff", level="WARNING") as logs:
                target.start_load_kv(None)
                finished, errors = self.receive(target, tampered.request_id)
            self.assertIn("reason=checksum", logs.output[0])
            # Reported in the same pass as the finished receive, so vLLM resets the waiting
            # request to zero computed tokens before the worker ever runs it.
            self.assertEqual((finished, errors), ({tampered.request_id}, {1, 4}))
            # After the reset vLLM asks again; the connector must not load a second time.
            self.assertEqual(target.get_num_new_matched_tokens(tampered, 0), (0, False))
            meta = target.build_connector_worker_meta()
            self.assertEqual(meta.failures, {tampered.request_id: "checksum"})
            target.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
            self.assertEqual(target.request_finished(tampered, [])[1],
                             {"sova": {"op": "load", "status": "miss", "reason": "checksum",
                                       "fallback": "recompute"}})

    def test_old_unchecked_and_tampered_artifacts_are_refused(self):
        import json
        import struct

        import torch
        from safetensors.torch import save_file

        from kvverify.vllm_handoff import ArtifactRefused, PinnedTransfer

        key = CacheKey.from_tokens("tenant-a", "handoff", (1, 2, 3, 4), "a" * 64, "b" * 64)
        rows = tuple(torch.arange(32, dtype=torch.float16).reshape(2, 4, 1, 4) + i for i in range(2))
        self.assertEqual(self.store.check(key, self.geometry), "no_artifact")
        # A sova-kv-v1 artifact from before checksums existed.
        identity = self.store._identity(key, self.geometry)
        save_file(dict(zip(self.geometry.names(), rows)), str(self.store.path(key)),
                  metadata={**identity, "format": "sova-kv-v1"})
        self.assertEqual(self.store.check(key, self.geometry), "format")
        with self.assertRaises(ArtifactRefused) as refused:
            self.store.read(key, self.geometry)
        self.assertEqual(refused.exception.reason, "format")
        # Written without digests: readable only on explicit request.
        self.store.put(key, self.geometry, rows, checksum="none")
        self.assertEqual(self.store.check(key, self.geometry), "checksum")
        self.assertIsNone(self.store.check(key, self.geometry, require_checksum=False))
        for algorithm in ("sha256", "blake3"):
            self.store.put(key, self.geometry, rows, checksum=algorithm)
            self.assertIsNone(self.store.check(key, self.geometry))
            for row, expected in zip(self.store.read(key, self.geometry), rows):
                torch.testing.assert_close(row, expected)
            layout = self.store.layout(key, self.geometry)
            self.assertEqual(layout.checksum, algorithm)
            with open(layout.path, "r+b") as stream:
                stream.seek(layout.data_start + layout.spans[0][0] + 3)
                stream.write(b"\x7f")
            self.assertIsNone(self.store.check(key, self.geometry))  # header only
            with self.assertRaises(ArtifactRefused) as refused:
                self.store.read(key, self.geometry)
            self.assertEqual(refused.exception.reason, "checksum")
            pinned = PinnedTransfer(256, "cpu", slots=2, threads=2)
            self.addCleanup(pinned.close)
            targets = [self.pages(torch.zeros(128, dtype=torch.float16)) for _ in range(2)]
            with self.assertRaises(ArtifactRefused) as refused:
                pinned.load(layout, targets, [0, 3], self.geometry, 4)
            self.assertEqual(refused.exception.reason, "checksum")
        # Edited digests in the header are refused as malformed.
        with open(self.store.path(key), "rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(length))
        header["__metadata__"]["checksums"] = json.dumps(["x"] * 2)
        encoded = json.dumps(header).encode()
        with open(self.store.path(key), "r+b") as stream:
            data = stream.read()[8 + length:]
            stream.seek(0)
            stream.truncate()
            stream.write(struct.pack("<Q", len(encoded)) + encoded + data)
        self.assertEqual(self.store.check(key, self.geometry), "checksum")

    def test_unfinished_writer_header_never_verifies(self):
        import torch

        from kvverify.vllm_handoff import ArtifactRefused, PinnedTransfer

        key = CacheKey.from_tokens("tenant-a", "handoff", (1, 2, 3, 4), "a" * 64, "b" * 64)
        layers = [self.pages(torch.arange(128, dtype=torch.float16) * (i + 1)) for i in range(2)]
        pinned = PinnedTransfer(256, "cpu", slots=2, threads=2)
        self.addCleanup(pinned.close)
        writer = self.store.create_writer(key, self.geometry)
        pinned.export(writer, layers, [5, 2])
        writer.commit()  # provisional zero digests left in place
        with self.assertRaises(ArtifactRefused) as refused:
            self.store.read(key, self.geometry)
        self.assertEqual(refused.exception.reason, "checksum")

    def test_loads_never_wait_inside_the_forward(self):
        # Loads finish before the request is scheduled, so nothing waits per layer and
        # full CUDA graphs need no piecewise split for this connector.
        connector = connector_type()
        self.assertNotIn("requires_piecewise_for_cudagraph", vars(connector))
        engine = self.engine(consumer=True)
        self.assertIsNone(engine.wait_for_layer_load("model.layers.0.self_attn.attn"))

    def test_pinned_writer_and_safetensors_reader_agree(self):
        import torch

        from kvverify.vllm_handoff import PinnedTransfer

        key = CacheKey.from_tokens("tenant-a", "handoff", (1, 2, 3, 4), "a" * 64, "b" * 64)
        layers = [self.pages(torch.arange(128, dtype=torch.float16) * (i + 1)) for i in range(2)]
        pinned = PinnedTransfer(256, "cpu", slots=2, threads=2)
        self.addCleanup(pinned.close)
        writer = self.store.create_writer(key, self.geometry)
        writer.commit(pinned.export(writer, layers, [5, 2]))
        self.assertTrue(self.store.available(key, self.geometry))
        for row, layer in zip(self.store.read(key, self.geometry), layers):
            torch.testing.assert_close(row, read_pages(layer, [5, 2]))
        # And the pinned reader loads a file written by safetensors.
        other = CacheKey.from_tokens("tenant-a", "other", (1, 2, 3, 4), "a" * 64, "b" * 64)
        self.store.put(other, self.geometry, tuple(read_pages(layer, [1, 7]) for layer in layers))
        targets = [self.pages(torch.zeros(128, dtype=torch.float16)) for _ in range(2)]
        pinned.load(self.store.layout(other, self.geometry), targets, [0, 3], self.geometry, 4)
        for target, layer in zip(targets, layers):
            torch.testing.assert_close(read_pages(target, [0, 3]), read_pages(layer, [1, 7]))
        with open(self.store.path(other), "r+b") as stream:
            stream.truncate(stream.seek(0, 2) - 2)
        with self.assertRaisesRegex(ValueError, "data region"):
            self.store.layout(other, self.geometry)

    def test_prune_removes_expired_then_oldest(self):
        import time

        import torch

        rows = tuple(torch.zeros((2, 4, 1, 4), dtype=torch.float16) for _ in range(2))
        paths = []
        for index in range(3):
            key = CacheKey.from_tokens("tenant-a", f"h{index}", (1, 2, 3, 4), "a" * 64, "b" * 64)
            paths.append(self.store.put(key, self.geometry, rows))
            os.utime(paths[-1], (time.time() - 10 + index, time.time() - 10 + index))
        size = paths[0].stat().st_size
        self.assertEqual(self.store.prune(2 * size), size)
        self.assertEqual([path.exists() for path in paths], [False, True, True])
        os.utime(paths[1], (time.time() - 10_000, time.time() - 10_000))
        self.assertEqual(self.store.prune(), size)
        self.assertEqual([path.exists() for path in paths], [False, False, True])

    def test_mapped_artifact_has_correct_target_geometry_and_native_head(self):
        import torch
        from transformers import Qwen3Config

        from kvverify.affine_cache import AffineCacheMapper
        from kvverify.continuation_pilot import MultiDonorMapper
        from kvverify.vllm_map import Checkpoint, VllmCacheMapper

        directory = Path(self.root.name)
        cfg = Qwen3Config(hidden_size=16, num_attention_heads=4, num_key_value_heads=1, head_dim=4)
        source = Checkpoint(directory, "a" * 64, "b" * 64, CacheGeometry(1, 4, 1, "float16"), cfg)
        target = Checkpoint(directory, "c" * 64, "b" * 64, self.geometry, cfg)
        manifest = {"source_geometry": [1, 4, 1], "target_geometry": [1, 4, 2], "source_layers": [0, 0],
                    "head_mixing": True, "source_sha256": source.sha256, "target_sha256": target.sha256,
                    "tokenizer_sha256": source.tokenizer_sha256}
        affine = AffineCacheMapper(manifest)
        with torch.no_grad():
            affine.weight.copy_(torch.eye(4).expand_as(affine.weight))
            affine.bias.zero_()
        affine_dir, residual_dir = directory / "affine", directory / "residual"
        affine.manifest = affine.save(affine_dir)
        MultiDonorMapper(affine, rank=2, donors=1).save(residual_dir, {})

        tokens = (1, 2, 3, 4)
        src_key = CacheKey.from_tokens("tenant-a", "handoff", tokens, source.sha256, source.tokenizer_sha256)
        row = torch.arange(32, dtype=torch.float16).reshape(2, 4, 1, 4) / 32
        self.store.put(src_key, source.geometry, (row,))
        head_key = CacheKey.from_tokens("tenant-a", "handoff", tokens[:2], target.sha256, target.tokenizer_sha256)
        native = torch.full((2, 2, 1, 4), 7, dtype=torch.float16)
        self.store.put(head_key, target.geometry, (native, native.clone()))
        for bundle in (None, residual_dir):
            with self.subTest(residual=bundle is not None):
                mapper = VllmCacheMapper(source, target, affine_dir, residual_dir=bundle, native_head_tokens=2)
                key = mapper.prepare(self.store, "tenant-a", "handoff", tokens)
                self.assertEqual(key.model_sha256, target.sha256)
                self.assertEqual(key.mapper_sha256, mapper.sha256)
                for mapped in self.store.read(key, target.geometry):
                    torch.testing.assert_close(mapped[:, :2], native, atol=0, rtol=0)
                    torch.testing.assert_close(mapped[:, 2:], row[:, 2:])

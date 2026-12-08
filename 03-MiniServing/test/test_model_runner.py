import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import EngineConfig
from engine import PagedKVCache, Request, ScheduledChunk
from engine.model_runner import ModelRunner
from model.gpt2 import modeling as baseline


config = EngineConfig(
    num_layers=12,
    hidden_size=768,
    block_size=4,
    num_blocks=128,
    max_model_len=128,
    max_batch_tokens=32,
)

cache = PagedKVCache(config)
runner = ModelRunner(cache)


@torch.inference_mode()
def run_tests():

    ids_a = runner.encoder.encode(
        "Alan Turing was a famous computer scientist."
    )
    ids_b = runner.encoder.encode(
        "Artificial intelligence is changing the world."
    )

    req_a = Request("A", ids_a, 8)
    req_b = Request("B", ids_b, 8)

    cache.allocate("A", req_a.capacity_tokens)
    cache.allocate("B", req_b.capacity_tokens)

    # 1. 初始化与共享 Cache
    assert runner.cache is cache
    assert runner.n_head == 12

    print("[PASS] Initialization")

    # 2. 中间 Prefill：不采样
    chunks = [
        ScheduledChunk(req_a, ids_a[:3], 0, True),
        ScheduledChunk(req_b, ids_b[:2], 0, True)
    ]

    outputs = runner.run_model(chunks)

    assert outputs == {"A": None, "B": None}
    assert cache.lengths["A"] == 3
    assert cache.lengths["B"] == 2

    print("[PASS] Intermediate Prefill")

    # 3. 最后一段 Prefill：采样
    chunks = [
        ScheduledChunk(req_a, ids_a[3:], 3, True),
        ScheduledChunk(req_b, ids_b[2:], 2, True)
    ]

    outputs = runner.run_model(chunks)

    for req in [req_a, req_b]:
        baseline.kv_cache.clear()

        logits = baseline.gpt2(
            req.prompt_ids, runner.params, runner.n_head
        )

        expected = logits[-1].argmax().item()

        assert outputs[req.id] == expected
        assert cache.lengths[req.id] == len(req.prompt_ids)

    print("[PASS] Final Prefill and Sampling")

    # 4. Decode：与 Baseline 比较
    first_tokens = outputs.copy()

    chunks = [
        ScheduledChunk(
            req_a, [first_tokens["A"]], len(ids_a), False
        ),
        ScheduledChunk(
            req_b, [first_tokens["B"]], len(ids_b), False
        )
    ]

    outputs = runner.run_model(chunks)

    for req in [req_a, req_b]:
        baseline.kv_cache.clear()

        baseline.gpt2(
            req.prompt_ids, runner.params, runner.n_head
        )

        logits = baseline.gpt2(
            [first_tokens[req.id]],
            runner.params,
            runner.n_head
        )

        expected = logits[-1].argmax().item()

        assert outputs[req.id] == expected
        assert cache.lengths[req.id] == len(req.prompt_ids) + 1

    print("[PASS] Decode and Multi-request Mapping")

    # 5. ModelRunner 不修改 Request 状态
    for req in [req_a, req_b]:
        assert req.output_ids == []
        assert req.prefilled == 0
        assert req.status == "waiting"

    print("[PASS] Request State Isolation")

    # 6. 空任务列表
    assert runner.run_model([]) == {}

    print("[PASS] Empty Chunk List")

    # 7. 资源回收
    cache.free("A")
    cache.free("B")

    assert len(cache.free_blocks) == config.num_blocks
    assert not cache.tables
    assert not cache.lengths

    print("[PASS] Cache Recovery")

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
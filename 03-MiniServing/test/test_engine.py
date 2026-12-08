import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import EngineConfig
from engine.engine import Engine
from model.gpt2 import modeling as baseline


config = EngineConfig(
    num_layers=12,
    hidden_size=768,
    block_size=4,
    num_blocks=128,
    max_model_len=128,
    max_running=3,
    max_batch_tokens=8,
    prefill_chunk_size=4,
)

engine = Engine(config)
runner = engine.model_runner


# Baseline：支持与 Engine 一致的 EOS 结束策略
@torch.inference_mode()
def reference_generate(prompt, max_new_tokens):
    baseline.kv_cache.clear()

    inputs = runner.encoder.encode(prompt)
    generated = []

    for _ in range(max_new_tokens):
        logits = baseline.gpt2(
            inputs, runner.params, runner.n_head
        )

        next_id = logits[-1].argmax().item()
        generated.append(next_id)

        if next_id == engine.eos_token_id:
            break

        inputs = [next_id]

    return generated


def check_recovery():
    assert not engine.scheduler.has_work
    assert len(engine.cache.free_blocks) == config.num_blocks
    assert len(set(engine.cache.free_blocks)) == config.num_blocks
    assert not engine.cache.tables
    assert not engine.cache.lengths


def run_tests():

    # 1. 共享 Cache
    assert engine.scheduler.cache is engine.cache
    assert engine.model_runner.cache is engine.cache

    print("[PASS] Shared Cache")


    # 2. 单请求端到端推理
    prompt = "Alan Turing was a famous computer scientist."

    rid = engine.add_request(prompt, 16)
    results = engine.run()

    assert results[rid] == reference_generate(prompt, 16)
    check_recovery()

    print("[PASS] Single Request")


    # 3. 多请求提交
    tasks = [
        ("Artificial intelligence is", 16),
        ("The future of computing depends on", 24),
        ("Alan Turing theorized that computers would one day become", 12),
        ("Once upon a time", 8)
    ]

    requests = {}

    for prompt, length in tasks:
        rid = engine.add_request(prompt, length)
        requests[rid] = (prompt, length)

    assert engine.scheduler.stats()["waiting_requests"] == 4

    print("[PASS] Request Submission")


    # 4. 单轮执行
    engine.step()

    assert engine.scheduler.has_work
    assert engine.scheduler.stats()["running_requests"] > 0

    print("[PASS] Engine Step")


    # 5. 多请求端到端推理
    results = engine.run()

    assert set(results) == set(requests)

    for rid, (prompt, length) in requests.items():

        expected = reference_generate(prompt, length)

        assert results[rid] == expected, f"Mismatch: {rid}"

        print(f"\nRequest {rid}")
        print("Prompt:", prompt)
        print("Output:", runner.encoder.decode(results[rid]))

    check_recovery()

    print("\n[PASS] Multi-request Generation")


    # 6. 最大生成长度边界
    rid = engine.add_request("Hello world", 1)
    results = engine.run()

    assert len(results[rid]) == 1
    check_recovery()

    print("[PASS] Generation Length Limit")


    # 7. 强制触发 EOS，验证提前结束机制
    original_eos = engine.eos_token_id
    prompt = "The future of artificial intelligence"

    # 将模型实际预测的第一个 Token 临时视为 EOS
    engine.eos_token_id = reference_generate(prompt, 1)[0]

    try:
        rid = engine.add_request(prompt, 32)
        results = engine.run()

        assert results[rid] == [engine.eos_token_id]
        check_recovery()

        print("[PASS] EOS Early Stop")

    finally:
        engine.eos_token_id = original_eos


    # 8. 重复运行与结果隔离
    rid = engine.add_request("Deep learning is", 8)
    results = engine.run()

    assert set(results) == {rid}
    assert not engine.finished_results
    assert engine.run() == {}

    check_recovery()

    print("[PASS] Repeated Run and Result Isolation")


    # 9. 最终资源检查
    check_recovery()

    print("[PASS] Final Cache Recovery")

    print("\nALL ENGINE TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
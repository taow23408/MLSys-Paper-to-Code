import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch



from config import EngineConfig
from engine import PagedKVCache, Request, ScheduledChunk
from model.gpt2 import modeling as baseline
from model.gpt2 import modeling_paged as paged
from model.gpt2.utils import load_encoder_hparams_and_params


# ==================== 初始化 ====================

config = EngineConfig(
    num_layers=12,
    hidden_size=768,
    block_size=4,
    num_blocks=128,
    max_model_len=128,
)

encoder, hparams, params = load_encoder_hparams_and_params(
    "124M",
    str(Path(__file__).resolve().parents[1] / "weights"),
    device=config.device
)

n_head = hparams["n_head"]
cache = PagedKVCache(config)

ATOL = 1e-3
RTOL = 1e-4


# ==================== 辅助函数 ====================

def check(actual, expected):
    torch.testing.assert_close(
        actual, expected,
        atol=ATOL, rtol=RTOL
    )
    return (actual - expected).abs().max().item()


def baseline_forward(ids):
    baseline.kv_cache.clear()
    return baseline.gpt2(ids, params, n_head)


def create_request(rid, ids, max_new_tokens=16):
    req = Request(rid, ids.copy(), max_new_tokens)
    cache.allocate(rid, req.capacity_tokens)
    return req


def forward(req, ids, start, is_prefill=True):
    chunk = ScheduledChunk(
        request=req,
        token_ids=ids,
        start_position=start,
        is_prefill=is_prefill
    )

    logits = paged.gpt2(params, n_head, cache, chunk)

    assert cache.lengths[req.id] == start + len(ids)
    assert torch.isfinite(logits).all()

    return logits


def check_kv(rid):
    max_error = 0.0

    for layer_id in range(config.num_layers):
        k, v = cache.read(layer_id, rid)
        ref = baseline.kv_cache[layer_id]

        max_error = max(
            max_error,
            check(k, ref["k"]),
            check(v, ref["v"])
        )

    return max_error


# ==================== 测试 ====================

@torch.inference_mode()
def run_tests():

    ids = encoder.encode(
        "Alan Turing theorized that computers "
        "would one day become powerful machines."
    )

    assert len(ids) > config.block_size * 2

    # 1. Full Prefill
    ref = baseline_forward(ids)
    req = create_request("R0", ids)

    actual = forward(req, ids, 0)

    err = check(actual, ref)
    kv_err = check_kv(req.id)

    cache.free(req.id)

    print(f"[PASS] Full Prefill: logits={err:.3e}, KV={kv_err:.3e}")


    # 2. Chunked Prefill
    ref = baseline_forward(ids)
    req = create_request("R1", ids)

    outputs = []

    for start in range(0, len(ids), 3):
        chunk_ids = ids[start:start + 3]
        outputs.append(forward(req, chunk_ids, start))

    actual = torch.cat(outputs, dim=0)

    err = check(actual, ref)
    kv_err = check_kv(req.id)

    cache.free(req.id)

    print(f"[PASS] Chunked Prefill: logits={err:.3e}, KV={kv_err:.3e}")


    # 3. Decode
    req = create_request("R2", ids)

    ref = baseline_forward(ids)
    actual = forward(req, ids, 0)

    next_id = ref[-1].argmax().item()

    ref = baseline.gpt2([next_id], params, n_head)
    actual = forward(req, [next_id], len(ids), False)

    err = check(actual, ref)
    kv_err = check_kv(req.id)

    cache.free(req.id)

    print(f"[PASS] Decode: logits={err:.3e}, KV={kv_err:.3e}")


    # 4. Cross-block and non-contiguous mapping
    ref = baseline_forward(ids)
    req = create_request("R3", ids)

    # 人为反转物理块映射，验证逻辑地址转换
    cache.tables[req.id].reverse()

    outputs = []

    for start in range(0, len(ids), 5):
        outputs.append(forward(req, ids[start:start + 5], start))

    err = check(torch.cat(outputs, dim=0), ref)
    kv_err = check_kv(req.id)

    cache.free(req.id)

    print(f"[PASS] Cross-block: logits={err:.3e}, KV={kv_err:.3e}")


    # 5. Multi-request isolation
    ids_a = ids
    ids_b = encoder.encode(
        "Artificial intelligence is changing the world."
    )

    ref_a = baseline_forward(ids_a)
    ref_b = baseline_forward(ids_b)

    req_a = create_request("A", ids_a)
    req_b = create_request("B", ids_b)

    out_a = [forward(req_a, ids_a[:3], 0)]
    out_b = [forward(req_b, ids_b[:2], 0)]

    out_a.append(forward(req_a, ids_a[3:], 3))
    out_b.append(forward(req_b, ids_b[2:], 2))

    err_a = check(torch.cat(out_a, dim=0), ref_a)
    err_b = check(torch.cat(out_b, dim=0), ref_b)

    baseline_forward(ids_a)
    check_kv(req_a.id)

    baseline_forward(ids_b)
    check_kv(req_b.id)

    cache.free(req_a.id)
    cache.free(req_b.id)

    print(f"[PASS] Multi-request: A={err_a:.3e}, B={err_b:.3e}")


    # 6. Autoregressive generation
    num_generate = 16

    expected = baseline.generate(
        ids.copy(), params, n_head, num_generate
    )

    req = create_request("R4", ids, num_generate)

    current_ids = ids
    start = 0
    generated = []

    for step in range(num_generate):
        logits = forward(
            req, current_ids, start,
            is_prefill=(step == 0)
        )

        next_id = logits[-1].argmax().item()
        generated.append(next_id)

        start += len(current_ids)
        current_ids = [next_id]

    assert generated == expected
    assert cache.lengths[req.id] == len(ids) + num_generate - 1

    check_kv(req.id)
    cache.free(req.id)

    print(f"[PASS] Generation: {num_generate}/{num_generate} tokens match")
    print("Generated:", encoder.decode(generated))


    # 7. Cache recovery
    assert len(cache.free_blocks) == config.num_blocks
    assert len(set(cache.free_blocks)) == config.num_blocks
    assert not cache.tables
    assert not cache.lengths

    # 回收后重新分配并执行模型计算
    req = create_request("R5", ids)
    ref = baseline_forward(ids)
    actual = forward(req, ids, 0)

    err = check(actual, ref)
    check_kv(req.id)

    cache.free(req.id)

    assert len(cache.free_blocks) == config.num_blocks

    print(f"[PASS] Cache Recovery: logits={err:.3e}")

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
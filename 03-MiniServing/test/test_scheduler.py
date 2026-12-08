import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import EngineConfig
from engine.request import Request
from engine.kv_cache import PagedKVCache
from engine.scheduler import Scheduler


def make_scheduler(**kwargs):
    config = EngineConfig(**kwargs)
    cache = PagedKVCache(config)
    scheduler = Scheduler(config, cache)
    return config, cache, scheduler


def expect_rejected(fn):
    try:
        fn()
    except (AssertionError, ValueError):
        return

    raise AssertionError("Invalid request was accepted")


# 模拟 ModelRunner 执行成功，并提交计算结果
def execute_chunk(scheduler, chunk, next_token=99):
    cache = scheduler.cache
    request = chunk.request

    n = len(chunk.token_ids)
    end_position = chunk.start_position + n

    assert n > 0
    assert chunk.start_position == cache.lengths[request.id]

    # 模拟所有模型层完成 KV 写入
    k = torch.zeros(
        n, cache.hidden_size, device=cache.device
    )
    v = torch.ones_like(k)

    for layer_id in range(cache.num_layers):
        cache.write(
            layer_id,
            request.id,
            chunk.start_position,
            k,
            v
        )

    cache.set_length(request.id, end_position)

    # 提交 Request 计算进度
    ready = scheduler.commit_chunk(chunk)

    # 完成全部 Prefill 或处于 Decode 时生成 Token
    if ready:
        request.record_token(next_token)

    # 检查是否达到最大生成长度
    if len(request.output_ids) >= request.max_new_tokens:
        scheduler.finish(request.id)

    return ready


# 1. 初始化测试
config, cache, scheduler = make_scheduler()

assert len(scheduler.waiting) == 0
assert len(scheduler.running) == 0
assert len(scheduler.requests) == 0
assert scheduler.has_work is False
assert scheduler.plan() == []

print("[PASS] Initialization")


# 2. 请求合法性检查
expect_rejected(
    lambda: scheduler.add(Request("R0", [], 4))
)

expect_rejected(
    lambda: scheduler.add(Request("R0", [1, 2], 0))
)

expect_rejected(
    lambda: scheduler.add(
        Request("R0", [1] * 64, 2)
    )
)

r0 = Request("R0", [1, 2, 3], 4)
scheduler.add(r0)

expect_rejected(
    lambda: scheduler.add(Request("R0", [4, 5], 3))
)

assert len(scheduler.requests) == 1
assert len(scheduler.waiting) == 1
assert scheduler.waiting[0] is r0
assert scheduler.requests["R0"] is r0
assert len(cache.free_blocks) == config.num_blocks

# 单独测试请求超过物理缓存总容量
_, small_cache, small_scheduler = make_scheduler(
    num_blocks=2
)

expect_rejected(
    lambda: small_scheduler.add(
        Request("R1", [1] * 9, 2)
    )
)

assert small_scheduler.has_work is False

print("[PASS] Request validation")


# 3. FIFO 准入与最大并发限制
config, cache, scheduler = make_scheduler(
    max_running=2
)

for i in range(4):
    scheduler.add(
        Request(f"R{i}", [1, 2, 3], 4)
    )

scheduler._admit()

assert list(scheduler.running) == ["R0", "R1"]

assert [
    r.id for r in scheduler.waiting
] == ["R2", "R3"]

assert len(scheduler.requests) == 4
assert scheduler.running["R0"].status == "prefilling"
assert scheduler.requests["R2"].status == "waiting"

# 每个请求需要6个KV Token，即2个Block
assert cache.stats()["used_blocks"] == 4

print("[PASS] FIFO admission")


# 4. 资源不足与队头阻塞
config, cache, scheduler = make_scheduler(
    num_blocks=8
)

# R0 需要5个Block
r0 = Request("R0", [1] * 16, 5)

# R1 需要4个Block
r1 = Request("R1", [2] * 12, 5)

# R2 只需要1个Block
r2 = Request("R2", [3, 4], 2)

for request in [r0, r1, r2]:
    scheduler.add(request)

scheduler._admit()

assert list(scheduler.running) == ["R0"]
assert len(cache.free_blocks) == 3

# R2虽然能获得资源，但不能越过R1
assert [
    r.id for r in scheduler.waiting
] == ["R1", "R2"]

# 模拟R0结束并释放资源
scheduler.finish("R0")
scheduler._admit()

assert list(scheduler.running) == ["R1", "R2"]
assert len(scheduler.waiting) == 0

print("[PASS] Resource blocking")


# 5. Chunked Prefill 与 Token Budget
config, cache, scheduler = make_scheduler()

r0 = Request(
    "R0",
    [11, 12, 13, 14, 15, 16],
    4
)

r1 = Request(
    "R1",
    [21, 22, 23, 24, 25, 26],
    4
)

r2 = Request(
    "R2",
    [31, 32, 33],
    4
)

for request in [r0, r1, r2]:
    scheduler.add(request)

chunks = scheduler.plan()

assert len(chunks) == 2
assert sum(len(c.token_ids) for c in chunks) == 8

assert chunks[0].request is r0
assert chunks[0].token_ids == [11, 12, 13, 14]
assert chunks[0].start_position == 0
assert chunks[0].is_prefill is True

assert chunks[1].request is r1
assert chunks[1].token_ids == [21, 22, 23, 24]
assert chunks[1].start_position == 0
assert chunks[1].is_prefill is True

# plan不能提前提交计算进度
assert r0.prefilled == 0
assert r1.prefilled == 0
assert r0.output_ids == []
assert r1.output_ids == []

assert cache.lengths["R0"] == 0
assert cache.lengths["R1"] == 0

print("[PASS] Chunked Prefill")


# 6. Round Robin 轮转调度
assert list(scheduler.running) == [
    "R2", "R0", "R1"
]

# 模拟第一轮计算完成
for chunk in chunks:
    execute_chunk(scheduler, chunk)

assert r0.prefilled == 4
assert r1.prefilled == 4

chunks = scheduler.plan()

# 上一轮没有获得计算机会的R2优先执行
assert [
    c.request.id for c in chunks
] == ["R2", "R0", "R1"]

assert chunks[0].token_ids == [31, 32, 33]
assert chunks[1].token_ids == [15, 16]
assert chunks[2].token_ids == [25, 26]

assert chunks[0].start_position == 0
assert chunks[1].start_position == 4
assert chunks[2].start_position == 4

assert sum(len(c.token_ids) for c in chunks) == 7

print("[PASS] Round Robin")


# 7. 状态提交
for chunk in chunks:
    ready = execute_chunk(scheduler, chunk)
    assert ready is True

for request in [r0, r1, r2]:
    assert request.prefilled == len(request.prompt_ids)
    assert request.status == "running"
    assert request.output_ids == [99]
    assert cache.lengths[request.id] == len(
        request.prompt_ids
    )

print("[PASS] State commit")


# 8. Prefill 与 Decode 混合调度
config, cache, scheduler = make_scheduler()

r0 = Request("R0", [11, 12], 4)

r1 = Request(
    "R1",
    [21, 22, 23, 24, 25, 26, 27, 28],
    4
)

scheduler.add(r0)
scheduler.add(r1)

chunks = scheduler.plan()

for chunk in chunks:
    execute_chunk(scheduler, chunk, next_token=99)

# R0完成Prefill，R1只完成一部分
assert r0.prefilled == 2
assert r0.output_ids == [99]
assert r1.prefilled == 4
assert r1.output_ids == []

chunks = scheduler.plan()

assert len(chunks) == 2

# R0进入Decode
assert chunks[0].request is r0
assert chunks[0].is_prefill is False
assert chunks[0].token_ids == [99]
assert chunks[0].start_position == 2

# R1继续Prefill
assert chunks[1].request is r1
assert chunks[1].is_prefill is True
assert chunks[1].token_ids == [25, 26, 27, 28]
assert chunks[1].start_position == 4

assert sum(len(c.token_ids) for c in chunks) == 5

print("[PASS] Mixed scheduling")


# 9. 多轮执行与资源回收
round_count = 0

while scheduler.has_work:
    chunks = scheduler.plan()

    assert len(chunks) > 0

    assert sum(
        len(c.token_ids) for c in chunks
    ) <= config.max_batch_tokens

    for chunk in chunks:
        execute_chunk(scheduler, chunk)

    round_count += 1

    # 防止调度错误导致无限循环
    assert round_count < 100

assert len(r0.output_ids) == r0.max_new_tokens
assert len(r1.output_ids) == r1.max_new_tokens

assert r0.status == "finished"
assert r1.status == "finished"

assert len(scheduler.waiting) == 0
assert len(scheduler.running) == 0
assert len(scheduler.requests) == 0

assert cache.tables == {}
assert cache.lengths == {}

assert len(cache.free_blocks) == config.num_blocks
assert len(set(cache.free_blocks)) == config.num_blocks

print("[PASS] Resource recovery")


# 10. 统计信息
stats = scheduler.stats()

assert stats["waiting_requests"] == 0
assert stats["running_requests"] == 0
assert stats["total_requests"] == 0

assert stats["cache"]["used_blocks"] == 0
assert stats["cache"]["utilization"] == 0
assert stats["cache"]["active_requests"] == 0

assert scheduler.has_work is False
assert scheduler.plan() == []

print("[PASS] Statistics")

print("\nALL TESTS PASSED!")
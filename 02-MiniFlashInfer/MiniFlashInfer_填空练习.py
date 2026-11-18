"""Mini-FlashInfer：Split-KV + Greedy Task Queue + LSE Merge（教学练习）。

目标：理解 FlashInfer 风格的 plan/run 分离与单 Query Decode 的任务并行。

输入：每个 Request 有一个 Query，K/V 分别保存在 [R, MAX_KV, D]。
输出：每个 Task 先产生 Partial Output 与 LSE，再按 Request 合并。

练习规则：仅替换 TODO_XX 所在表达式；不要修改给定测试。
运行：python MiniFlashInfer_填空练习.py
依赖：PyTorch + Triton + CUDA GPU；本练习 D=16（2 的幂）。
注意：这是教学用的连续 KV 缓冲，不是实际 Paged KV Cache。
"""
import heapq
import math
import torch
import triton
import triton.language as tl


def plan(kv_lengths, num_ctas):
    """返回 (chunk_size, tasks, queues)。

    tasks[i] = (req_id, begin, end)，表示半开区间 [begin, end)。
    queues[cta] 中存的是 task_id，不是 req_id。
    """
    if num_ctas <= 0:
        raise ValueError('num_ctas 必须大于 0')
    if any(n < 0 for n in kv_lengths):
        raise ValueError('KV 长度不能为负')

    chunk_size = TODO_01_CHUNK_SIZE
    tasks = []
    for req_id, length in enumerate(kv_lengths):
        for begin in range(0, length, chunk_size):
            end = TODO_02_END
            tasks.append((req_id, begin, end))

    order = sorted(range(len(tasks)), key=lambda i: TODO_03_SORT_COST)
    heap = [(0, cta_id) for cta_id in range(num_ctas)]
    heapq.heapify(heap)
    queues = [[] for _ in range(num_ctas)]

    for task_id in order:
        load, cta_id = TODO_04_HEAP_POP
        queues[cta_id].append(task_id)
        cost = tasks[task_id][2] - tasks[task_id][1]
        TODO_05_HEAP_PUSH

    return chunk_size, tasks, queues


@triton.jit
def run_queues(
    Q, K, V,                 # [R,D], [R,MAX_KV,D], [R,MAX_KV,D]
    TASK_REQ, TASK_BEGIN, TASK_END,
    QUEUES,                  # [NUM_CTAS, QUEUE_SLOTS]；空槽为 -1
    PARTIAL_O, PARTIAL_LSE,  # [NUM_TASKS,D], [NUM_TASKS]
    D: tl.constexpr,
    MAX_KV: tl.constexpr,
    QUEUE_SLOTS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    cta_id = tl.program_id(0)
    ds = tl.arange(0, D)
    ks = tl.arange(0, BLOCK_K)

    for slot in range(QUEUE_SLOTS):
        task_id = TODO_06_LOAD_TASK_ID
        if task_id >= 0:
            req_id = tl.load(TASK_REQ + task_id)
            begin = tl.load(TASK_BEGIN + task_id)
            end = tl.load(TASK_END + task_id)
            n = end - begin

            q = TODO_07_LOAD_Q                  # [D]
            kv_offsets = TODO_08_KV_OFFSETS      # [BLOCK_K, D]
            kv_mask = ks[:, None] < n
            k = tl.load(K + kv_offsets, mask=kv_mask, other=0.0)
            v = tl.load(V + kv_offsets, mask=kv_mask, other=0.0)

            # 单 Query Decode：行向量乘法避免 tl.dot 的最小 tile 维度限制。
            s = TODO_09_SCORES                  # [BLOCK_K]
            s = tl.where(ks < n, s, float('-inf'))
            m = tl.max(s, axis=0)
            p = tl.exp(s - m)
            l = tl.sum(p, axis=0)
            o = TODO_10_PARTIAL_O                # [D]
            lse = TODO_11_PARTIAL_LSE            # scalar

            TODO_12_STORE_O
            TODO_13_STORE_LSE


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('本练习需要 CUDA GPU')
    torch.manual_seed(42)
    cases = [([5, 26, 9], 3), ([3, 17, 8, 29], 4), ([1, 5, 2], 5)]
    d = 16

    for lengths, num_ctas in cases:
        chunk_size, tasks, queues = plan(lengths, num_ctas)
        assert all(0 < end - begin <= chunk_size for _, begin, end in tasks)
        assert sorted(task_id for queue in queues for task_id in queue) == list(range(len(tasks)))

        max_kv = max(lengths)
        Q = torch.randn(len(lengths), d, device='cuda')
        K = torch.randn(len(lengths), max_kv, d, device='cuda')
        V = torch.randn(len(lengths), max_kv, d, device='cuda')
        task_req = torch.tensor([t[0] for t in tasks], device='cuda', dtype=torch.int32)
        task_begin = torch.tensor([t[1] for t in tasks], device='cuda', dtype=torch.int32)
        task_end = torch.tensor([t[2] for t in tasks], device='cuda', dtype=torch.int32)

        slots = max(1, max(map(len, queues)))
        padded = [queue + [-1] * (slots - len(queue)) for queue in queues]
        queue_tensor = torch.tensor(padded, device='cuda', dtype=torch.int32)
        partial_o = torch.empty(len(tasks), d, device='cuda')
        partial_lse = torch.empty(len(tasks), device='cuda')
        block_k = triton.next_power_of_2(chunk_size)
        run_queues[(num_ctas,)](
            Q, K, V, task_req, task_begin, task_end, queue_tensor,
            partial_o, partial_lse, d, max_kv, slots, block_k, num_warps=4,
        )

        for req, length in enumerate(lengths):
            ids = [i for i, t in enumerate(tasks) if t[0] == req]
            weights = TODO_14_MERGE_WEIGHTS
            merged = TODO_15_MERGE_OUTPUT
            score = (Q[req] @ K[req, :length].T) / math.sqrt(d)
            ref = torch.softmax(score, dim=0) @ V[req, :length]
            err = (merged - ref).abs().max().item()
            torch.testing.assert_close(merged, ref, rtol=1e-4, atol=1e-4)
            print(f'lengths={lengths}, Request {req}: PASS (max_err={err:.3e})')


if __name__ == '__main__':
    main()

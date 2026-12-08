"""B 组练习。为 GPT-2 接入分页 KV Cache，支持分块 prefill 与逐 token decode。

只替换四处带编号的 raise 语句。每次前向只接收同一请求的一个 chunk。
"""
import torch

from engine import PagedKVCache, ScheduledChunk
from .modeling import attention, ffn, layer_norm, linear


def mha(x, attn, n_head, layer_id, cache: PagedKVCache, chunk: ScheduledChunk):
    """计算当前 chunk 的多头注意力，返回 [当前 token 数, 隐藏维数]。"""
    projected = linear(x, attn["c_attn"])
    q, k_new, v_new = projected.chunk(3, dim=-1)
    rid = chunk.request.id

    # TODO_B2 保存这一层的新 K/V，并得到供 attention 使用的 k、v。
    # 目标：k、v 按 token 顺序覆盖从请求起点到本 chunk 末尾的全部位置。
    # 提示：cache.read 默认读取已提交的前缀。cache.write 接收本轮新增的行。
    # 两个请求可能交错运行，使用本次的 rid 和 layer_id 定位缓存。
    raise NotImplementedError("TODO_B2")

    n_q, n_k = q.shape[0], k.shape[0]
    # TODO_B3 构造可加到 attention 分数上的 causal_mask，形状为 [n_q, n_k]。
    # 目标：允许关注的位置填 0，未来位置填负无穷，dtype 和 device 与 q 相同。
    # 提示：已有 3 个 token、本轮输入 2 个时，第 0 行允许看列 0–3，第 1 行允许看列 0–4。
    raise NotImplementedError("TODO_B3")

    heads = zip(q.chunk(n_head, dim=-1), k.chunk(n_head, dim=-1), v.chunk(n_head, dim=-1))
    out = torch.cat([attention(qh, kh, vh, causal_mask) for qh, kh, vh in heads], dim=-1)
    return linear(out, attn["c_proj"])


def transformer_block(x, block, n_head, layer_id, cache: PagedKVCache, chunk: ScheduledChunk):
    x = x + mha(layer_norm(x, block["ln_1"]), block["attn"], n_head, layer_id, cache, chunk)
    return x + ffn(layer_norm(x, block["ln_2"]), block["mlp"])


def gpt2(params, n_head, cache: PagedKVCache, chunk: ScheduledChunk):
    """输入本轮 token，返回形状为 [本轮 token 数, 词表大小] 的 logits。"""
    wte, wpe = params["wte"], params["wpe"]
    blocks = params["blocks"]
    rid = chunk.request.id
    inputs = chunk.token_ids
    start_position = chunk.start_position
    end_position = start_position + len(inputs)

    assert cache.lengths[rid] == start_position
    assert cache.num_layers == len(blocks)
    if end_position > wpe.shape[0]:
        raise ValueError("Sequence exceeds position embedding length")

    # TODO_B1 计算每个输入 token 的初始表示 x，形状为 [len(inputs), 隐藏维数]。
    # 目标：同一序列一次输入或分成多个 chunk 输入，对应位置的初始表示应相同。
    # 提示：wte 按词表 ID 查表，wpe 按 token 在请求中的绝对位置查表。
    raise NotImplementedError("TODO_B1")

    for layer_id, block in enumerate(blocks):
        x = transformer_block(x, block, n_head, layer_id, cache, chunk)
    logits = layer_norm(x, params["ln_f"]) @ wte.T

    # TODO_B4 在所有层处理完 chunk 后提交该请求新的有效 KV 长度。
    # 提示：各层共享 lengths[rid]。若在第一层处理后就提交，第二层会读到多长的前缀？
    raise NotImplementedError("TODO_B4")
    return logits

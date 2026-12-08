"""验算用的单请求 GPT-2。每次重新计算整个前缀，保留各层 K/V 供测试比较。"""
import math

import torch


# 测试在每个新请求开始前调用 kv_cache.clear()。
kv_cache = {}
_prefix_ids = []


def gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def layer_norm(x, params, eps=1e-5):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), params["g"], params["b"], eps)


def linear(x, params):
    return x @ params["w"] + params["b"]


def ffn(x, mlp):
    return linear(gelu(linear(x, mlp["c_fc"])), mlp["c_proj"])


def attention(q, k, v, mask):
    scores = (q @ k.T) / math.sqrt(k.shape[-1])
    return torch.softmax(scores + mask, dim=-1) @ v


def _full_block(x, block, layer_id, n_head, mask):
    attn = block["attn"]
    projected = linear(layer_norm(x, block["ln_1"]), attn["c_attn"])
    q, k, v = projected.chunk(3, dim=-1)
    kv_cache[layer_id] = {"k": k, "v": v}
    heads = zip(q.chunk(n_head, dim=-1), k.chunk(n_head, dim=-1), v.chunk(n_head, dim=-1))
    out = torch.cat([attention(qh, kh, vh, mask) for qh, kh, vh in heads], dim=-1)
    x = x + linear(out, attn["c_proj"])
    return x + ffn(layer_norm(x, block["ln_2"]), block["mlp"])


def gpt2(inputs, params, n_head):
    """追加 inputs，重算整个序列，仅返回本次追加位置的 logits。"""
    if not kv_cache:
        _prefix_ids.clear()
    start = len(_prefix_ids)
    _prefix_ids.extend(inputs)
    end = len(_prefix_ids)
    wte, wpe = params["wte"], params["wpe"]
    if end > len(wpe):
        raise ValueError("Sequence exceeds position embedding length")
    x = wte[_prefix_ids] + wpe[:end]
    mask = torch.full((end, end), float("-inf"), dtype=x.dtype, device=x.device).triu(1)
    for layer_id, block in enumerate(params["blocks"]):
        x = _full_block(x, block, layer_id, n_head, mask)
    return layer_norm(x[start:], params["ln_f"]) @ wte.T


@torch.inference_mode()
def generate(inputs, params, n_head, n_tokens_to_generate):
    """贪心生成；保留最后一次前向的逐层 K/V 以供对照。"""
    kv_cache.clear()
    if n_tokens_to_generate < 0:
        raise ValueError("n_tokens_to_generate must be non-negative")
    if n_tokens_to_generate and not inputs:
        raise ValueError("Prompt must contain at least one token")
    generated = []
    chunk = inputs
    for _ in range(n_tokens_to_generate):
        logits = gpt2(chunk, params, n_head)
        token = logits[-1].argmax().item()
        generated.append(token)
        inputs.append(token)
        chunk = [token]
    return generated

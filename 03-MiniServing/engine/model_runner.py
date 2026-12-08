"""按调度顺序执行各请求的 chunk，将预测结果按请求 ID 交还给引擎。"""

from __future__ import annotations

from pathlib import Path

import torch

from engine.kv_cache import PagedKVCache
from engine.request import ScheduledChunk
from model.gpt2.modeling_paged import gpt2
from model.gpt2.utils import load_encoder_hparams_and_params


class ModelRunner:
    def __init__(
        self,
        cache: PagedKVCache,
        model_size: str = "124M",
        models_dir: str = str(Path(__file__).resolve().parents[1] / "weights"),
    ):
        self.device = cache.config.device
        self.cache = cache
        self.encoder, self.hparams, self.params = load_encoder_hparams_and_params(
            model_size, models_dir, device=self.device
        )
        self.max_batch_tokens = cache.config.max_batch_tokens
        self.n_head = self.hparams["n_head"]

    @torch.inference_mode()
    def run_model(self, chunklist: list[ScheduledChunk]) -> dict[str, int | None]:
        """每个 chunk 对应一个请求。中间 prefill 返回 None，产生预测时返回 token ID。"""
        outputs: dict[str, int | None] = {}
        assert self.max_batch_tokens >= 0
        assert sum(len(chunk.token_ids) for chunk in chunklist) <= self.max_batch_tokens

        for chunk in chunklist:
            logits = gpt2(self.params, self.n_head, self.cache, chunk)
            # TODO_C1 目标：为 need_sample 赋布尔值，决定本轮是否产生下一个 token。
            # 提示：长度为 5 的 prompt 分成 [0, 3)、[3, 5) 两段。
            # 哪一段能预测首个输出？随后的每个 decode 步呢？
            raise NotImplementedError("TODO_C1")
            if need_sample:
                # TODO_C2 目标：从 logits 取出 greedy 解码的下一个 token，赋给 next_id。
                # 提示：logits 的形状是 [本段 token 数, 词表大小]；接口需要 Python int。
                raise NotImplementedError("TODO_C2")
                outputs[chunk.request.id] = next_id
            else:
                outputs[chunk.request.id] = None
        return outputs

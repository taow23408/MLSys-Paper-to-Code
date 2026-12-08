"""驱动一轮调度、模型计算及请求状态更新。"""

from __future__ import annotations

from config import EngineConfig
from .kv_cache import PagedKVCache
from .scheduler import Scheduler
from .model_runner import ModelRunner
from .request import Request


class Engine:
    def __init__(self, config: EngineConfig):
        self.config = config
        self.cache = PagedKVCache(config)
        self.scheduler = Scheduler(config, self.cache)
        self.model_runner = ModelRunner(self.cache)
        self.request_counter = 0
        self.finished_results: dict[str, list[int]] = {}
        self.eos_token_id = 50256

    def add_request(self, prompt, max_new_tokens):
        prompt_ids = self.model_runner.encoder.encode(prompt)
        req_id = str(self.request_counter)
        self.request_counter += 1
        request = Request(req_id, prompt_ids, max_new_tokens)
        self.scheduler.add(request)
        return req_id

    def step(self):
        chunklist = self.scheduler.plan()
        if not chunklist:
            if self.scheduler.has_work:
                raise RuntimeError("Scheduler cannot make progress")
            return

        outputs = self.model_runner.run_model(chunklist)
        for chunk in chunklist:
            request = chunk.request
            rid = request.id
            next_id = outputs[rid]

            # TODO_C3 目标：提交已执行的 chunk，将调度器返回的“本轮应有预测”赋给 need_sample。
            # 提示：即使 next_id 是 None，这段输入仍已写入 KV cache。查看 Scheduler 的提交接口。
            raise NotImplementedError("TODO_C3")
            assert need_sample == (next_id is not None), "Sampling state mismatch"
            if next_id is None:
                continue

            request.record_token(next_id)
            # TODO_C4 目标：计算布尔值 is_finished，覆盖长度上限与提前结束两种情况。
            # 提示：此时 output_ids 已包含本轮生成的 token；考虑 max_new_tokens=1 的边界。
            raise NotImplementedError("TODO_C4")
            if is_finished:
                self.finished_results[rid] = request.output_ids.copy()
                self.scheduler.finish(rid)

    def run(self) -> dict[str, list[int]]:
        while self.scheduler.has_work:
            self.step()
        results = self.finished_results.copy()
        self.finished_results.clear()
        return results

    def stats(self):
        return {
            "pending_results": len(self.finished_results),
            "scheduler": self.scheduler.stats(),
        }

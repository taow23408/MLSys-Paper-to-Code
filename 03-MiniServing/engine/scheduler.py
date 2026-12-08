from collections import deque, OrderedDict
from .request import Request, ScheduledChunk
import math

class Scheduler:
    def __init__(self, config, cache):
        """
        属性名称	作用
        config	全局系统配置
        cache	PagedKVCache 实例
        waiting	等待资源分配的请求
        running	已获得资源的活跃请求
        requests	尚未结束的所有请求的统一索引
        设计思路：
        requests 使用 dict 实现全局请求的 O(1) 平均查找，
        waiting 使用 deque 实现 FIFO 资源准入，
        running 使用 OrderedDict 实现任意请求的快速删除与轮转调度。
        """

        self.config = config
        self.cache = cache
        self.waiting = deque()
        self.running = OrderedDict()
        self.requests = {}

    def add(self, request: Request):
        """
        Prompt 不能为空。
        max_new_tokens 必须大于0。
        Prompt 长度与最大生成长度之和不能超过 config.max_model_len。
        请求所需的物理块数量不能超过缓存池的物理块总数。
        请求 ID 不能重复。              
        """
        assert len(request.prompt_ids) > 0
        assert request.max_new_tokens > 0
        assert  len(request.prompt_ids) + request.max_new_tokens <= self.config.max_model_len
        assert math.ceil(request.capacity_tokens / self.cache.block_size) <= self.cache.num_blocks
        assert request.id not in self.requests
        self.requests[request.id] = request
        self.waiting.append(request)

    def _admit(self):
        """按到达顺序将已有足够资源的请求移入 running。"""
        while self.waiting and len(self.running) < self.config.max_running:
            req = self.waiting[0]

            # TODO_A3 目标：判断空闲页数能否容纳队首请求。够用就分配，资源不足就结束本轮准入。
            # 提示：allocate 接收 token 容量，free_blocks 中每个元素代表一页。
            # 例：还剩 3 页、队首需要 4 页时，即使第二个请求仅需 1 页，也要让两者留在 waiting。
            raise NotImplementedError("TODO_A3")

            self.waiting.popleft()
            req.status = "prefilling"
            self.running[req.id] = req


    def plan(self):
        """按 running 顺序生成本轮任务。每个获调度的请求排到队尾，执行后才提交进度。"""
        self._admit()
        token_budget = self.config.max_batch_tokens
        chunklist = []
        keys = list(self.running.keys())
        max_token_per_turn = self.config.prefill_chunk_size
        for req_id in keys:
            if token_budget <= 0:
                break
            request = self.running[req_id]
            is_prefill = request.prefilled < len(request.prompt_ids)

            if is_prefill:
                # TODO_A4 目标：确定 start_position，切出本轮 token_ids，并扣除实际使用的预算。
                # 提示：同时考虑剩余 prompt 长度、单请求分块上限和本轮剩余 token 预算。
                # 例：prompt 长度 10、已处理 4、分块上限 4、剩余预算 3，本轮处理位置 4～6。
                raise NotImplementedError("TODO_A4")

            else:
                token_budget -= 1
                # TODO_A5 目标：选出本轮重新送入模型的单个生成 token，给出它在完整序列中的位置。
                # 提示：token_ids 应为单元素列表。Prefill 的最后一个位置已经预测出首个生成 token。
                # 例：prompt 长度 4、已生成 [90, 91]，下一步的输入应为 [91]，逻辑位置是 5。
                raise NotImplementedError("TODO_A5")

            chunk =  ScheduledChunk(
                request,
                token_ids,
                start_position,
                is_prefill
            )            
            chunklist.append(chunk)
            self.running.move_to_end(req_id)
        return chunklist

    def commit_chunk(self, chunk: ScheduledChunk) -> bool:
        """
        提交本轮计算完成后的请求进度，
        返回该请求是否已经完成全部 Prefill。
        """
        is_prefilled = True
        chunk.request.status = "running"
        if chunk.is_prefill:
            chunk.request.prefilled += len(chunk.token_ids)
            if chunk.request.prefilled < len(chunk.request.prompt_ids):
                is_prefilled = False
                chunk.request.status = "prefilling"
        return is_prefilled

    def finish(self, rid):
        """
        结束指定请求，释放其占用的资源。
        """
        request = self.requests[rid]
        request.status = "finished"

        self.cache.free(rid)

        del self.running[rid]
        del self.requests[rid]
        return request
    
    @property
    def has_work(self) -> bool:
        return len(self.requests) > 0
    
    def stats(self):
        return {
            "waiting_requests": len(self.waiting),
            "running_requests": len(self.running),
            "total_requests": len(self.requests),
            "cache": self.cache.stats()
        }
# Key	含义
# waiting_requests	等待准入的请求数量
# running_requests	活跃请求数量
# total_requests	尚未结束的请求总数
# cache	KV Cache 的资源统计信息            


            



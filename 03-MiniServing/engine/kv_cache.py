"""
config	系统配置	EngineConfig
num_layers	模型层数	int
hidden_size	隐藏层维度	int
block_size	每块 Token 容量	int
num_blocks	物理块总数	int
device	计算设备	torch.device
k	K 物理缓存池	Tensor
v	V 物理缓存池	Tensor
tables	请求 ID 到物理块列表的映射	dict
lengths	请求 ID 到有效 KV 长度的映射	dict
free_blocks	当前空闲的物理块 ID	list
"""
from __future__ import annotations

import math
import torch


class PagedKVCache:
    def __init__(self, config):
        self.config = config
        self.num_layers: int = config.num_layers
        self.hidden_size: int = config.hidden_size
        self.block_size: int = config.block_size
        self.num_blocks: int = config.num_blocks
        self.device: torch.device = torch.device(config.device)
        shape = (self.num_layers, self.num_blocks, self.block_size, self.hidden_size)
        dtype = torch.float32
        self.k = torch.empty(shape, dtype=dtype, device=self.device)
        self.v = torch.empty(shape, dtype=dtype, device=self.device)
        self.tables: dict[str, list[int]] = {}
        self.lengths: dict[str, int] = {}
        self.free_blocks = list(reversed(range(self.num_blocks)))

    def allocate(self, rid: str, capacity_tokens: int):
        """给新请求预留能容纳 capacity_tokens 个 token 的整页。"""
        assert rid not in self.tables
        # TODO_A1 目标：检查空闲页是否足够，从栈顶取页并按取得顺序填入 self.tables[rid]。
        # 提示：每页有 block_size 个槽；容量检查应在修改空闲栈前完成。
        # 例：每页 4 个槽，预留 9 个 token 时应弹出 3 页，有效长度仍是 0。
        raise NotImplementedError("TODO_A1")
        self.lengths[rid] = 0

    def _physical_indices(self, rid, start_position, num_tokens):
        """为一段连续逻辑位置返回两个形状均为 [num_tokens] 的长整型索引。"""
        positions = torch.arange(
            start_position, start_position + num_tokens, dtype=torch.long, device=self.device
        )
        table = torch.tensor(self.tables[rid], dtype=torch.long, device=self.device)
        # TODO_A2 目标：按输入顺序返回 (physical_blocks, offsets)，供每层的读写共用。
        # 提示：先定位逻辑页，再查该请求的页表。页号可以不连续，读零个 token 时索引应为空。
        # 例：每页 4 个槽，页表为 [7, 2]，逻辑位置 [3, 4] 对应物理页 [7, 2]、偏移 [3, 0]。
        raise NotImplementedError("TODO_A2")

    def write(self, layer_id, rid, start_position, k, v):
        """
        参数	含义	类型
        layer_id	当前模型层编号	int
        rid	请求 ID	str
        start_position	本轮写入的起始逻辑位置	int
        k	本轮新计算的 K	Tensor [N, D]
        v	本轮新计算的 V	Tensor [N, D]
        """
        num_tokens = k.shape[-2]
        physical_block, offset = self._physical_indices(rid, start_position, num_tokens)
        self.k[layer_id, physical_block, offset] = k
        self.v[layer_id, physical_block, offset] = v

    def read(self, layer_id, rid, length=None):
        """
        默认读取已经提交的前缀。当前层完成写入后，可显式传入包含本轮 token 的长度；
        所有层写完后，调用者才统一提交新的有效长度。
        """
        if length is not None:
            num_tokens = length
        else:
            num_tokens = self.lengths[rid]
        physical_block, offset = self._physical_indices(rid, 0, num_tokens)
        k = self.k[layer_id, physical_block, offset]
        v = self.v[layer_id, physical_block, offset]
        return k, v

    def set_length(self, rid, length):
        """
        1.确认该请求已经分配物理块。
        2.确认新长度没有超过已分配的物理容量。
        3.更新该请求的有效 KV 长度。
        """
        assert rid in self.tables
        assert 0 <= length <= len(self.tables[rid]) * self.block_size
        self.lengths[rid] = length

    def free(self, rid):
        """
        1.确认 rid 存在。
        2.将该请求拥有的物理块归还给 free_blocks。
        3.删除 tables 中该请求的记录。
        4.删除 lengths 中该请求的记录。
        """
        assert rid in self.tables
        self.free_blocks.extend(self.tables[rid])
        del self.tables[rid]
        del self.lengths[rid]

    def stats(self):
        """
        字典 Key	含义
        total_blocks	物理块总数
        free_blocks	当前空闲物理块数
        used_blocks	当前已分配物理块数
        utilization	物理块占用率
        active_requests	当前拥有物理块的请求数量
        """
        free_blocks = len(self.free_blocks)
        used_blocks = self.num_blocks - free_blocks

        return {
            "total_blocks": self.num_blocks,
            "free_blocks": free_blocks,
            "used_blocks": used_blocks,
            "utilization": used_blocks / self.num_blocks,
            "active_requests": len(self.tables)
        }







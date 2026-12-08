"""
id	str	请求唯一标识	手动传入
prompt_ids	list[int]	输入 Token 列表	手动传入
max_new_tokens	int	最大生成 Token 数量	手动传入
output_ids	list[int]	已生成的 Token 列表	空列表
prefilled	int	已完成 Prefill 的 Token 数量	0
status	str	当前请求状态	"waiting"
capacity_tokens	int	最大 KV 容量需求	动态计算
"""
from __future__ import annotations

from dataclasses import dataclass, field

@dataclass
class Request:
    id: str
    prompt_ids: list[int]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    prefilled: int = 0
    status: str = "waiting"

    @property
    def capacity_tokens(self):
        # 注意这里只是根据prompt和最大允许生成token数给出限制，实际可能用不满
        return len(self.prompt_ids) + self.max_new_tokens - 1

    def record_token(self, token_id: int):
        self.output_ids.append(token_id)

"""
变量名   类型
request	Request
token_ids	list[int]
start_position	int
is_prefill	bool
"""
@dataclass
class ScheduledChunk:
    # 你自己设计属性
    request: Request #本次调度处理的请求
    token_ids: list[int] #本轮需要输入模型进行计算的 Token
    start_position: int #本轮计算的第一个 Token 在完整序列中的逻辑位置（从0开始）
    is_prefill: bool #当前是否处于 Prefill 阶段

if __name__ == "__main__":
    r0 = Request("R0", [11, 12, 13, 14], 3)
    r1 = Request("R1", [31, 32], 5)

    assert r0.capacity_tokens == 6
    assert r0.prefilled == 0
    assert r0.status == "waiting"

    r0.record_token(21)

    assert r0.output_ids == [21]
    assert r1.output_ids == []

    print("PASS")


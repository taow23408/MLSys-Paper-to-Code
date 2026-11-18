# 02 — Mini-FlashInfer（学生版）

从 Mini-FlashInfer 的核心机制入手，实现简化的单 Query Decode：

`KV lengths → Split-KV Tasks → Greedy CTA Queues → Triton Partial Attention → LSE Merge`

- `MiniFlashInfer_填空练习.py`：15 个 TODO，包含 3 组正确性测试。
- `MiniFlashInfer_论文阅读思考题_学生版.md`：16 道机制、地址与科研思考题。

**运行**：安装 PyTorch、Triton 并使用 CUDA GPU，执行 `python MiniFlashInfer_填空练习.py`。

**限制**：这是用于学习 plan/run 和 Split-KV 的最小原型，并非完整 FlashInfer、真实 Paged KV 或生产级内核。

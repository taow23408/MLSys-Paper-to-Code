# Mini-FlashInfer：Split-KV 与 Task Queue（学生版）

**阅读材料**：FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving（参考论文与实现）。  
**阅读方式**：重点理解问题动机和 `plan → run → merge` 机制；无需复现 FlashInfer 的全部工程特性。  
**代码**：`MiniFlashInfer_填空练习.py`（15 个 TODO）。  
**提交**：填写完成的 Python 文件、运行结果和简短的 Markdown/PDF 回答。进阶题可选做。

## A. Decode 为什么需要 Split-KV？

**问题 1｜并行度。** 单个 Request 在 Decode 阶段仅有一个 Query、但 KV 长度很大。若每个 Query 对应一个 CTA，可能有什么 GPU 利用率问题？为什么将 KV 分块能增加并行任务？

**问题 2｜任务元数据。** 解释 `TASK_REQ`、`TASK_BEGIN`、`TASK_END` 的语义。给定 KV 长度 `[5, 26, 9]`、CTA 数量 `3`，手推 `chunk_size` 和全部 Tasks，使用半开区间 `[begin, end)`。

**问题 3｜任务数 ≠ 请求数。** 为什么同一 Request 可以对应多个 Task？为什么不能根据 `task_id` 直接索引 `Q[task_id]`？

## B. Plan：Greedy Task Scheduling

**问题 4｜负载与代价。** 当前 `plan` 将 Task 代价近似为其 KV token 数。这个近似合理在哪里，可能忽略哪些开销？

**问题 5｜手推 Greedy。** 根据问题 2 的 Tasks，模拟“长任务优先 + 最小负载堆”，写出每个 CTA 最终的 Task 队列和累计负载。说明 heap 的二元组 `(load, cta_id)` 如何处理负载相同的情况。

**问题 6｜计划和运行分离。** 为什么可以在 CPU 上创建 Task/Queue 元数据，再将其传给 GPU Kernel？如果每步 Decode 都重建计划，可能有什么额外成本？

## C. Run：Indirect Addressing 与 Partial Attention

**问题 7｜间接寻址。** `tl.program_id(0)` 表示什么？为什么需要通过 `QUEUES` 找到 `task_id`、再通过 `TASK_REQ` 找到 `req_id`？

**问题 8｜内存地址。** 假设 K 连续存储为 `[R, MAX_KV, D]`，写出 `(req, token, d)` 的展平地址，并推导一整个 Task 的 `kv_offsets` 形状。

**问题 9｜Mask。** 为什么最后一个 Task 可能短于 `BLOCK_K`？若只是为越界元素填 0，但不将无效 Score 设为 `-inf`，Softmax 会出现什么错误？

**问题 10｜Partial Output。** 定义一个 Task 内的 Score `s_j = q·k_j / √D`。写出该 Task 的局部输出 `O_t` 和 `LSE_t` 公式，并解释二者的形状。

## D. Merge：跨 Task 的 LSE 合并

**问题 11｜为什么不能直接平均。** 两个 KV Chunk 各自得到一个归一化的 `O_t`，为什么不能简单做算术平均？举出一个数值例子。

**问题 12｜LSE 权重。** 推导同一 Request 的多个 Task 如何得到 `w_t = softmax(LSE_t)`，以及最终的 `O = Σ_t w_t O_t`。解释为什么不能把不同 Request 的 Task 混合合并。

**问题 13｜正确性。** 代码将 Split-KV 的结果与直接 `softmax(qKᵀ/√D)V` 对比。它能验证哪些部分？还不能证明什么性能结论？

## E. 研究型思考（选做）

**问题 14｜何时不值得拆分？** 如果 KV 很短、请求数已经很多，Split-KV 可能反而更慢吗？给出可证伪的猜想以及最小实验。

**问题 15｜真正的 Paged KV。** 当前 K/V 是连续的 `[R, MAX_KV, D]`。若换成物理块池 + Block Table，Task 读取 KV 地址的公式需要怎样改变？只需描述索引路径，不要求写完整 Kernel。

**问题 16｜扩展方向。** 如果每个 CTA 的 Queue 中 Task 数量差异很大，可能出现何种尾部负载问题？你会如何验证这种不平衡？

---

## 代码练习要求

1. 只替换 `TODO_01`～`TODO_15` 对应的表达式，不改函数接口和测试。
2. 首先独立手推 `[5, 26, 9]` 的任务和 Queue，再运行脚本。
3. 正确输出各个 Request 的 `PASS`；记录其中一个遇到的 Bug 和修复过程。
4. **不要**将 `task_id` 和 `req_id` 混淆；不要跨 Request 合并 LSE。
5. 本题为单 Query Decode、FP32、连续 KV 的精简实现；**不包含**真实 Paged KV、CUDA Graph、JIT 变体调优、反向传播，也不要求性能超过 FlashInfer。

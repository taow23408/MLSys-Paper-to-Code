# 03 · MiniServing 本科生填空练习

两个用户先后提交了不同长度的 prompt。系统怎样让短请求先生成 token，同时让长请求继续读取 prompt？本练习从 GPT-2 推理项目的真实调用链中挖出 13 处核心代码。完成后，你可以在交互界面同时提交多个请求，检查逐个生成的 token，并观察 KV 缓存何时回收。

## 从哪里开始

先做[配套思考题](MiniServing_思考题_学生版.md)中的手推题，再到下表的文件中搜索 `TODO_`。每个空都有题号、目标和提示。用自己的实现替换对应的 `raise NotImplementedError(...)`，保留函数接口和测试中的断言。初次运行遇到带题号的异常，即表示执行到了该空。

| 顺序 | 填空位置 | 完成后应能验证 |
| --- | --- | --- |
| A1–A2 | [engine/kv_cache.py](engine/kv_cache.py) | 把逻辑 token 位置映射到物理页，在跨页、回收并重新分配后仍能读回正确的 K/V |
| A3–A5 | [engine/scheduler.py](engine/scheduler.py) | 队首按资源准入，长 prompt 按预算拆分，与单 token Decode 轮转执行 |
| B1–B4 | [model/gpt2/modeling_paged.py](model/gpt2/modeling_paged.py) | 分块使用正确的位置嵌入、历史 K/V 和因果掩码，各层写完后统一提交有效长度 |
| C1–C2 | [engine/model_runner.py](engine/model_runner.py) | 为每个请求区分中间 Prefill、最后一段 Prefill 和 Decode，返回本轮预测 |
| C3–C4 | [engine/engine.py](engine/engine.py) | 提交每段进度，按生成上限或 EOS 结束请求并回收页 |

`Request` 保存请求状态，`ScheduledChunk` 描述某个请求本轮输入的一段连续 token。调度器每轮可选出多个 chunk，模型执行器依次计算它们。看代码时可沿着 `Engine.step → Scheduler.plan → ModelRunner.run_model → gpt2 → Scheduler.commit_chunk` 追踪同一个请求。

## 第一步 · 无权重自测

在解压后的 `03-MiniServing` 目录打开终端。可使用 Python 3.11 虚拟环境。先装 PyTorch，完成 A1–A2 后运行第一项，完成 A3–A5 后运行第二项。代码在 PyTorch 可用 CUDA 时选择 GPU，普通电脑可用 CPU。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

```shell
python -m pip install torch
python -m test.test_kvcache
python -m test.test_scheduler
```

## 第二步 · 下载 GPT-2 124M 权重

运行下列命令。脚本从 OpenAI 公开存储下载原版 TensorFlow checkpoint、超参数和分词文件，共约 500 MB，保存到项目根目录的 `weights/124M/`。脚本会核对 SHA-256，网络中断后可重跑，已通过校验的文件会跳过。[OpenAI GPT-2 官方下载脚本](https://github.com/openai/gpt-2/blob/master/download_model.py)

```shell
python download_weights.py
```

成功时会显示“权重已就绪”，目录中应有以下 7 个文件。

```text
weights/124M/
  checkpoint
  encoder.json
  hparams.json
  model.ckpt.data-00000-of-00001
  model.ckpt.index
  model.ckpt.meta
  vocab.bpe
```

## 第三步 · 用真实权重检查生成结果

TensorFlow 用于读取 checkpoint，PyTorch 负责推理，`regex` 用于分词。完成 B 组后先检验分块前向，再依次检验 C1–C2 的模型执行器和 C3–C4 的引擎。[TensorFlow 安装说明](https://www.tensorflow.org/install/pip)

```shell
python -m pip install tensorflow numpy regex
python -m test.test_gpt2_paged
python -m test.test_model_runner
python -m test.test_engine
```

分页前向测试会对比整段和分块计算的 logits 及逐层 K/V。引擎测试要求多请求生成的 token ID 与逐请求基线完全一致，还会检查提前遇到 EOS 时的回收情况。

五组测试通过后运行 `python main.py`。输入 `1` 添加一个短 prompt（如 `Once upon a time`），再添加一个较长的 prompt；输入 `2` 开始推理，输入 `3` 查看所有请求结束后还占用了多少物理页。

提交填好的五个 Python 文件、五组测试的运行结果，以及思考题的简答。权重文件只保存在自己的电脑上。

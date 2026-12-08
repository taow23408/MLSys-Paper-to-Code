from config import EngineConfig
from engine.engine import Engine


def main():
    config = EngineConfig(
        num_layers=12,
        hidden_size=768,
        block_size=4,
        num_blocks=512,
        max_model_len=1024,
        max_running=4,
        max_batch_tokens=32,
        prefill_chunk_size=16,
    )

    print("Initializing MiniServing...")
    engine = Engine(config)
    encoder = engine.model_runner.encoder

    # 保存 Prompt，方便展示生成结果
    prompts = {}

    print("MiniServing is ready!")

    while True:
        print("\n========== MiniServing ==========")
        print("1. 添加推理请求")
        print("2. 开始推理")
        print("3. 查看系统状态")
        print("0. 退出系统")
        print("=================================")

        choice = input("请选择: ").strip()

        if choice == "1":
            try:
                prompt = input("请输入 Prompt: ")
                max_new_tokens = int(input("请输入最大生成长度: "))

                rid = engine.add_request(prompt, max_new_tokens)
                prompts[rid] = prompt

                print(f"[SUCCESS] Request {rid} 已加入等待队列")

            except (ValueError, AssertionError) as e:
                print(f"[ERROR] 请求参数不合法: {e}")

        elif choice == "2":
            if not engine.scheduler.has_work:
                print("当前没有待处理请求")
                continue

            print("\n[Engine] Starting inference...")

            results = engine.run()

            for rid, output_ids in results.items():
                # 过滤 EOS，避免显示特殊 Token
                ids = [
                    token_id for token_id in output_ids
                    if token_id != engine.eos_token_id
                ]

                output = encoder.decode(ids)

                print(f"\n---------- Request {rid} ----------")
                print(f"Prompt: {prompts.pop(rid, '')}")
                print(f"Output: {output}")
                print(f"Generated Tokens: {len(output_ids)}")

            print("\n[Engine] All requests finished!")

        elif choice == "3":
            status = engine.stats()
            scheduler = status["scheduler"]
            cache = scheduler["cache"]

            print("\n========== System Status ==========")
            print(f"Waiting Requests : {scheduler['waiting_requests']}")
            print(f"Running Requests : {scheduler['running_requests']}")
            print(f"Total Requests   : {scheduler['total_requests']}")
            print(f"Total KV Blocks  : {cache['total_blocks']}")
            print(f"Used KV Blocks   : {cache['used_blocks']}")
            print(f"Free KV Blocks   : {cache['free_blocks']}")
            print(f"KV Utilization   : {cache['utilization']:.2%}")
            print("===================================")

        elif choice == "0":
            print("MiniServing closed. Goodbye!")
            break

        else:
            print("无效选项，请重新输入")


if __name__ == "__main__":
    main()
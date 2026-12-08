from dataclasses import dataclass

import torch


@dataclass
class EngineConfig:
    num_layers: int = 2
    hidden_size: int = 8
    block_size: int = 4
    num_blocks: int = 32
    max_model_len: int = 64
    max_running: int = 4
    max_batch_tokens: int = 8
    prefill_chunk_size: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

if __name__ == "__main__":
    config = EngineConfig()
    print(config.block_size)  # 4

    config = EngineConfig(block_size=8, num_blocks=64)
    print(config.block_size)  # 8
    print(config.num_blocks)  # 64
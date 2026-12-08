import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import EngineConfig
from engine.kv_cache import PagedKVCache

torch.manual_seed(42)

config = EngineConfig()
cache = PagedKVCache(config)

D = config.hidden_size
device = config.device


# 1. 初始化测试
assert cache.k.shape == (2, 32, 4, 8)
assert cache.v.shape == cache.k.shape
assert len(cache.free_blocks) == 32
assert cache.tables == {}
assert cache.lengths == {}

print("[PASS] Initialization")


# 2. 物理块分配测试
cache.allocate("R0", 9)
cache.allocate("R1", 5)

assert cache.tables["R0"] == [0, 1, 2]
assert cache.tables["R1"] == [3, 4]
assert cache.lengths["R0"] == 0
assert len(cache.free_blocks) == 27

print("[PASS] Allocation")


# 3. 跨 Block 读写测试
k0 = torch.randn(7, D, device=device)
v0 = torch.randn_like(k0)

# 分两次写入，第二次跨越 Block 边界
cache.write(0, "R0", 0, k0[:3], v0[:3])
cache.write(0, "R0", 3, k0[3:], v0[3:])

k, v = cache.read(0, "R0", length=7)

assert torch.equal(k, k0)
assert torch.equal(v, v0)

# 直接检查物理位置
assert torch.equal(cache.k[0, 0], k0[:4])
assert torch.equal(cache.k[0, 1, :3], k0[4:])

print("[PASS] Cross-block write/read")


# 4. 多层隔离与长度提交测试
assert cache.lengths["R0"] == 0

k, v = cache.read(0, "R0")
assert k.shape == (0, D)
assert v.shape == (0, D)

k1 = torch.randn(7, D, device=device)
v1 = torch.randn_like(k1)

cache.write(1, "R0", 0, k1, v1)

# 所有层写入完毕，统一提交长度
cache.set_length("R0", 7)

for layer_id, ref_k, ref_v in [
    (0, k0, v0),
    (1, k1, v1)
]:
    k, v = cache.read(layer_id, "R0")
    assert torch.equal(k, ref_k)
    assert torch.equal(v, ref_v)

assert cache.lengths["R0"] == 7

print("[PASS] Layer isolation and length commit")


# 5. 多请求隔离测试
k2 = torch.randn(5, D, device=device)
v2 = torch.randn_like(k2)

for layer_id in range(config.num_layers):
    cache.write(layer_id, "R1", 0, k2, v2)

cache.set_length("R1", 5)

k, v = cache.read(0, "R1")
assert torch.equal(k, k2)
assert torch.equal(v, v2)

# R1 的写入不能破坏 R0
k, v = cache.read(0, "R0")
assert torch.equal(k, k0)
assert torch.equal(v, v0)

print("[PASS] Request isolation")


# 6. 物理块回收与非连续寻址测试
cache.free("R0")

assert "R0" not in cache.tables
assert "R0" not in cache.lengths
assert len(cache.free_blocks) == 30

# 申请4个 Block，复用之前释放的物理块
cache.allocate("R2", 13)

assert cache.tables["R2"] == [2, 1, 0, 5]
assert cache.lengths["R2"] == 0

# 新请求不能读取旧请求残留的数据
k, v = cache.read(0, "R2")
assert k.shape == (0, D)
assert v.shape == (0, D)

k3 = torch.randn(13, D, device=device)
v3 = torch.randn_like(k3)

for layer_id in range(config.num_layers):
    cache.write(layer_id, "R2", 0, k3, v3)

cache.set_length("R2", 13)

k, v = cache.read(0, "R2")
assert torch.equal(k, k3)
assert torch.equal(v, v3)

# 独立验证物理地址映射
for i in range(13):
    block = cache.tables["R2"][i // config.block_size]
    offset = i % config.block_size

    assert torch.equal(cache.k[0, block, offset], k3[i])
    assert torch.equal(cache.v[0, block, offset], v3[i])

# 确认 R1 仍然没有被破坏
k, v = cache.read(0, "R1")
assert torch.equal(k, k2)
assert torch.equal(v, v2)

print("[PASS] Block reuse and non-contiguous mapping")


# 7. 资源统计与完全回收测试
stats = cache.stats()

assert stats["total_blocks"] == 32
assert stats["used_blocks"] == 6
assert stats["free_blocks"] == 26
assert stats["active_requests"] == 2
assert stats["utilization"] == 6 / 32

cache.free("R1")
cache.free("R2")

assert len(cache.free_blocks) == 32
assert len(set(cache.free_blocks)) == 32
assert set(cache.free_blocks) == set(range(32))
assert cache.tables == {}
assert cache.lengths == {}
assert cache.stats()["utilization"] == 0

print("[PASS] Statistics and resource recovery")

print("\nALL TESTS PASSED!")
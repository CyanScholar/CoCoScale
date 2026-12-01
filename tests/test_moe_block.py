"""MoE block 单元测试：grouped(prefill) 与 bmm(decode) 两条路径数学一致性 + 朴素参考对照。

不依赖完整 checkpoint，随机小权重即可运行：
  .venv/bin/python test_moe_block.py
"""
import os
import torch
import torch.distributed as dist

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29511")
if not dist.is_initialized():
    dist.init_process_group("gloo", rank=0, world_size=1)

from types import SimpleNamespace
from cocoscale.utils.context import set_context, reset_context
from cocoscale.models.qwen3_moe import Qwen3MoeSparseMoeBlock, Qwen3MoeForCausalLM  # noqa
import cocoscale.models  # 触发注册


def make_block(E=8, K=2, H=32, I=16, dtype=torch.float32, device="cpu"):
    cfg = SimpleNamespace(
        num_experts=E, num_experts_per_tok=K, norm_topk_prob=True,
        moe_intermediate_size=I, hidden_size=H,
    )
    torch.manual_seed(0)
    blk = Qwen3MoeSparseMoeBlock(cfg).to(device=device, dtype=dtype)
    with torch.no_grad():
        blk.gate.weight.normal_(0, 0.5)
        blk.w13.normal_(0, 0.1)
        blk.w2.normal_(0, 0.1)
    return blk


def naive_ref(blk, x):
    """逐 token 逐专家朴素实现，作为数学正确性参考。"""
    probs = torch.softmax(blk.gate(x).float(), dim=-1)
    topk_w, topk_i = torch.topk(probs, blk.top_k, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
    topk_w = topk_w.to(x.dtype)
    out = torch.zeros_like(x)
    for t in range(x.size(0)):
        for k in range(blk.top_k):
            e = topk_i[t, k].item()
            h = torch.nn.functional.silu(x[t] @ blk.w13[e][:blk.intermediate_size].t()) \
                * (x[t] @ blk.w13[e][blk.intermediate_size:].t())
            out[t] += topk_w[t, k] * (h @ blk.w2[e].t())
    return out


def main():
    torch.manual_seed(1)
    blk = make_block()
    x = torch.randn(5, 32)  # 5 tokens

    ref = naive_ref(blk, x)

    topk_w, topk_i = blk._route(x)
    g = blk._forward_grouped(x, topk_w, topk_i)
    b = blk._forward_bmm(x, topk_w, topk_i)

    print(f"grouped vs ref : max diff {(g - ref).abs().max().item():.3e}")
    print(f"bmm     vs ref : max diff {(b - ref).abs().max().item():.3e}")
    print(f"grouped vs bmm : max diff {(g - b).abs().max().item():.3e}")

    # 端到端 forward（context 切换 prefill/decode）
    set_context(True)
    y_pre = blk(x)
    reset_context()
    set_context(False)
    y_dec = blk(x)
    reset_context()
    print(f"prefill fwd vs grouped: {(y_pre - g).abs().max().item():.3e}")
    print(f"decode  fwd vs bmm    : {(y_dec - b).abs().max().item():.3e}")

    assert (g - ref).abs().max().item() < 1e-4
    assert (b - ref).abs().max().item() < 1e-4
    print("OK: MoE block math consistent across paths")

    # CUDA 可用时验证 decode 路径可被 CUDA Graph 捕获（图安全性）
    if torch.cuda.is_available():
        dev = "cuda:0"
        blk_g = make_block(device=dev, dtype=torch.bfloat16)
        x_g = torch.randn(16, 32, device=dev, dtype=torch.bfloat16)
        set_context(False)
        for _ in range(3):
            blk_g(x_g)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y_static = blk_g(x_g)
        x_g.copy_(torch.randn_like(x_g))
        graph.replay()
        torch.cuda.synchronize()
        reset_context()
        print("OK: decode (bmm) path captured & replayed under CUDA graph")


if __name__ == "__main__":
    main()

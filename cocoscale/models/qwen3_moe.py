"""
Qwen3 MoE 模型实现（Qwen3-30B-A3B，model_type=qwen3_moe）

复用 qwen3.py 的注意力实现与全部 local_dp / CUDA Graph / segment graph 机制，
仅将每个 decoder layer 的 dense MLP 替换为 MoE block（router + 128 experts，top-8）。
层复制语义与 dense 完全一致：被复制的层段整体（attention + router + 全部 experts）
随 dp_layers deepcopy 到借用 GPU。
"""

import torch
from torch import nn
from transformers import Qwen3MoeConfig

from cocoscale.layers.activation import SiluAndMul
from cocoscale.layers.layernorm import RMSNorm
from cocoscale.layers.linear import ReplicatedLinear
from cocoscale.layers.embed_head import ParallelLMHead
from cocoscale.utils.context import get_context

from cocoscale.models import register_model
from cocoscale.models.qwen3 import Qwen3Attention, Qwen3Model, Qwen3ForCausalLM


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Router + 融合专家权重（w13: [E, 2I, H]，w2: [E, H, I]）。

    两条前向路径，数学上等价：
    - prefill（eager，不进 graph）：按专家分组后逐段 matmul，每个被选中的专家
      权重只读一次；有一次 host sync（bincount -> tolist），prefill 本来就是
      eager 路径，可接受。
    - decode（可被 CUDA Graph 捕获）：对 top_k 循环做 batched bmm，形状只随
      batch bucket 变化，专家选择只是张量内容而非形状，图安全，且无 host sync。
    """

    def __init__(self, config: Qwen3MoeConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = getattr(config, "norm_topk_prob", False)
        self.intermediate_size = config.moe_intermediate_size
        hidden = config.hidden_size
        inter = config.moe_intermediate_size
        self.gate = ReplicatedLinear(hidden, self.num_experts, bias=False)
        self.w13 = nn.Parameter(torch.empty(self.num_experts, 2 * inter, hidden))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, hidden, inter))
        self.act_fn = SiluAndMul()

    def _route(self, x: torch.Tensor):
        # router 在 float32 下做 softmax/topk，与 HF / vLLM 口径一致
        logits = self.gate(x)                        # [T, E]
        probs = torch.softmax(logits.float(), dim=-1)
        topk_w, topk_i = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        return topk_w.to(x.dtype), topk_i

    def _forward_grouped(self, x, topk_w, topk_i):
        # prefill 路径：按专家 id 排序分组，逐段调用 matmul
        T = x.size(0)
        flat = topk_i.reshape(-1)                    # [T*K]
        order = torch.argsort(flat)
        sorted_e = flat[order]
        sorted_w = topk_w.reshape(-1)[order]
        tok_idx = torch.arange(T, device=x.device).repeat_interleave(self.top_k)[order]
        x_sorted = x[tok_idx]
        counts = torch.bincount(sorted_e, minlength=self.num_experts).tolist()
        outs = []
        pos = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            seg = x_sorted[pos:pos + c]
            h = self.act_fn(seg @ self.w13[e].t())   # [c, I]
            outs.append(h @ self.w2[e].t())          # [c, H]
            pos += c
        y_sorted = torch.cat(outs, dim=0) * sorted_w.unsqueeze(1)
        out = torch.zeros_like(x)
        out.index_add_(0, tok_idx, y_sorted)
        return out

    def _forward_bmm(self, x, topk_w, topk_i):
        # decode 路径：形状静态、无 host sync，图安全。
        #
        # 旧实现对 top_k 做 8 次循环，每次 gather 出 [T,2I,H]/[T,H,I] 的专家
        # 权重副本再做 batched GEMV（bmm 的 m=1 情形）。gather 物化一份拷贝，
        # bmm 又整个读一遍同样的字节，相当于每个专家权重被搬运两次；且
        # cuBLAS 对 m=1 的批量矢量矩阵乘效率很差（实测 H20 上仅约 9% 带宽
        # 利用率）。
        #
        # 改为：gate_up 投影用一次稠密 GEMM 过全部 E 个专家（x @ W13_all.T），
        # 权重按原始布局读一次，是高效的 GEMM 形状；topk 选择挪到输出端做
        # gather（对 [T,E,2I] 里选 K 列，代价远小于权重搬运）。down 投影的
        # 输入 h 依赖 topk 选择结果（每个 token 的 K 个专家算出不同的中间
        # 激活），仍需按专家聚合，但已经从"读两遍专家权重"降到"读一遍"。
        T = x.size(0)
        E, twoI, H = self.w13.shape
        I = self.intermediate_size

        # 一次稠密 GEMM：[T,H] @ [H, E*2I] -> [T, E*2I]，专家权重整体只读一次
        gate_up_all = x @ self.w13.reshape(E * twoI, H).t()      # [T, E*2I]
        gate_up_all = gate_up_all.view(T, E, twoI)

        # 输出端 gather：从全量结果里取出被选中的 K 个专家分片
        idx_exp = topk_i.unsqueeze(-1).expand(T, self.top_k, twoI)  # [T,K,2I]
        gate_up_sel = gate_up_all.gather(1, idx_exp)                 # [T,K,2I]
        h = self.act_fn(gate_up_sel)                                 # [T,K,I]

        # down 投影：每个 (token,k) 对用各自专家的 w2，仍是逐专家聚合，
        # 但只在这一段用 bmm（权重体量只有 w13 的一半，且不再重复读 w13）
        w2 = self.w2[topk_i.reshape(-1)]                              # [T*K,H,I]
        y = torch.bmm(h.reshape(T * self.top_k, 1, I), w2.transpose(1, 2))  # [T*K,1,H]
        y = y.view(T, self.top_k, H) * topk_w.unsqueeze(-1)
        return y.sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        topk_w, topk_i = self._route(x)
        if get_context().is_prefill:
            return self._forward_grouped(x, topk_w, topk_i)
        return self._forward_bmm(x, topk_w, topk_i)


class Qwen3MoeDecoderLayer(nn.Module):
    """与 dense Qwen3DecoderLayer 同构，仅 mlp 换成 MoE block。"""

    def __init__(self, config: Qwen3MoeConfig) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', False),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MoeSparseMoeBlock(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3MoeModel(Qwen3Model):
    # 模板方法钩子：复用 Qwen3Model 的全部 local_dp / graph 机制，
    # 只替换 decoder layer 类型（见 qwen3.py 中 decoder_layer_cls 的说明）
    decoder_layer_cls = Qwen3MoeDecoderLayer


@register_model("qwen3_moe")
class Qwen3MoeForCausalLM(Qwen3ForCausalLM):
    # 只打包注意力的 q/k/v；专家权重走 expert_weight_handler 融合进 w13/w2，
    # router 的 mlp.gate.weight 走默认 get_parameter 路径（ReplicatedLinear）
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }

    def __init__(self, config: Qwen3MoeConfig) -> None:
        nn.Module.__init__(self)
        self.model = Qwen3MoeModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
        self.local_dp_enabled = getattr(self.model, "local_dp_enabled", False)

    def expert_weight_handler(self, weight_name: str, loaded_weight: torch.Tensor) -> bool:
        """loader.py 的钩子：把逐专家 checkpoint 权重融合进 w13/w2。

        checkpoint 命名：model.layers.L.mlp.experts.E.{gate,up,down}_proj.weight
        融合布局与 dense 的 gate_up_proj 一致：w13[:I]=gate_proj，w13[I:]=up_proj。
        """
        if ".mlp.experts." not in weight_name:
            return False
        parts = weight_name.split(".")
        # ['model', 'layers', L, 'mlp', 'experts', E, proj, 'weight']
        layer_idx = int(parts[2])
        expert_idx = int(parts[5])
        proj = parts[6]
        moe = self.model.layers[layer_idx].mlp
        I = moe.intermediate_size
        if proj == "gate_proj":
            moe.w13.data[expert_idx, :I].copy_(loaded_weight)
        elif proj == "up_proj":
            moe.w13.data[expert_idx, I:].copy_(loaded_weight)
        elif proj == "down_proj":
            moe.w2.data[expert_idx].copy_(loaded_weight)
        else:
            return False
        return True

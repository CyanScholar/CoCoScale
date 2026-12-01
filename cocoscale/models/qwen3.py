"""
Qwen3 模型实现 - 使用 Mixin 模式重构
支持层迁移、层复制、Attention Offload 等优化功能
"""

import torch
import copy
import os
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config,AutoConfig
from typing import Tuple, Optional

from cocoscale.layers.activation import SiluAndMul
from cocoscale.layers.attention import Attention
from cocoscale.layers.layernorm import RMSNorm
from cocoscale.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from cocoscale.layers.rotary_embedding import get_rope
from cocoscale.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from cocoscale.utils.context import get_context, set_context, Context

# 导入优化 Mixin 和执行逻辑

from cocoscale.models import register_model  # ← 导入装饰器

def _round_up_to_bucket(x: int, max_bs: int) -> int:
    """Round batch size up to the next CUDA-graph bucket.

    Uses the same bucket grid as the no-DP full-model graphs in
    model_runner.capture_cudagraph: {1,2,4,8} plus multiples of 16 up to
    max_bs. Power-of-2 bucketing over-pads by up to 2x (e.g. B=100 -> 128 is
    +28% wasted compute on every graphed layer); the 16-granular grid caps
    padding at ~16 rows while keeping the number of distinct graph keys modest.
    """
    if x <= 8:
        bucket = 1
        while bucket < x:
            bucket *= 2
        return bucket
    bucket = ((x + 15) // 16) * 16
    return min(bucket, max_bs)


def _get_bucketed_shard_split(B: int, shard_sizes: list, max_bs: int) -> tuple:
    """Compute (bucket_B, bucket_shard_sizes) such that:
    - each bucket_shard_sizes[i] >= shard_sizes[i]
    - sum(bucket_shard_sizes) == bucket_B

    All shards pad up to the SAME bucket size: round_up(max(shard_sizes)).
    Runtime shard splits are data-dependent (block_tables[:,0] % 2) and drift
    step to step; symmetric padding collapses every split of a given magnitude
    to ONE graph key, so a startup pre-capture covers all runtime splits and
    no device-wide-sync capture stall ever hits in-flight requests. The cost
    is a few extra padding rows on the smaller shard (only for the replicated
    layers), which is cheap compared to a runtime capture (~0.3s stall).
    bucket_B may exceed max_bs slightly when an imbalanced split rounds up —
    the buffer is only static padding, never real requests.
    """
    sb = _round_up_to_bucket(max(shard_sizes), max_bs)
    bucket_shard_sizes = [sb] * len(shard_sizes)
    bucket_B = sb * len(shard_sizes)
    return bucket_B, bucket_shard_sizes


def fix_qwen3_config_if_big_model(config: Qwen3Config) -> Qwen3Config:
    H = getattr(config, 'hidden_size', None)
    if H is None:
        return config

    # number of transformer layers
    L = getattr(config, 'num_hidden_layers', None) or getattr(config, 'num_layers', None)
    if L is None:
        return config

    # intermediate size (fallback to 4*H if not provided)
    inter = getattr(config, 'intermediate_size', 4 * H)

    # approximate vocab contribution
    vocab = getattr(config, 'vocab_size', 0) or 0

    # estimate parameters
    per_layer = 4 * int(H) * int(H) + 3 * int(H) * int(inter)
    total_params = int(per_layer) * int(L) + 2 * int(H) * int(vocab)

    # apply fixes only for models >= 14 billion parameters
    if total_params >= 13_000_000_000:
        if hasattr(config, 'hidden_size'):
            config.hidden_size = 5120
        if hasattr(config, 'max_position_embeddings'):
            config.max_position_embeddings = 40960

    return config

class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: tuple | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states) # 注意这里的hidden_states 不包含prefix caching命中的部分
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1) # q，k，v都不包含prefix caching命中的部分
        q_by_head = q.view(-1, self.num_heads, self.head_dim)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.view(-1, self.num_kv_heads, self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        q, k = self.rotary_emb(positions, q, k) # 根据position进行旋转位置编码，因为RoPE为绝对位置编码，因此可以这么做
        o = self.attn(q, k, v) # 将q，k，v（不包含prefix caching命中的部分）传入attention计算
        output = self.o_proj(o)
        return output


class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        config = fix_qwen3_config_if_big_model(config)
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
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None: # 第一次计算，没有残差
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states) # 这里的hidden_states 不包含prefix caching命中的部分
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states) # 将positions传入attention计算
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


# ==== CUDA Graph ====
class Qwen3Model(nn.Module):
    # 模板方法钩子：子类（如 Qwen3MoeModel）覆盖此属性即可替换层实现，
    # local_dp / CUDA Graph / segment graph 等机制全部复用，无需复制代码
    decoder_layer_cls = Qwen3DecoderLayer

    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([self.decoder_layer_cls(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        # ===== 修改DP设备配置解析 =====
        # 支持 local_dp_devices 列表（优先）或单个 local_dp_device（向后兼容）
        dp_device = getattr(config, "local_dp_device", None)
        dp_devices = getattr(config, "local_dp_devices", None)
        
        if dp_devices is not None:
            self.local_dp_devices = dp_devices if isinstance(dp_devices, list) else [dp_devices]
        elif dp_device is not None:
            self.local_dp_devices = [dp_device]
        else:
            self.local_dp_devices = []
        
        self.local_dp_start = getattr(config, "local_dp_start_layer", None)
        self.local_dp_end = getattr(config, "local_dp_end_layer", None)
        self.local_dp_degree = len(self.local_dp_devices)
        
        # 更新启用判断条件
        self.local_dp_enabled = (
            self.local_dp_start is not None and
            self.local_dp_end is not None and
            self.local_dp_degree > 0 and
            0 <= self.local_dp_start < self.local_dp_end <= len(self.layers)
        )
        # ============================
        
        # CUDA Graph相关
        self.use_cuda_graph = getattr(config, "use_cuda_graph", True)
        if os.environ.get("COCOSCALE_DISABLE_DECODE_GRAPH", "0") != "0":
            self.use_cuda_graph = False
        self.decode_graph_cache = {}
        # Single-device CUDA graphs for the NON-replicated layer segments
        # (front [0,start) and back [end,len)). Keyed by (tag, B). Without
        # these, the 26/36 non-replicated layers run eager python for-loops
        # during DP decode, which is the throughput bottleneck vs the paper
        # (which graph-captures ALL layers). See 5-system.tex:44-52.
        self.segment_graph_cache = {}
        self.graph_pool_handle = None
        # Env-gated DP decode profiling (COCOSCALE_PROFILE_DP=1).
        self._dp_prof = os.environ.get("COCOSCALE_PROFILE_DP", "0") == "1"
        self._prof_acc = {}
        self._prof_n = 0
        
        if self.local_dp_enabled:
            # ===== 修改为每个DP设备创建副本和stream =====
            target_devices = []
            for dev in self.local_dp_devices:
                if isinstance(dev, int):
                    target_devices.append(torch.device(f"cuda:{dev}"))
                else:
                    target_devices.append(torch.device(dev))
            
            self._dp_target_devices = target_devices
            
            # 为每个设备创建独立的dp_layers
            #
            # 注意：此时 k_cache/v_cache 还是 layer 初始化时的空 tensor
            # 占位符（真正的 kv_cache 分配在 ModelRunner.allocate_kv_cache()
            # 里，发生在模型构造之后），所以这里直接 deepcopy 是安全的——
            # 不会像 setup_dynamic_dp() 运行时那样克隆到整个 kv_cache 存储。
            self.dp_layers = nn.ModuleList()
            for idx, target_device in enumerate(target_devices):
                device_layers = nn.ModuleList()
                for i in range(self.local_dp_start, self.local_dp_end):
                    replica = copy.deepcopy(self.layers[i]).to(target_device)
                    # 标记副本属性
                    for m in replica.modules():
                        if hasattr(m, "k_cache") and hasattr(m, "v_cache"):
                            setattr(m, "is_replica", True)
                            setattr(m, "replica_device", target_device)
                            setattr(m, "replica_id", idx)
                    device_layers.append(replica)
                self.dp_layers.append(device_layers)
            
            # 创建streams（主设备stream + 每个DP设备stream）
            self.stream0 = torch.cuda.Stream(device=self.layers[0].self_attn.qkv_proj.weight.device)
            self.dp_streams = [torch.cuda.Stream(device=dev) for dev in target_devices]
            # ==========================================
        else:
            self.dp_layers = None
            self.dp_streams = None
            self.stream0 = None
            self._dp_target_devices = []

    def setup_dynamic_dp(self, start_layer, end_layer, devices):
        """Enable layer-wise DP at runtime (CoCoScale dynamic scaling).

        Creates dp_layers by copying weights to target devices.
        Returns dict with setup info. Caller must allocate KV cache separately.
        """
        import time as _time
        t0 = _time.perf_counter()
        timings = {}

        if not devices:
            return {"success": False, "error": "no devices specified"}

        if self.local_dp_enabled:
            return {"success": False, "error": "DP already enabled"}

        target_devices = []
        for dev in devices:
            if isinstance(dev, int):
                target_devices.append(torch.device(f"cuda:{dev}"))
            else:
                target_devices.append(torch.device(dev))

        self.local_dp_start = start_layer
        self.local_dp_end = end_layer
        self.local_dp_devices = devices
        self.local_dp_degree = len(devices)

        # Create dp_layers (copy weights to target device, avoid copying KV cache).
        #
        # k_cache/v_cache on a live layer are *views* into the model runner's
        # single giant kv_cache tensor (module.k_cache = self.kv_cache[0, layer_id]).
        # copy.deepcopy() clones the view's underlying storage in full BEFORE we
        # get a chance to null the reference out, so nulling k_cache/v_cache
        # after the deepcopy (as this used to do) is too late — it still
        # allocates a clone the size of the *entire* KV cache pool (dozens of
        # GiB, scaling with num_kvcache_blocks) and OOMs. Work around it by
        # temporarily swapping the cache tensors for empty placeholders on the
        # source layer, deepcopy-ing that, then restoring the source layer's
        # real cache. deepcopy only ever sees the placeholders.
        t_weight_start = _time.perf_counter()
        self.dp_layers = nn.ModuleList()
        empty = torch.tensor([])
        for idx, target_device in enumerate(target_devices):
            device_layers = nn.ModuleList()
            for i in range(start_layer, end_layer):
                src_layer = self.layers[i]
                saved_caches = []
                for m in src_layer.modules():
                    if hasattr(m, "k_cache") and hasattr(m, "v_cache"):
                        saved_caches.append((m, m.k_cache, m.v_cache))
                        m.k_cache = empty
                        m.v_cache = empty
                try:
                    replica = copy.deepcopy(src_layer)
                finally:
                    for m, k_cache, v_cache in saved_caches:
                        m.k_cache = k_cache
                        m.v_cache = v_cache
                replica = replica.to(target_device)
                for m in replica.modules():
                    if hasattr(m, "k_cache") and hasattr(m, "v_cache"):
                        setattr(m, "is_replica", True)
                        setattr(m, "replica_device", target_device)
                        setattr(m, "replica_id", idx)
                device_layers.append(replica)
            self.dp_layers.append(device_layers)
        timings["weight_copy"] = _time.perf_counter() - t_weight_start

        # Create streams
        t_stream_start = _time.perf_counter()
        self.stream0 = torch.cuda.Stream(device=self.layers[0].self_attn.qkv_proj.weight.device)
        self.dp_streams = [torch.cuda.Stream(device=dev) for dev in target_devices]
        timings["stream_create"] = _time.perf_counter() - t_stream_start

        # Only enable after successful setup
        self._dp_target_devices = target_devices
        self.local_dp_enabled = True
        elapsed = _time.perf_counter() - t0
        timings["total"] = elapsed
        return {
            "success": True,
            "start_layer": start_layer,
            "end_layer": end_layer,
            "devices": devices,
            "n_replica_layers": end_layer - start_layer,
            "setup_time": elapsed,
            "breakdown": timings,
        }

    def teardown_dynamic_dp(self):
        """Disable layer-wise DP at runtime (CoCoScale scale down)."""
        if not self.local_dp_enabled:
            return {"success": False, "error": "DP not enabled"}

        # Free dp_layers memory
        if self.dp_layers is not None:
            for device_layers in self.dp_layers:
                del device_layers
            self.dp_layers = None
        self.dp_streams = None
        self.stream0 = None
        self._dp_target_devices = []
        self.local_dp_enabled = False

        torch.cuda.empty_cache()
        return {"success": True}

    def _capture_decode_graph(self, B, shard_sizes, positions, hidden_states, residual, ctx):
        """Capture decode-stage CUDA graphs for a bucketed batch size and shard split.

        Uses batch-size bucketing ({1,2,4,8}+16k) and per-shard padding so that
        the runtime reuses a small set of graphs instead of capturing one per
        exact (B, shard_sizes).  Padding rows are zero-filled and execute on the
        same shard as the real rows they extend; their outputs are discarded.
        """
        import torch.cuda.nvtx as nvtx

        num_shards = self.local_dp_degree + 1
        if B < num_shards:
            print(f"Batch size {B} too small for {num_shards} shards, need at least {num_shards}")
            return None
        # Capture-time safety: serialize with in-flight replay/default-stream
        # work (races with capture caused illegal memory access on PyTorch 2.6).
        torch.cuda.synchronize()
        assert len(shard_sizes) == num_shards and sum(shard_sizes) == B, \
            f"shard_sizes {shard_sizes} must sum to B={B} across {num_shards} shards"

        max_bs = getattr(self.config, 'max_num_seqs', 256)
        bucket_B, bucket_shard_sizes = _get_bucketed_shard_split(B, shard_sizes, max_bs)

        start, end = self.local_dp_start, self.local_dp_end
        dev0 = hidden_states.device

        # Offsets into the *actual* data (used by the caller for slicing).
        actual_offsets = [0]
        for size in shard_sizes[:-1]:
            actual_offsets.append(actual_offsets[-1] + size)
        actual_offsets.append(B)

        # Offsets into the bucketed buffers.
        bucket_offsets = [0]
        for size in bucket_shard_sizes[:-1]:
            bucket_offsets.append(bucket_offsets[-1] + size)
        bucket_offsets.append(bucket_B)

        # 准备每个shard的静态buffer
        static_inputs = []
        static_outputs = []
        graphs = []

        # 获取最大block表大小
        max_blocks = None
        if ctx.block_tables is not None:
            cur_max_blocks = ctx.block_tables.shape[1]
            max_blocks = int(cur_max_blocks * 1.5)  # 预留50%空间

        # Warmup和捕获每个shard的graph
        for i in range(num_shards):
            s, e = actual_offsets[i], actual_offsets[i+1]
            bucket_size = bucket_shard_sizes[i]
            is_main_shard = (i == 0)

            # 准备该shard的数据（实际数据 + zero padding 到 bucket size）
            pos = torch.zeros(bucket_size, dtype=positions.dtype, device=dev0)
            pos[:e-s] = positions[s:e]
            hs = torch.zeros(bucket_size, hidden_states.size(1),
                             dtype=hidden_states.dtype, device=dev0)
            hs[:e-s] = hidden_states[s:e]
            if residual is not None:
                res = torch.zeros(bucket_size, residual.size(1),
                                  dtype=residual.dtype, device=dev0)
                res[:e-s] = residual[s:e]
            else:
                res = None
            sm = torch.zeros(bucket_size, dtype=ctx.slot_mapping.dtype, device=dev0)
            sm[:e-s] = ctx.slot_mapping[s:e]
            cl = torch.zeros(bucket_size, dtype=ctx.context_lens.dtype, device=dev0)
            cl[:e-s] = ctx.context_lens[s:e]
            bt = None
            if ctx.block_tables is not None:
                bt = torch.zeros((bucket_size, ctx.block_tables.shape[1]),
                                 dtype=ctx.block_tables.dtype, device=dev0)
                bt[:e-s] = ctx.block_tables[s:e]

            if is_main_shard:
                stream = self.stream0
                layers = self.layers  # 主设备使用完整的layers
                device = dev0
            else:
                device = self._dp_target_devices[i-1]
                stream = self.dp_streams[i-1]
                layers = self.dp_layers[i-1]  # DP设备使用其对应的副本layers
                # 将数据移动到目标设备
                pos = pos.to(device)
                hs = hs.to(device)
                res = res.to(device) if res is not None else None
                sm = sm.to(device)
                cl = cl.to(device)
                bt = bt.to(device) if bt is not None else None

            # 为block_tables创建固定大小的buffer
            if bt is not None:
                fixed_bt = torch.zeros((bucket_size, max_blocks), dtype=bt.dtype, device=bt.device)
                fixed_bt[:, :bt.shape[1]] = bt
                bt = fixed_bt

            # Warmup
            for _ in range(3):
                with torch.cuda.stream(stream):
                    set_context(False, slot_mapping=sm, context_lens=cl, block_tables=bt)
                    tmp_hs, tmp_res = hs, res
                    for j in range(start, end):
                        layer_idx = j if is_main_shard else j - start
                        tmp_hs, tmp_res = layers[layer_idx](pos, tmp_hs, tmp_res)

            # 捕获Graph
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=self.graph_pool_handle):
                set_context(False, slot_mapping=sm, context_lens=cl, block_tables=bt)
                out_hs, out_res = hs, res
                for j in range(start, end):
                    layer_idx = j if is_main_shard else j - start
                    out_hs, out_res = layers[layer_idx](pos, out_hs, out_res)

            graphs.append(graph)
            static_inputs.append({
                'positions': pos,
                'hidden_states': hs,
                'residual': res,
                'slot_mapping': sm,
                'context_lens': cl,
                'block_tables': bt,
            })
            static_outputs.append({
                'hidden_states': out_hs,
                'residual': out_res,
            })

        torch.cuda.synchronize()
        print(f"Graph capture completed for batch size {B} (bucket {bucket_B}), shard_sizes={shard_sizes} (bucket {bucket_shard_sizes})")

        return {
            'graphs': graphs,
            'max_blocks': max_blocks,
            'static_inputs': static_inputs,
            'static_outputs': static_outputs,
            'shard_sizes': shard_sizes,
            'bucket_shard_sizes': bucket_shard_sizes,
            'actual_offsets': actual_offsets,
        }

    @torch.inference_mode()
    def pre_capture_dp_decode_graphs(self, bucket_list=None, splits=None, max_blocks=None):
        """Eagerly capture DP decode CUDA graphs with dummy inputs.

        Used for shared-GPU replication: the borrower captures graphs on the
        lender's GPU while that GPU is IDLE (e.g., at startup before the lender
        instance begins serving). Once captured, runtime decode only needs
        graph.replay(), which does NOT call the device-wide synchronize that
        collides with the lender's in-flight kernels — so the two instances can
        safely share the GPU afterward.

        The shard split is data-dependent at runtime (block_tables[:,0] % 2),
        but the symmetric shard buckets in _get_bucketed_shard_split collapse
        every split of a given size to one graph key, so pre-capturing the
        bucket grid covers ALL runtime splits — no runtime capture stalls.
        """
        if not self.local_dp_enabled:
            return {"success": False, "error": "DP not enabled"}
        from cocoscale.utils.context import Context
        max_bs = getattr(self.config, 'max_num_seqs', 256)
        num_shards = self.local_dp_degree + 1
        if bucket_list is None:
            bucket_list = [1, 2, 4, 8] + [b for b in range(16, max_bs + 1, 16)]
        if splits is None:
            # balanced + mild skews that share the same 16-granular buckets
            splits = [0.5, 0.6, 0.4]
        hidden_size = self.config.hidden_size
        dev0 = self.layers[0].self_attn.qkv_proj.weight.device
        # dummy activations must match the model weight dtype (bf16) or the
        # capture-time matmuls raise "expected mat1 and mat2 same dtype".
        act_dtype = self.layers[0].self_attn.qkv_proj.weight.dtype
        if max_blocks is None:
            max_blocks = (getattr(self.config, 'max_model_len', 8192) + 255) // 256
            max_blocks = int(max_blocks * 1.5)

        captured = 0
        for B in bucket_list:
            if B < num_shards:
                continue
            for frac in splits:
                s0 = max(1, min(B - num_shards + 1, int(round(B * frac))))
                shard_sizes = [s0, B - s0]
                bucket_B, bucket_shard_sizes = _get_bucketed_shard_split(B, shard_sizes, max_bs)
                graph_key = (bucket_B, tuple(bucket_shard_sizes))
                if graph_key in self.decode_graph_cache and self.decode_graph_cache[graph_key] is not None:
                    continue
                positions = torch.zeros(B, dtype=torch.int64, device=dev0)
                hidden_states = torch.zeros(B, hidden_size, dtype=act_dtype, device=dev0)
                residual = torch.zeros(B, hidden_size, dtype=act_dtype, device=dev0)
                slot_mapping = torch.zeros(B, dtype=torch.int32, device=dev0)
                context_lens = torch.zeros(B, dtype=torch.int32, device=dev0)
                block_tables = torch.zeros((B, max_blocks), dtype=torch.int32, device=dev0)
                ctx = Context(False, slot_mapping=slot_mapping, context_lens=context_lens,
                              block_tables=block_tables)
                gd = self._capture_decode_graph(B, shard_sizes, positions, hidden_states,
                                                residual, ctx)
                self.decode_graph_cache[graph_key] = gd
                captured += 1

        # Also pre-capture the front/back segment graphs for every bucket:
        # each runtime capture is a device-wide sync stall (~0.3s) for all
        # in-flight requests, so leaving them to lazy capture would tax the
        # first minutes of serving.
        seg_captured = 0
        start, end = self.local_dp_start, self.local_dp_end
        for B in bucket_list:
            bucket_B = _round_up_to_bucket(B, max_bs)
            positions = torch.zeros(B, dtype=torch.int64, device=dev0)
            hidden_states = torch.zeros(B, hidden_size, dtype=act_dtype, device=dev0)
            residual = torch.zeros(B, hidden_size, dtype=act_dtype, device=dev0)
            slot_mapping = torch.zeros(B, dtype=torch.int32, device=dev0)
            context_lens = torch.zeros(B, dtype=torch.int32, device=dev0)
            block_tables = torch.zeros((B, max_blocks), dtype=torch.int32, device=dev0)
            ctx = Context(False, slot_mapping=slot_mapping, context_lens=context_lens,
                          block_tables=block_tables)
            for tag, layer_indices in (("front", list(range(start))),
                                       ("back", list(range(end, len(self.layers))))):
                if len(layer_indices) == 0:
                    continue
                key = (tag, bucket_B)
                if key in self.segment_graph_cache and self.segment_graph_cache[key] is not None:
                    continue
                self.segment_graph_cache[key] = self._capture_segment_graph(
                    tag, layer_indices, B, positions, hidden_states, residual, ctx)
                seg_captured += 1
        return {"success": True, "captured": captured, "seg_captured": seg_captured,
                "buckets": len(bucket_list)}

    def _capture_segment_graph(self, tag, layer_indices, B, positions, hidden_states, residual, ctx):
        """Capture a single-device CUDA graph over a contiguous NON-replicated
        layer segment (front [0,start) or back [end,len)) for a bucketed decode
        batch on dev0.

        Uses batch-size bucketing so the runtime reuses a small set of graphs.
        Padding rows are zero-filled and their outputs are discarded.
        """
        # Capture-time safety: a device-wide sync here serializes with any
        # in-flight replay/default-stream work (the old code instead did a
        # torch.cuda.synchronize() after EVERY replay, which stalled the CPU
        # pipeline every decode step). Capture is rare; replay is now sync-free.
        torch.cuda.synchronize()
        dev0 = hidden_states.device
        max_bs = getattr(self.config, 'max_num_seqs', 256)
        bucket_B = _round_up_to_bucket(B, max_bs)

        # Build bucket-sized buffers, zero-padded beyond the actual B rows.
        pos = torch.zeros(bucket_B, dtype=positions.dtype, device=dev0)
        pos[:B] = positions
        hs = torch.zeros(bucket_B, hidden_states.size(1), dtype=hidden_states.dtype, device=dev0)
        hs[:B] = hidden_states
        if residual is not None:
            res = torch.zeros(bucket_B, residual.size(1), dtype=residual.dtype, device=dev0)
            res[:B] = residual
        else:
            res = None
        sm = torch.zeros(bucket_B, dtype=ctx.slot_mapping.dtype, device=dev0)
        sm[:B] = ctx.slot_mapping
        cl = torch.zeros(bucket_B, dtype=ctx.context_lens.dtype, device=dev0)
        cl[:B] = ctx.context_lens
        bt = None
        if ctx.block_tables is not None:
            bt = torch.zeros((bucket_B, ctx.block_tables.shape[1]), dtype=ctx.block_tables.dtype, device=dev0)
            bt[:B] = ctx.block_tables

        max_blocks = None
        if bt is not None:
            max_blocks = int(bt.shape[1] * 1.5)  # 预留50%空间
            fixed_bt = torch.zeros((bucket_B, max_blocks), dtype=bt.dtype, device=dev0)
            fixed_bt[:, :bt.shape[1]] = bt
            bt = fixed_bt

        # Warmup (3 iters) so cuBLAS/allocator state is stable before capture.
        for _ in range(3):
            set_context(False, slot_mapping=sm, context_lens=cl, block_tables=bt)
            tmp_hs, tmp_res = hs, res
            for j in layer_indices:
                tmp_hs, tmp_res = self.layers[j](pos, tmp_hs, tmp_res)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            set_context(False, slot_mapping=sm, context_lens=cl, block_tables=bt)
            out_hs, out_res = hs, res
            for j in layer_indices:
                out_hs, out_res = self.layers[j](pos, out_hs, out_res)

        torch.cuda.synchronize()
        print(f"[segment-graph] captured '{tag}' layers={layer_indices[0]}..{layer_indices[-1]} B={B} bucket={bucket_B} max_blocks={max_blocks}")

        return {
            'graph': graph,
            'max_blocks': max_blocks,
            'actual_B': B,
            'bucket_B': bucket_B,
            'static_inputs': {
                'positions': pos,
                'hidden_states': hs,
                'residual': res,
                'slot_mapping': sm,
                'context_lens': cl,
                'block_tables': bt,
            },
            'static_outputs': {
                'hidden_states': out_hs,
                'residual': out_res,
            },
        }

    def _run_segment(self, tag, layer_indices, positions, hidden_states, residual, ctx):
        """Execute a non-replicated layer segment via CUDA graph on dev0.

        Falls back to eager if use_cuda_graph is off or the segment is empty.
        Returns (hidden_states, residual). Runs on the default stream so it
        composes naturally with surrounding eager ops (embed_tokens, torch.cat
        merge after DP decode).
        """
        if len(layer_indices) == 0:
            return hidden_states, residual
        if not self.use_cuda_graph:
            for j in layer_indices:
                hidden_states, residual = self.layers[j](positions, hidden_states, residual)
            return hidden_states, residual

        B = positions.size(0)
        max_bs = getattr(self.config, 'max_num_seqs', 256)
        bucket_B = _round_up_to_bucket(B, max_bs)
        key = (tag, bucket_B)
        gd = self.segment_graph_cache.get(key)

        # Recapture if missing, or if block_tables outgrew the reserved width.
        need_capture = gd is None
        if gd is not None and ctx.block_tables is not None:
            sbt = gd['static_inputs']['block_tables']
            if sbt is not None and ctx.block_tables.shape[1] > sbt.shape[1]:
                need_capture = True
        if need_capture:
            gd = self._capture_segment_graph(tag, layer_indices, B, positions,
                                             hidden_states, residual, ctx)
            self.segment_graph_cache[key] = gd

        si = gd['static_inputs']
        # Zero only the PADDING rows of the small index tensors. Padding-row
        # hidden/residual values are harmless (every op is row-independent and
        # padding outputs are discarded), but padding-row slot_mapping feeds
        # store_kvcache: a stale slot id would scribble on a live sequence's
        # KV, so it must be neutralized. Zeroing keeps the exact current
        # semantics (padding rows write slot 0, as before).
        bucket_B = gd['bucket_B']
        if B < bucket_B:
            si['slot_mapping'][B:].zero_()
            si['context_lens'][B:].zero_()
            if si['block_tables'] is not None:
                si['block_tables'][B:].zero_()
        si['positions'][:B].copy_(positions)
        si['hidden_states'][:B].copy_(hidden_states)
        if residual is not None and si['residual'] is not None:
            si['residual'][:B].copy_(residual)
        si['slot_mapping'][:B].copy_(ctx.slot_mapping)
        si['context_lens'][:B].copy_(ctx.context_lens)
        if ctx.block_tables is not None and si['block_tables'] is not None:
            si['block_tables'][:B, :ctx.block_tables.shape[1]].copy_(ctx.block_tables)
        gd['graph'].replay()
        # CUDA graph replay does not re-execute the Python set_context() call
        # captured inside the graph, so the global context stays stale. Restore
        # it so subsequent eager ops (merge, back segment, norm) see the current
        # full-batch context.
        set_context(ctx.is_prefill, ctx.cu_seqlens_q, ctx.cu_seqlens_k,
                    ctx.max_seqlen_q, ctx.max_seqlen_k, ctx.slot_mapping,
                    ctx.context_lens, ctx.block_tables)

        out = gd['static_outputs']
        return out['hidden_states'][:B].clone(), out['residual'][:B].clone() if out['residual'] is not None else None

    def _decode_shard_ids(self, ctx, positions):
        """Return a [B] tensor assigning each decode sequence to shard 0/1.

        Uses the first block table id when available, otherwise derives a
        stable block id from the slot mapping (block_size = 256), and finally
        falls back to the position parity.
        """
        if ctx.block_tables is not None and ctx.block_tables.numel() > 0:
            return ctx.block_tables[:, 0].long() % 2
        if ctx.slot_mapping is not None and ctx.slot_mapping.numel() > 0:
            return (ctx.slot_mapping // 256) % 2
        return positions % 2

    def _run_replicated_layers_single_shard(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx,
        use_dp_layers: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Run the replicated [start, end) layers on a single shard.

        If use_dp_layers is False, runs the original layers on the main device.
        If True, runs the first DP replica on its device and moves the result
        back to the main device. The original context is always restored.
        """
        start, end = self.local_dp_start, self.local_dp_end
        ctx_orig = (ctx.is_prefill, ctx.cu_seqlens_q, ctx.cu_seqlens_k,
                    ctx.max_seqlen_q, ctx.max_seqlen_k, ctx.slot_mapping,
                    ctx.context_lens, ctx.block_tables)

        if not use_dp_layers:
            set_context(*ctx_orig)
            for j in range(start, end):
                hidden_states, residual = self.layers[j](positions, hidden_states, residual)
            set_context(*ctx_orig)
            return hidden_states, residual

        dev0 = hidden_states.device
        dp_dev = self._dp_target_devices[0]
        stream = self.dp_streams[0]

        start_event = torch.cuda.Event()
        start_event.record(torch.cuda.current_stream(dev0))
        with torch.cuda.stream(stream):
            stream.wait_event(start_event)
            if ctx.is_prefill:
                cuq_d = ctx.cu_seqlens_q.to(dp_dev, non_blocking=True) if ctx.cu_seqlens_q is not None else None
                cuk_d = ctx.cu_seqlens_k.to(dp_dev, non_blocking=True) if ctx.cu_seqlens_k is not None else None
                sm_d = ctx.slot_mapping.to(dp_dev, non_blocking=True) if ctx.slot_mapping is not None else None
                bt_d = ctx.block_tables.to(dp_dev, non_blocking=True) if ctx.block_tables is not None else None
                set_context(True, cuq_d, cuk_d, ctx.max_seqlen_q, ctx.max_seqlen_k,
                            sm_d, None, bt_d)
            else:
                sm_d = ctx.slot_mapping.to(dp_dev, non_blocking=True) if ctx.slot_mapping is not None else None
                cl_d = ctx.context_lens.to(dp_dev, non_blocking=True) if ctx.context_lens is not None else None
                bt_d = ctx.block_tables.to(dp_dev, non_blocking=True) if ctx.block_tables is not None else None
                set_context(False, slot_mapping=sm_d, context_lens=cl_d, block_tables=bt_d)

            pos_d = positions.to(dp_dev, non_blocking=True)
            hs_d = hidden_states.to(dp_dev, non_blocking=True)
            res_d = residual.to(dp_dev, non_blocking=True) if residual is not None else None

            for j in range(start, end):
                hs_d, res_d = self.dp_layers[0][j - start](pos_d, hs_d, res_d)

            hs_back = hs_d.to(dev0, non_blocking=True)
            res_back = res_d.to(dev0, non_blocking=True) if res_d is not None else None

        # Event-based ordering: the default stream waits for the replica
        # stream instead of blocking the host with stream.synchronize().
        done_event = torch.cuda.Event()
        done_event.record(stream)
        torch.cuda.current_stream(dev0).wait_event(done_event)
        set_context(*ctx_orig)
        return hs_back, res_back

    def _prof_mark(self, name, t_prev):
        """Accumulate a profiling phase (host wall time; the DP decode path has
        enough stream.synchronize() calls that host time tracks GPU time)."""
        import time as _time
        now = _time.perf_counter()
        self._prof_acc[name] = self._prof_acc.get(name, 0.0) + (now - t_prev)
        return now

    def _prof_flush(self, B):
        self._prof_n += 1
        self._prof_acc["_B"] = self._prof_acc.get("_B", 0) + B
        self._prof_acc["_wn"] = self._prof_acc.get("_wn", 0) + 1
        if self._prof_n % 200 == 0:
            wn = self._prof_acc["_wn"]
            parts = " ".join(f"{k}={v/wn*1e3:.2f}ms" for k, v in self._prof_acc.items()
                             if not k.startswith("_"))
            total = sum(v for k, v in self._prof_acc.items() if not k.startswith("_"))
            print(f"[DP-PROF] steps={self._prof_n} avg_B={self._prof_acc['_B']/wn:.0f} "
                  f"total={total/wn*1e3:.2f}ms | {parts} | "
                  f"n_decode={self._prof_acc.get('_n_decode',0)} "
                  f"avg_Ball={self._prof_acc.get('_Ball',0)/max(1,self._prof_acc.get('_n_decode',1)):.0f} "
                  f"n_single={self._prof_acc.get('_n_single',0)}", flush=True)
            self._prof_acc = {}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        import torch.cuda.nvtx as nvtx
        
        if not self.local_dp_enabled:
            for layer in self.layers:
                hidden_states, residual = layer(positions, hidden_states, residual)
            hidden_states, _ = self.norm(hidden_states, residual)
            return hidden_states
        
        start = self.local_dp_start
        end = self.local_dp_end

        ctx = get_context()

        # 前面的层 [0, start)
        # Decode: run via a captured segment graph (paper graph-captures ALL
        # layers, not just the replicated ones). Prefill: eager, since prefill
        # has variable token counts and is not graph-capturable anyway.
        _prof = self._dp_prof and not ctx.is_prefill
        if _prof:
            import time as _time
            _t = _time.perf_counter()
        if (not ctx.is_prefill and self.use_cuda_graph and positions.size(0) > 0 and
                os.environ.get("COCOSCALE_DISABLE_FRONT_SEGMENT_GRAPH", "0") == "0"):
            hidden_states, residual = self._run_segment(
                "front", list(range(start)), positions, hidden_states, residual, ctx)
            # NOTE: no device-wide sync here anymore. Replay-time ordering is
            # guaranteed by events (inputs_ready_event below); capture-time
            # safety is handled by a sync inside the capture path itself.
        else:
            for i in range(start):
                hidden_states, residual = self.layers[i](positions, hidden_states, residual)
        if _prof:
            _t = self._prof_mark("front_seg", _t)

        dev0 = hidden_states.device

        # ===== Stable shard-assignment helpers =====
        # The DP path uses two independent KV caches (self.kv_cache on dev0 and
        # dp_kv_cache on the DP device). If a request moves from the main shard
        # to the DP shard between prefill and decode, the new shard's KV cache
        # is missing the previously-stored tokens and the model outputs garbage
        # / EOS early. We therefore pin each sequence to a fixed shard for its
        # whole lifetime, derived from a stable sequence id (first block id).
        def _stable_shard_ids(block_tables, slot_mapping, cu_seqlens_q):
            B = cu_seqlens_q.numel() - 1
            if block_tables is not None and block_tables.numel() > 0:
                # First block id is stable for the lifetime of a sequence.
                return block_tables[:, 0].long() % 2
            # Fallback for prefill without block tables: derive first block id
            # from the first slot mapping of each sequence (block_size = 256).
            shard_ids = torch.zeros(B, dtype=torch.long, device=slot_mapping.device)
            if slot_mapping.numel() == 0:
                return shard_ids  # all main shard; caller will fallback anyway
            for i in range(B):
                tok_start = cu_seqlens_q[i].item()
                if tok_start < slot_mapping.numel():
                    first_slot = slot_mapping[tok_start].item()
                    shard_ids[i] = (first_slot // 256) % 2
            return shard_ids

        # ===== Prefill stable DP path =====
        if ctx.is_prefill:
            nvtx.range_push("prefill_data_prepare")
            B = ctx.cu_seqlens_q.numel() - 1

            if B == 0:
                nvtx.range_pop()
                for i in range(end, len(self.layers)):
                    hidden_states, residual = self.layers[i](positions, hidden_states, residual)
                hidden_states, _ = self.norm(hidden_states, residual)
                return hidden_states

            seq_shard = _stable_shard_ids(ctx.block_tables, ctx.slot_mapping, ctx.cu_seqlens_q)
            idx0 = (seq_shard == 0).nonzero(as_tuple=True)[0]
            idx1 = (seq_shard == 1).nonzero(as_tuple=True)[0]

            # Fallback to single-path if one shard is empty.
            if idx0.numel() == 0 or idx1.numel() == 0:
                nvtx.range_pop()
                use_dp_layers = idx0.numel() == 0  # all sequences belong to shard 1
                hidden_states, residual = self._run_replicated_layers_single_shard(
                    positions, hidden_states, residual, ctx, use_dp_layers)
                for i in range(end, len(self.layers)):
                    hidden_states, residual = self.layers[i](positions, hidden_states, residual)
                hidden_states, _ = self.norm(hidden_states, residual)
                return hidden_states

            # Gather token indices for each shard. Pull the small metadata to
            # the host with ONE sync each (the old per-sequence .item() loop
            # did 5 blocking syncs per sequence, which serialized prefill).
            cuq_l = ctx.cu_seqlens_q.tolist()
            cuk_l = ctx.cu_seqlens_k.tolist()
            ss_l = seq_shard.tolist()
            token_idx0, token_idx1 = [], []
            cuq0, cuq1 = [0], [0]
            cuk0, cuk1 = [0], [0]
            for i in range(B):
                q_s, q_e = cuq_l[i], cuq_l[i + 1]
                k_s, k_e = cuk_l[i], cuk_l[i + 1]
                if ss_l[i] == 0:
                    token_idx0.extend(range(q_s, q_e))
                    cuq0.append(cuq0[-1] + (q_e - q_s))
                    cuk0.append(cuk0[-1] + (k_e - k_s))
                else:
                    token_idx1.extend(range(q_s, q_e))
                    cuq1.append(cuq1[-1] + (q_e - q_s))
                    cuk1.append(cuk1[-1] + (k_e - k_s))

            tok_idx0_t = torch.tensor(token_idx0, dtype=torch.long, device=dev0)
            tok_idx1_t = torch.tensor(token_idx1, dtype=torch.long, device=dev0)

            pos0, pos1 = positions[tok_idx0_t], positions[tok_idx1_t]
            hs0, hs1 = hidden_states[tok_idx0_t], hidden_states[tok_idx1_t]
            res0 = None if residual is None else residual[tok_idx0_t]
            res1 = None if residual is None else residual[tok_idx1_t]
            sm0, sm1 = ctx.slot_mapping[tok_idx0_t], ctx.slot_mapping[tok_idx1_t]
            bt0 = ctx.block_tables[idx0] if ctx.block_tables is not None else None
            bt1 = ctx.block_tables[idx1] if ctx.block_tables is not None else None

            cuq0_t = torch.tensor(cuq0, dtype=torch.int32, device=dev0)
            cuq1_t = torch.tensor(cuq1, dtype=torch.int32, device=dev0)
            cuk0_t = torch.tensor(cuk0, dtype=torch.int32, device=dev0)
            cuk1_t = torch.tensor(cuk1, dtype=torch.int32, device=dev0)

            ctx_orig = (ctx.is_prefill, ctx.cu_seqlens_q, ctx.cu_seqlens_k,
                        ctx.max_seqlen_q, ctx.max_seqlen_k, ctx.slot_mapping,
                        ctx.context_lens, ctx.block_tables)
            nvtx.range_pop()

            nvtx.range_push("prefill_parallel_execution")
            start_event = torch.cuda.Event()
            start_event.record(torch.cuda.current_stream(dev0))

            with torch.cuda.stream(self.stream0):
                self.stream0.wait_event(start_event)
                torch.cuda.nvtx.range_push("stream0_shard0_total")
                set_context(True, cuq0_t, cuk0_t, ctx.max_seqlen_q, ctx.max_seqlen_k, sm0, None, bt0)
                hs0_d, res0_d = hs0, res0
                for j in range(start, end):
                    hs0_d, res0_d = self.layers[j](pos0, hs0_d, res0_d)
                torch.cuda.nvtx.range_pop()

            with torch.cuda.stream(self.dp_streams[0]):
                self.dp_streams[0].wait_event(start_event)
                torch.cuda.nvtx.range_push("stream1_shard1_total")
                torch.cuda.nvtx.range_push("stream1_p2p_transfer")
                cuq1_d = cuq1_t.to(self._dp_target_devices[0], non_blocking=True)
                cuk1_d = cuk1_t.to(self._dp_target_devices[0], non_blocking=True)
                sm1_d = sm1.to(self._dp_target_devices[0], non_blocking=True)
                bt1_d = bt1.to(self._dp_target_devices[0], non_blocking=True) if bt1 is not None else None
                pos1_d = pos1.to(self._dp_target_devices[0], non_blocking=True)
                hs1_d = hs1.to(self._dp_target_devices[0], non_blocking=True)
                res1_d = None if res1 is None else res1.to(self._dp_target_devices[0], non_blocking=True)
                torch.cuda.nvtx.range_pop()
                set_context(True, cuq1_d, cuk1_d, ctx.max_seqlen_q, ctx.max_seqlen_k, sm1_d, None, bt1_d)
                for j in range(start, end):
                    hs1_d, res1_d = self.dp_layers[0][j - start](pos1_d, hs1_d, res1_d)
                torch.cuda.nvtx.range_push("stream1_p2p_transfer_back")
                hs1_back = hs1_d.to(dev0, non_blocking=True)
                res1_back = None if res1_d is None else res1_d.to(dev0, non_blocking=True)
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_pop()

            nvtx.range_push("wait_both_streams")
            # Event-based ordering instead of host stream.synchronize(): the
            # default stream waits for both shards; the merge below is then
            # stream-ordered and the CPU is never blocked mid-forward.
            prefill_done0 = torch.cuda.Event()
            prefill_done0.record(self.stream0)
            prefill_done1 = torch.cuda.Event()
            prefill_done1.record(self.dp_streams[0])
            cur_stream = torch.cuda.current_stream(dev0)
            cur_stream.wait_event(prefill_done0)
            cur_stream.wait_event(prefill_done1)
            nvtx.range_pop()

            nvtx.range_push("merge_results")
            T = positions.size(0)
            hidden_states = torch.empty(T, hs0_d.size(1), device=dev0, dtype=hs0_d.dtype)
            hidden_states[tok_idx0_t] = hs0_d
            hidden_states[tok_idx1_t] = hs1_back
            if res0_d is not None:
                residual = torch.empty(T, res0_d.size(1), device=dev0, dtype=res0_d.dtype)
                residual[tok_idx0_t] = res0_d
                residual[tok_idx1_t] = res1_back
            else:
                residual = None
            nvtx.range_pop()

            set_context(*ctx_orig)
            nvtx.range_pop()  # prefill_parallel_execution

        else:  # decode 阶段
            B = positions.size(0)
            num_shards = self.local_dp_degree + 1
            if self._dp_prof:
                self._prof_acc["_n_decode"] = self._prof_acc.get("_n_decode", 0) + 1
                self._prof_acc["_Ball"] = self._prof_acc.get("_Ball", 0) + B

            if B == 0:
                for i in range(end, len(self.layers)):
                    hidden_states, residual = self.layers[i](positions, hidden_states, residual)
                hidden_states, _ = self.norm(hidden_states, residual)
                return hidden_states

            if B < num_shards:
                seq_shard = self._decode_shard_ids(ctx, positions)
                idx0 = (seq_shard == 0).nonzero(as_tuple=True)[0]
                use_dp_layers = idx0.numel() == 0  # all sequences belong to shard 1
                hidden_states, residual = self._run_replicated_layers_single_shard(
                    positions, hidden_states, residual, ctx, use_dp_layers)
                for i in range(end, len(self.layers)):
                    hidden_states, residual = self.layers[i](positions, hidden_states, residual)
                hidden_states, _ = self.norm(hidden_states, residual)
                return hidden_states

            # Stable shard assignment by first block id.
            if ctx.block_tables is not None and ctx.block_tables.numel() > 0:
                seq_shard = ctx.block_tables[:, 0].long() % 2
            else:
                seq_shard = positions % 2
            idx0 = (seq_shard == 0).nonzero(as_tuple=True)[0]
            idx1 = (seq_shard == 1).nonzero(as_tuple=True)[0]
            if _prof:
                _t = self._prof_mark("idx_nonzero", _t)

            if idx0.numel() == 0 or idx1.numel() == 0:
                if self._dp_prof:
                    self._prof_acc["_n_single"] = self._prof_acc.get("_n_single", 0) + 1
                use_dp_layers = idx0.numel() == 0  # all sequences belong to shard 1
                hidden_states, residual = self._run_replicated_layers_single_shard(
                    positions, hidden_states, residual, ctx, use_dp_layers)
                for i in range(end, len(self.layers)):
                    hidden_states, residual = self.layers[i](positions, hidden_states, residual)
                hidden_states, _ = self.norm(hidden_states, residual)
                return hidden_states

            front_done_event = torch.cuda.Event()
            front_done_event.record(torch.cuda.current_stream(dev0))

            # DP decode graph replays on the BORROWED GPU. On a shared GPU (one
            # that also runs another serving instance, e.g. coco_dynamic) the
            # capture's device-wide torch.cuda.synchronize() collides with that
            # instance's in-flight kernels → illegal memory access. Setting
            # COCOSCALE_DISABLE_DP_DECODE_GRAPH=1 falls back to the eager DP path
            # (kernels + per-stream event sync only), which interleaves safely
            # with the lender's work. Segment graphs on dev0 (our own GPU) stay on.
            _dp_decode_graph_ok = (self.use_cuda_graph and
                os.environ.get("COCOSCALE_DISABLE_DP_DECODE_GRAPH", "0") == "0")
            # Decide whether we can replay a captured graph for this batch.
            # On a shared (borrowed) GPU we must NOT capture at runtime (the
            # capture's device-wide synchronize collides with the lender's
            # kernels), so COCOSCALE_PRECAPTURE_DP_ONLY=1 turns a cache miss into
            # an eager fallback for this step instead of a capture.
            if _dp_decode_graph_ok:
                shard_sizes = [idx0.numel(), idx1.numel()]
                max_bs = getattr(self.config, 'max_num_seqs', 256)
                bucket_B, bucket_shard_sizes = _get_bucketed_shard_split(B, shard_sizes, max_bs)
                graph_key = (bucket_B, tuple(bucket_shard_sizes))
                if graph_key not in self.decode_graph_cache:
                    if os.environ.get("COCOSCALE_PRECAPTURE_DP_ONLY", "0") == "1":
                        _dp_decode_graph_ok = False  # eager fallback below
                    else:
                        nvtx.range_push("capture_graph")
                        import time
                        t1 = time.time()
                        self.decode_graph_cache[graph_key] = self._capture_decode_graph(
                            B, shard_sizes, positions, hidden_states, residual, ctx
                        )
                        print("Scale UP time: ", time.time() - t1)
                        nvtx.range_pop()

            if _dp_decode_graph_ok:
                nvtx.range_push("decode_graph_execution")
                graph_data = self.decode_graph_cache[graph_key]
                # Recompute actual offsets from the CURRENT shard_sizes; the cached
                # graph's bucket-sized buffers stay valid, only the front N rows
                # are overwritten with current real data.
                actual_offsets = [0]
                for size in shard_sizes[:-1]:
                    actual_offsets.append(actual_offsets[-1] + size)
                actual_offsets.append(B)
                bucket_shard_sizes = graph_data['bucket_shard_sizes']
                bucket_offsets = [0]
                for size in bucket_shard_sizes[:-1]:
                    bucket_offsets.append(bucket_offsets[-1] + size)

                need_recapture = False
                if ctx.block_tables is not None:
                    for i in range(num_shards):
                        si = graph_data['static_inputs'][i]
                        if si['block_tables'] is not None:
                            s, e = actual_offsets[i], actual_offsets[i+1]
                            if ctx.block_tables[s:e].shape[1] > si['block_tables'].shape[1]:
                                need_recapture = True
                                break
                if need_recapture:
                    import time as _time
                    _t1 = _time.time()
                    self.decode_graph_cache[graph_key] = self._capture_decode_graph(
                        B, shard_sizes, positions, hidden_states, residual, ctx
                    )
                    print(f"Block table grew, recaptured graph for batch {B}/{shard_sizes} in {_time.time()-_t1:.3f}s")
                    graph_data = self.decode_graph_cache[graph_key]
                    # Recompute actual offsets from CURRENT shard_sizes after recapture.
                    actual_offsets = [0]
                    for size in shard_sizes[:-1]:
                        actual_offsets.append(actual_offsets[-1] + size)
                    actual_offsets.append(B)
                    bucket_shard_sizes = graph_data['bucket_shard_sizes']
                    bucket_offsets = [0]
                    for size in bucket_shard_sizes[:-1]:
                        bucket_offsets.append(bucket_offsets[-1] + size)

                nvtx.range_push("update_graph_inputs")
                # Reorder each shard's rows directly into the shard's static
                # buffers. Shard 0 (dev0) gathers with index_select(out=...)
                # (fused gather+copy, no intermediates). Replica shards first
                # gather their rows on dev0 with index_select (the out= buffer
                # must be co-located with the source), then P2P-copy the
                # contiguous shard block.
                idx_list = [idx0, idx1]
                staged = []
                for i in range(1, num_shards):
                    idx_i = idx_list[i]
                    staged.append({
                        'positions': positions.index_select(0, idx_i),
                        'hidden_states': hidden_states.index_select(0, idx_i),
                        'residual': residual.index_select(0, idx_i) if residual is not None else None,
                        'slot_mapping': ctx.slot_mapping.index_select(0, idx_i),
                        'context_lens': ctx.context_lens.index_select(0, idx_i),
                        'block_tables': ctx.block_tables.index_select(0, idx_i)
                            if ctx.block_tables is not None else None,
                    })
                stage_done_event = torch.cuda.Event()
                stage_done_event.record(torch.cuda.current_stream(dev0))
                if _prof:
                    _t = self._prof_mark("reorder_cat", _t)

                shard_done_events = []
                for i in range(num_shards):
                    idx_i = idx_list[i]
                    n_real = shard_sizes[i]
                    bucket_size = bucket_shard_sizes[i]
                    static_in = graph_data['static_inputs'][i]
                    stream = self.stream0 if i == 0 else self.dp_streams[i-1]
                    with torch.cuda.stream(stream):
                        stream.wait_event(front_done_event if i == 0 else stage_done_event)
                        # Neutralize ONLY padding-row slot_mapping / context_lens /
                        # block_tables: a stale slot id would scribble on a live
                        # sequence's KV. Padding hidden/residual rows need no
                        # zeroing: every layer op is row-independent and padding
                        # outputs are discarded (same behavior as the old full
                        # zeroing, minus two big memsets per shard per step).
                        if n_real < bucket_size:
                            static_in['slot_mapping'][n_real:].zero_()
                            static_in['context_lens'][n_real:].zero_()
                            if static_in['block_tables'] is not None:
                                static_in['block_tables'][n_real:].zero_()
                        if i == 0:
                            torch.index_select(positions, 0, idx_i,
                                out=static_in['positions'][:n_real])
                            torch.index_select(hidden_states, 0, idx_i,
                                out=static_in['hidden_states'][:n_real])
                            if residual is not None and static_in['residual'] is not None:
                                torch.index_select(residual, 0, idx_i,
                                    out=static_in['residual'][:n_real])
                            torch.index_select(ctx.slot_mapping, 0, idx_i,
                                out=static_in['slot_mapping'][:n_real])
                            torch.index_select(ctx.context_lens, 0, idx_i,
                                out=static_in['context_lens'][:n_real])
                            if ctx.block_tables is not None and static_in['block_tables'] is not None:
                                W = ctx.block_tables.shape[1]
                                torch.index_select(ctx.block_tables, 0, idx_i,
                                    out=static_in['block_tables'][:n_real, :W])
                        else:
                            st = staged[i-1]
                            static_in['positions'][:n_real].copy_(st['positions'], non_blocking=True)
                            static_in['hidden_states'][:n_real].copy_(st['hidden_states'], non_blocking=True)
                            if st['residual'] is not None and static_in['residual'] is not None:
                                static_in['residual'][:n_real].copy_(st['residual'], non_blocking=True)
                            static_in['slot_mapping'][:n_real].copy_(st['slot_mapping'], non_blocking=True)
                            static_in['context_lens'][:n_real].copy_(st['context_lens'], non_blocking=True)
                            if st['block_tables'] is not None and static_in['block_tables'] is not None:
                                W = st['block_tables'].shape[1]
                                static_in['block_tables'][:n_real, :W].copy_(st['block_tables'], non_blocking=True)
                        graph_data['graphs'][i].replay()
                        ev = torch.cuda.Event()
                        ev.record(stream)
                        shard_done_events.append(ev)
                nvtx.range_pop()
                if _prof:
                    _t = self._prof_mark("update_inputs", _t)

                # Event-based ordering instead of host stream.synchronize():
                # the default stream waits for both shard replays, then all
                # merge work (P2P copy-back + unpermute) is stream-ordered
                # after it. The CPU never blocks, so Python-side scheduling of
                # the next step overlaps with GPU execution. Allocator safety:
                # every dev0 allocation after this point is stream-ordered
                # behind the shard streams' completion events, so transient
                # source tensors freed at step end cannot be reused while the
                # shard streams still read them.
                cur_stream = torch.cuda.current_stream(dev0)
                for ev in shard_done_events:
                    cur_stream.wait_event(ev)
                if _prof:
                    _t = self._prof_mark("replay_launch", _t)
                    _t = self._prof_mark("wait_streams", _t)

                nvtx.range_push("merge_results")
                # Gather shard outputs and unpermute back to original order.
                # Only the first actual shard-size rows are real data.
                out0_hs = graph_data['static_outputs'][0]['hidden_states'][:shard_sizes[0]]
                out0_res = graph_data['static_outputs'][0]['residual']
                out0_res = out0_res[:shard_sizes[0]] if out0_res is not None else None
                out1_hs = graph_data['static_outputs'][1]['hidden_states'][:shard_sizes[1]]
                out1_res = graph_data['static_outputs'][1]['residual']
                out1_res = out1_res[:shard_sizes[1]] if out1_res is not None else None
                out1_hs_back = out1_hs.to(dev0, non_blocking=True)
                out1_res_back = out1_res.to(dev0, non_blocking=True) if out1_res is not None else None

                hidden_states = torch.empty(B, out0_hs.size(1), device=dev0, dtype=out0_hs.dtype)
                hidden_states.index_copy_(0, idx0, out0_hs)
                hidden_states.index_copy_(0, idx1, out1_hs_back)
                if out0_res is not None:
                    residual = torch.empty(B, out0_res.size(1), device=dev0, dtype=out0_res.dtype)
                    residual.index_copy_(0, idx0, out0_res)
                    residual.index_copy_(0, idx1, out1_res_back)
                else:
                    residual = None
                nvtx.range_pop()

                ctx_orig = (False, None, None, 0, 0, ctx.slot_mapping, ctx.context_lens, ctx.block_tables)
                set_context(*ctx_orig)
                nvtx.range_pop()  # decode_graph_execution
                if _prof:
                    _t = self._prof_mark("merge", _t)

            else:  # Fallback: 不使用 CUDA Graph
                nvtx.range_push("decode_data_prepare")
                pos0, pos1 = positions[idx0], positions[idx1]
                hs0, hs1 = hidden_states[idx0], hidden_states[idx1]
                res0 = None if residual is None else residual[idx0]
                res1 = None if residual is None else residual[idx1]
                sm0 = ctx.slot_mapping[idx0]
                sm1 = ctx.slot_mapping[idx1]
                cl0 = ctx.context_lens[idx0]
                cl1 = ctx.context_lens[idx1]
                bt0 = ctx.block_tables[idx0] if ctx.block_tables is not None else None
                bt1 = ctx.block_tables[idx1] if ctx.block_tables is not None else None

                ctx_orig = (ctx.is_prefill, None, None, 0, 0, ctx.slot_mapping,
                            ctx.context_lens, ctx.block_tables)
                nvtx.range_pop()

                nvtx.range_push("decode_parallel_execution")
                start_event = torch.cuda.Event()
                start_event.record(torch.cuda.current_stream(dev0))

                with torch.cuda.stream(self.stream0):
                    self.stream0.wait_event(start_event)
                    torch.cuda.nvtx.range_push("stream0_shard0_total")
                    set_context(False, slot_mapping=sm0, context_lens=cl0, block_tables=bt0)
                    hs0_d, res0_d = hs0, res0
                    for j in range(start, end):
                        hs0_d, res0_d = self.layers[j](pos0, hs0_d, res0_d)
                    torch.cuda.nvtx.range_pop()

                with torch.cuda.stream(self.dp_streams[0]):
                    self.dp_streams[0].wait_event(start_event)
                    torch.cuda.nvtx.range_push("stream1_shard1_total")
                    torch.cuda.nvtx.range_push("stream1_p2p_transfer")
                    sm1_d = sm1.to(self._dp_target_devices[0], non_blocking=True)
                    cl1_d = cl1.to(self._dp_target_devices[0], non_blocking=True)
                    bt1_d = bt1.to(self._dp_target_devices[0], non_blocking=True) if bt1 is not None else None
                    pos1_d = pos1.to(self._dp_target_devices[0], non_blocking=True)
                    hs1_d = hs1.to(self._dp_target_devices[0], non_blocking=True)
                    res1_d = None if res1 is None else res1.to(self._dp_target_devices[0], non_blocking=True)
                    torch.cuda.nvtx.range_pop()
                    set_context(False, slot_mapping=sm1_d, context_lens=cl1_d, block_tables=bt1_d)
                    for j in range(start, end):
                        hs1_d, res1_d = self.dp_layers[0][j - start](pos1_d, hs1_d, res1_d)
                    torch.cuda.nvtx.range_push("stream1_p2p_transfer_back")
                    hs1_back = hs1_d.to(dev0, non_blocking=True)
                    res1_back = None if res1_d is None else res1_d.to(dev0, non_blocking=True)
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.nvtx.range_pop()

                nvtx.range_push("wait_both_streams")
                # Event-based ordering instead of host stream.synchronize()
                # (same pattern as the graph path; keeps this eager fallback
                # safe on shared GPUs while not blocking the CPU).
                eager_done0 = torch.cuda.Event()
                eager_done0.record(self.stream0)
                eager_done1 = torch.cuda.Event()
                eager_done1.record(self.dp_streams[0])
                cur_stream = torch.cuda.current_stream(dev0)
                cur_stream.wait_event(eager_done0)
                cur_stream.wait_event(eager_done1)
                nvtx.range_pop()

                nvtx.range_push("merge_results")
                hidden_states = torch.empty(B, hs0_d.size(1), device=dev0, dtype=hs0_d.dtype)
                hidden_states[idx0] = hs0_d
                hidden_states[idx1] = hs1_back
                if res0_d is not None:
                    residual = torch.empty(B, res0_d.size(1), device=dev0, dtype=res0_d.dtype)
                    residual[idx0] = res0_d
                    residual[idx1] = res1_back
                else:
                    residual = None
                nvtx.range_pop()

                set_context(*ctx_orig)
                nvtx.range_pop()  # decode_parallel_execution

        # 后面的层 [end, len)
        # Decode: captured segment graph on dev0 (mirrors the front segment).
        # `ctx` still references the original decode Context (the set_context
        # calls in the DP branches replace the *global* _CONTEXT with a new
        # object, so this local binding keeps the full slot_mapping /
        # context_lens / block_tables).
        if (not ctx.is_prefill and self.use_cuda_graph and positions.size(0) > 0 and
                os.environ.get("COCOSCALE_DISABLE_BACK_SEGMENT_GRAPH", "0") == "0"):
            hidden_states, residual = self._run_segment(
                "back", list(range(end, len(self.layers))),
                positions, hidden_states, residual, ctx)
        else:
            for i in range(end, len(self.layers)):
                hidden_states, residual = self.layers[i](positions, hidden_states, residual)
        if _prof:
            _t = self._prof_mark("back_seg", _t)

        nvtx.range_push("final_norm")
        hidden_states, _ = self.norm(hidden_states, residual)
        nvtx.range_pop()
        if _prof:
            _t = self._prof_mark("norm", _t)
            torch.cuda.synchronize()
            _t = self._prof_mark("final_drain", _t)
            self._prof_flush(positions.size(0))

        return hidden_states



    
@register_model("qwen3") 
class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        config = fix_qwen3_config_if_big_model(config)
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
        self.local_dp_enabled = getattr(self.model, "local_dp_enabled", False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions) # 注意这里的input_ids不包含prefix caching命中的部分
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        hidden_device = hidden_states.device
        if self.lm_head.weight.device != hidden_device:
            self.lm_head = self.lm_head.to(hidden_device)
        logits = self.lm_head(hidden_states)
        return logits
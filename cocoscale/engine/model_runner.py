import os
import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from cocoscale.config import Config
from cocoscale.engine.sequence import Sequence
from cocoscale.models.qwen3 import Qwen3ForCausalLM
from cocoscale.models.opt import OPTForCausalLM
from cocoscale.layers.sampler import Sampler
from cocoscale.utils.context import set_context, get_context, reset_context
from cocoscale.utils.loader import load_model
from cocoscale.models import create_model_from_config

class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        # For CoCoScale dynamic mode: rank is the NCCL rank (0 for TP=1),
        # but gpu_id determines which physical GPU to use
        self.rank = 0 if self.world_size == 1 else rank
        self.gpu_id = getattr(config, 'gpu_id', 0)
        self.event = event

        nccl_port = int(os.environ.get("COCOSCALE_NCCL_PORT", "2333"))
        dist.init_process_group("nccl", f"tcp://localhost:{nccl_port}", world_size=self.world_size, rank=self.rank)
        torch.cuda.set_device(self.gpu_id)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)
        torch.set_default_device("cuda")
        # --- C6/C22 cold-start phase instrumentation ---------------------
        # Emits per-phase wall time so a fresh (Nano-vLLM) instance's cold
        # start can be decomposed into Init Engine / Model Loading / Capture
        # Graph / Others. Gated by COCOSCALE_COLDSTART_TIMING=1 so normal runs
        # pay nothing. torch.cuda.synchronize() before each mark makes the GPU
        # phases (capture) attributable rather than hidden behind async launch.
        import time as _t
        _timing = os.environ.get("COCOSCALE_COLDSTART_TIMING") == "1"
        _t0 = _t.perf_counter()
        # 模型层的 CUDA graph / precapture 代码用 getattr(self.config,
        # 'max_num_seqs', 256) 决定 bucket 上限，但 self.config 是 HF 的
        # Qwen3MoeConfig/Qwen3Config，本来没有这个字段——之前一直静默命中
        # fallback 的 256，而不是引擎真实设置的 max_num_seqs（如 16）。dense
        # 模型显存宽松没暴露问题，MoE 层复制显存紧张后 precapture 直接把
        # bucket 扫到 256+ 就 OOM。这里把引擎的真实值挂到 hf_config 上，让
        # getattr 能读到，不用逐处改调用点。
        hf_config.max_num_seqs = config.max_num_seqs
        # self.model = Qwen3ForCausalLM(hf_config)
        self.model = create_model_from_config(hf_config)
        if _timing:
            torch.cuda.synchronize(); _t_build = _t.perf_counter()
        load_model(self.model, config.model)
        if _timing:
            torch.cuda.synchronize(); _t_load = _t.perf_counter()
        # 修复：正确遍历每个设备和每层进行权重加载
        if getattr(self.model, "local_dp_enabled", False):
            core = getattr(self.model, "model", None)
            if core is not None and hasattr(core, "dp_layers") and core.dp_layers is not None:
                # 遍历每个DP设备
                for device_idx, device_layers in enumerate(core.dp_layers):
                    # 遍历该设备上的每个层副本
                    for layer_offset, layer in enumerate(device_layers):
                        original_layer_idx = core.local_dp_start + layer_offset
                        # 从原始层加载权重到副本层
                        layer.load_state_dict(core.layers[original_layer_idx].state_dict(), strict=True)
                        print(f"[Rank{self.rank}] Copied layer {original_layer_idx} weights to DP device {device_idx}")
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if _timing:
            torch.cuda.synchronize(); _t_kv = _t.perf_counter()
        # 之前这里无条件把 local_dp_enabled（层复制/CoCoScale）场景强制设为
        # enforce_eager=True。排查后确认这不是多余的防护，而是在避开一个真实
        # 的架构冲突：capture_cudagraph()（主图）warmup/capture 的是整个
        # self.model(input_ids, positions)；一旦 local_dp_enabled=True，这次
        # forward 内部会走到 _run_segment("front", ...) 去 replay 一个独立的
        # segment graph（qwen3.py:951-957）——外层 capture 正在进行时在内部
        # replay 另一个 graph，CUDA Graph 不支持这种嵌套
        # （实测报错："Cannot prepare for replay during capturing stage"）。
        # 所以 local_dp_enabled 场景不能走 capture_cudagraph() 这条主图路径，
        # 但这不等于要整体 enforce_eager——DP 场景自己的图机制（segment graph
        # + decode graph，均由 /precapture -> pre_capture_dp_decode_graphs()
        # 显式建立，job 由模型层的 use_cuda_graph 控制）应该继续工作。这里改
        # 为：非 DP 场景才走主图 capture；DP 场景跳过主图，但不再把
        # self.enforce_eager 设为 True，让 run_model() 的
        # `is_prefill or self.enforce_eager or ...` 判断只在真正 prefill 时
        # 落到 eager，decode 阶段正常进入 self.model(...) 由模型层自己的
        # segment/decode graph 接管（前提：/precapture 已经建好图；未建图时
        # 会命中模型层的 cache-miss eager fallback，不会崩）。
        if not self.enforce_eager and not getattr(self.model, "local_dp_enabled", False):
            self.capture_cudagraph()
        if _timing:
            torch.cuda.synchronize(); _t_cap = _t.perf_counter()
            print(
                "[COLDSTART] phase_breakdown_s "
                f"build_engine={_t_build - _t0:.3f} "
                f"model_loading={_t_load - _t_build:.3f} "
                f"warmup_kvalloc={_t_kv - _t_load:.3f} "
                f"capture_graph={_t_cap - _t_kv:.3f} "
                f"total_runner_init={_t_cap - _t0:.3f} "
                f"enforce_eager={self.enforce_eager}",
                flush=True,
            )
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="cocoscale", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="cocoscale")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        # local_dp_enabled 场景跳过了主图 capture（见 __init__），没有
        # self.graphs/self.graph_pool，跟 run_model() 判断保持一致。
        if not self.enforce_eager and not getattr(self.model, "local_dp_enabled", False):
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and not self.rank
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0: # 主进程写入共享内存
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None) # 获取方法
        return method(*args)   

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * hf_config.head_dim * hf_config.torch_dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0

        # block id 是全局共享的（同一个 id 同时索引主设备 kv_cache 和每个
        # DP 设备的 dp_cache），所以 block 数必须在所有设备上取同一个值，
        # 不能各算各的。层复制会借用别的 GPU，那块 GPU 上可能还在跑它自己
        # 的 serving 实例（hot-cold 场景）或专家权重复制占用了显存，剩余
        # 空间和主设备完全不同——用主设备算出的 block 数直接套过去，遇到
        # 显存紧张（如 MoE 层复制）就会在分配 dp_cache 时 OOM。这里按同一
        # block_bytes 口径，取主设备和每个 DP 设备中最小的可用余量，保证
        # 全局用同一个数字，且不超过任何一个设备的实际预算。
        core = getattr(self.model, "model", None)
        target_devices = getattr(core, "_dp_target_devices", None) if core is not None else None
        if target_devices and getattr(core, "local_dp_enabled", False):
            for dev in target_devices:
                dp_free, dp_total = torch.cuda.mem_get_info(dev)
                # 该设备上没有 peak/current 分配统计可用（专家权重复制发生
                # 在权重加载阶段，此刻已经计入 free），保留 10% 余量给同 GPU
                # 上其它进程（借用方的 serving 实例）之外的波动。
                dp_blocks = int(dp_free * config.gpu_memory_utilization * 0.9) // block_bytes
                config.num_kvcache_blocks = min(config.num_kvcache_blocks, dp_blocks)
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.zeros(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, hf_config.head_dim)
        # 为主模型分配KV Cache
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache") and not getattr(module, "is_replica", False):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
        
        # ===== 修改：为多DP设备分配KV Cache =====
        core = getattr(self.model, "model", None)
        if core is not None and getattr(core, "dp_layers", None) and core.local_dp_enabled:
            # 为每个DP设备独立分配KV Cache
            core.dp_kv_cache = []
            num_kv_heads = hf_config.num_key_value_heads // self.world_size
            
            for idx, (device_layers, target_device) in enumerate(zip(core.dp_layers, core._dp_target_devices)):
                dp_num = len(device_layers)
                dp_cache = torch.zeros(
                    2,
                    dp_num,
                    config.num_kvcache_blocks,
                    self.block_size,
                    num_kv_heads,
                    hf_config.head_dim,
                    device=target_device,
                )
                core.dp_kv_cache.append(dp_cache)
                
                # 分配给对应layers
                for i, layer in enumerate(device_layers):
                    attn = layer.self_attn.attn
                    attn.k_cache = dp_cache[0, i]
                    attn.v_cache = dp_cache[1, i]
        # ==========================================

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs) # 将每个seq的block table填充成一样的形状
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]): # 准备prefill的输入
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            seqlen = len(seq)
            # seq[seq.num_cached_tokens:] 需要计算的部分
            # input_ids 初始值为[] -> input_ids = seq[seq.num_cached_tokens:]
            # input_ids 为需要计算的部分
            input_ids.extend(seq[seq.num_cached_tokens:])
            # positions 初始值为[] -> positions = list(range(seq.num_cached_tokens, seqlen))
            # 表示需要计算的部分
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            seqlen_q = seqlen - seq.num_cached_tokens
            seqlen_k = seqlen
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:
                continue
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                start = seq.block_table[i] * self.block_size
                if i != seq.num_blocks - 1:
                    end = start + self.block_size
                else:
                    end = start + seq.last_block_num_tokens 
                # 假设block_size = 4, seq = [1,2,3,4,5,6,7,8,9,10], num_cached_blocks = 1, num_blocks = 3
                # block_table = [0,11,12]
                # 1. i = 1 start = 11*4 = 44, end = 44 + 4 = 48  ==> slot_mapping = [44,45,46,47]
                # 2. i = 2 start = 12*4 = 48, end = 48 + 2 = 50  ==> slot_mapping = [44,45,46,47,48,49]
                # slot_mapping 表示需要计算的token_ids的offset，也就是需要计算的token_ids的index
                slot_mapping.extend(list(range(start, end)))
        # TODO: 为什么只有prefix cache这种情况才需要进行prepare_block_tables，
        # 将每个seq的blcok table填充成一样的形状，其他的不需要呢？
        # 理论上来说每个seq的长度应该不一样，那么block table的形状也不一样
        # ANS:attention的计算分为prefix attention和normal attention
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq))
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # local_dp_enabled 场景没有 self.graphs/self.graph_vars（主图在
        # __init__ 里被跳过了，见上面的注释），图的调度权完全交给模型层自己
        # 的 segment graph（前后不复制的层）+ decode graph（复制段，按 shard
        # 各自在自己设备上 capture/replay）——这两套图在 self.model(...) 内部
        # 的 forward() 里被调用，这里只需要正常走 eager 风格的一次整模型调
        # 用，模型内部自己决定每一段走 graph 还是 eager（未 precapture 时的
        # cache-miss fallback）。
        # 注意prefill和enforce_eager 时不使用cuda graph
        local_dp_enabled = getattr(self.model, "local_dp_enabled", False)
        if is_prefill or self.enforce_eager or local_dp_enabled or input_ids.size(0) > 512:
            # 1. model() 注意这里的input_ids不包含prefix caching命中的部分
            # 2. compute_logits()
            return self.model.compute_logits(self.model(input_ids, positions))
        else: # decode阶段使用cuda graph
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            for k, v in graph_vars.items():
                if k != "outputs":
                    v.zero_()
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # 在模型运行之前需要准备输入
        # input_ids 是不包含prefix的部分，也就是需要计算的部分
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        # 解析参数，只有rank = 0才需要
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )

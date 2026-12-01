import os
import sys
import torch
import torch._dynamo
torch._dynamo.config.suppress_errors = True
torch._dynamo.reset()
from cocoscale import LLM
from cocoscale.utils.context import set_context, reset_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.environ.get("COCOSCALE_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_PATHS = {k: os.path.join(MODELS_DIR, n) for k, n in {"8B": "Qwen3-8B", "14B": "Qwen3-14B", "32B": "Qwen3-32B"}.items()}

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
path = MODEL_PATHS["8B"]
llm = LLM(
    path,
    enforce_eager=True,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    max_model_len=2048,
    max_num_seqs=4,
    local_dp_start_layer=10,
    local_dp_end_layer=20,
    local_dp_devices=[1],
)

model = llm.model_runner.model
core = model.model

with torch.inference_mode():
    prefill_len = 20
    input_ids = torch.tensor(list(range(100, 100 + prefill_len)), dtype=torch.int64, device="cuda:0")
    positions_prefill = torch.tensor(list(range(prefill_len)), dtype=torch.int64, device="cuda:0")
    hidden_states = model.model.embed_tokens(input_ids)
    residual = None

    cu_seqlens_q = torch.tensor([0, prefill_len], dtype=torch.int32, device="cuda:0")
    cu_seqlens_k = torch.tensor([0, prefill_len], dtype=torch.int32, device="cuda:0")
    slot_mapping_prefill = torch.tensor(list(range(prefill_len)), dtype=torch.int32, device="cuda:0")
    set_context(True, cu_seqlens_q, cu_seqlens_k, prefill_len, prefill_len,
                slot_mapping_prefill, None, None)

    for j in range(core.local_dp_start, core.local_dp_end):
        hidden_states, residual = core.layers[j](positions_prefill, hidden_states, residual)

    # Snapshot orig KV cache active slots
    orig_k = [core.layers[j].self_attn.attn.k_cache[:prefill_len].clone() for j in range(core.local_dp_start, core.local_dp_end)]
    orig_v = [core.layers[j].self_attn.attn.v_cache[:prefill_len].clone() for j in range(core.local_dp_start, core.local_dp_end)]

    # Prefill on dp_layers
    input_ids_d = torch.tensor(list(range(100, 100 + prefill_len)), dtype=torch.int64, device="cuda:0")
    positions_prefill_d = torch.tensor(list(range(prefill_len)), dtype=torch.int64, device="cuda:1")
    hidden_states_d = model.model.embed_tokens(input_ids_d).to("cuda:1")
    residual_d = None

    cu_seqlens_q_d = cu_seqlens_q.to("cuda:1")
    cu_seqlens_k_d = cu_seqlens_k.to("cuda:1")
    slot_mapping_prefill_d = slot_mapping_prefill.to("cuda:1")
    set_context(True, cu_seqlens_q_d, cu_seqlens_k_d, prefill_len, prefill_len,
                slot_mapping_prefill_d, None, None)

    for offset, dp_layer in enumerate(core.dp_layers[0]):
        hidden_states_d, residual_d = dp_layer(positions_prefill_d, hidden_states_d, residual_d)

    print("=== KV cache comparison after prefill ===")
    for offset, dp_layer in enumerate(core.dp_layers[0]):
        orig_idx = core.local_dp_start + offset
        dp_k = dp_layer.self_attn.attn.k_cache
        dp_v = dp_layer.self_attn.attn.v_cache
        ok = dp_k.to("cuda:0")
        ov = dp_v.to("cuda:0")
        print(f"Layer {orig_idx}: k_cache max diff={(orig_k[offset] - ok[:prefill_len]).abs().max().item()}, mean diff={(orig_k[offset] - ok[:prefill_len]).abs().mean().item()}")
        print(f"Layer {orig_idx}: v_cache max diff={(orig_v[offset] - ov[:prefill_len]).abs().max().item()}, mean diff={(orig_v[offset] - ov[:prefill_len]).abs().mean().item()}")

reset_context()

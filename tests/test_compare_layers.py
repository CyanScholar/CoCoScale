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

print("local_dp_enabled:", core.local_dp_enabled)

# Check KV cache views
print("\n=== KV Cache views ===")
for offset, dp_layer in enumerate(core.dp_layers[0]):
    orig_idx = core.local_dp_start + offset
    orig_layer = core.layers[orig_idx]
    print(f"Layer {orig_idx}: orig k_cache dev={orig_layer.self_attn.attn.k_cache.device}, dp k_cache dev={dp_layer.self_attn.attn.k_cache.device}")
    print(f"  orig k_cache shape={tuple(orig_layer.self_attn.attn.k_cache.shape)}, dp k_cache shape={tuple(dp_layer.self_attn.attn.k_cache.shape)}")
    print(f"  orig v_cache dev={orig_layer.self_attn.attn.v_cache.device}, dp v_cache dev={dp_layer.self_attn.attn.v_cache.device}")

# Compare single decode step on a simple input
B = 2
seq_len = 10
positions = torch.tensor([seq_len, seq_len + 1], dtype=torch.int64, device="cuda:0")
input_ids = torch.tensor([100, 101], dtype=torch.int64, device="cuda:0")
hidden_states = model.model.embed_tokens(input_ids)
residual = None

# Context for original layers on cuda:0
slot_mapping = torch.tensor([seq_len, seq_len + 1], dtype=torch.int32, device="cuda:0")
context_lens = torch.tensor([seq_len, seq_len + 1], dtype=torch.int32, device="cuda:0")
block_tables = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda:0")
set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)

# Run original layers 10..20
with torch.inference_mode():
    hs_orig = hidden_states.clone()
    res_orig = residual
    for j in range(core.local_dp_start, core.local_dp_end):
        hs_orig, res_orig = core.layers[j](positions, hs_orig, res_orig)

# Now run dp_layers on cuda:1 with the same input transferred
positions_d = positions.to("cuda:1")
hs_dp = hidden_states.to("cuda:1")
res_dp = None if residual is None else residual.to("cuda:1")
sm_d = slot_mapping.to("cuda:1")
cl_d = context_lens.to("cuda:1")
bt_d = block_tables.to("cuda:1")
set_context(False, slot_mapping=sm_d, context_lens=cl_d, block_tables=bt_d)

with torch.inference_mode():
    for offset, dp_layer in enumerate(core.dp_layers[0]):
        hs_dp, res_dp = dp_layer(positions_d, hs_dp, res_dp)

# Compare
hs_dp_back = hs_dp.to("cuda:0")
print(f"\n=== Output comparison ===")
print(f"hs_orig shape: {hs_orig.shape}, hs_dp_back shape: {hs_dp_back.shape}")
print(f"max diff: {(hs_orig - hs_dp_back).abs().max().item()}")
print(f"mean diff: {(hs_orig - hs_dp_back).abs().mean().item()}")

reset_context()

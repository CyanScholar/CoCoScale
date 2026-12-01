import os
import sys
import torch
from HBserve import LLM

# Load model with DP enabled
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.paths import MODEL_PATHS  # noqa: E402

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
print("dp_layers devices:", [layer.self_attn.qkv_proj.weight.device for layer in core.dp_layers[0]])
print("original layers devices:", [layer.self_attn.qkv_proj.weight.device for layer in core.layers[10:20]])

# Compare weights
all_match = True
for offset, dp_layer in enumerate(core.dp_layers[0]):
    orig_idx = core.local_dp_start + offset
    orig_layer = core.layers[orig_idx]
    orig_state = orig_layer.state_dict()
    dp_state = dp_layer.state_dict()
    for key in orig_state:
        if not torch.equal(orig_state[key], dp_state[key].to(orig_state[key].device)):
            print(f"MISMATCH layer {orig_idx} key {key}: max diff {(orig_state[key] - dp_state[key]).abs().max().item()}")
            all_match = False
        else:
            print(f"MATCH layer {orig_idx} key {key}")

print("All weights match:", all_match)

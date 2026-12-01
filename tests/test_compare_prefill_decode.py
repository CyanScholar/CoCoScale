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
    # Simulate prefill + decode on original layers (cuda:0)
    prefill_len = 20
    input_ids = torch.tensor(list(range(100, 100 + prefill_len)), dtype=torch.int64, device="cuda:0")
    positions_prefill = torch.tensor(list(range(prefill_len)), dtype=torch.int64, device="cuda:0")
    hidden_states = model.model.embed_tokens(input_ids)
    residual = None

    # Prefill context
    cu_seqlens_q = torch.tensor([0, prefill_len], dtype=torch.int32, device="cuda:0")
    cu_seqlens_k = torch.tensor([0, prefill_len], dtype=torch.int32, device="cuda:0")
    slot_mapping_prefill = torch.tensor(list(range(prefill_len)), dtype=torch.int32, device="cuda:0")
    context_lens_prefill = None
    block_tables_prefill = None
    set_context(True, cu_seqlens_q, cu_seqlens_k, prefill_len, prefill_len,
                slot_mapping_prefill, context_lens_prefill, block_tables_prefill)

    for j in range(core.local_dp_start, core.local_dp_end):
        hidden_states, residual = core.layers[j](positions_prefill, hidden_states, residual)

    # Decode step on original layers
    decode_pos = torch.tensor([prefill_len], dtype=torch.int64, device="cuda:0")
    decode_input_ids = torch.tensor([200], dtype=torch.int64, device="cuda:0")
    decode_hs = model.model.embed_tokens(decode_input_ids)
    decode_res = None
    slot_mapping_decode = torch.tensor([prefill_len], dtype=torch.int32, device="cuda:0")
    context_lens_decode = torch.tensor([prefill_len], dtype=torch.int32, device="cuda:0")
    block_tables_decode = torch.tensor([[0]], dtype=torch.int32, device="cuda:0")
    set_context(False, slot_mapping=slot_mapping_decode, context_lens=context_lens_decode, block_tables=block_tables_decode)

    for j in range(core.local_dp_start, core.local_dp_end):
        decode_hs, decode_res = core.layers[j](decode_pos, decode_hs, decode_res)
    orig_decode_out = decode_hs.clone()

    # Now do the same on dp_layers (cuda:1)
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

    decode_pos_d = decode_pos.to("cuda:1")
    decode_input_ids_d = decode_input_ids.to("cuda:0")
    decode_hs_d = model.model.embed_tokens(decode_input_ids_d).to("cuda:1")
    decode_res_d = None
    slot_mapping_decode_d = slot_mapping_decode.to("cuda:1")
    context_lens_decode_d = context_lens_decode.to("cuda:1")
    block_tables_decode_d = block_tables_decode.to("cuda:1")
    set_context(False, slot_mapping=slot_mapping_decode_d, context_lens=context_lens_decode_d, block_tables=block_tables_decode_d)

    for offset, dp_layer in enumerate(core.dp_layers[0]):
        decode_hs_d, decode_res_d = dp_layer(decode_pos_d, decode_hs_d, decode_res_d)

    dp_decode_out = decode_hs_d.to("cuda:0")

    print(f"orig_decode_out shape: {orig_decode_out.shape}")
    print(f"dp_decode_out shape: {dp_decode_out.shape}")
    print(f"max diff: {(orig_decode_out - dp_decode_out).abs().max().item()}")
    print(f"mean diff: {(orig_decode_out - dp_decode_out).abs().mean().item()}")

reset_context()

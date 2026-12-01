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

    # Now run dp_layers on cuda:0 using original layers' KV cache views
    decode_pos2 = torch.tensor([prefill_len], dtype=torch.int64, device="cuda:0")
    decode_input_ids2 = torch.tensor([200], dtype=torch.int64, device="cuda:0")
    decode_hs2 = model.model.embed_tokens(decode_input_ids2)
    decode_res2 = None
    set_context(False, slot_mapping=slot_mapping_decode, context_lens=context_lens_decode, block_tables=block_tables_decode)

    for offset, dp_layer in enumerate(core.dp_layers[0]):
        # Move dp_layer to cuda:0 and assign original KV cache view
        dp_layer0 = dp_layer.to("cuda:0")
        orig_layer = core.layers[core.local_dp_start + offset]
        dp_layer0.self_attn.attn.k_cache = orig_layer.self_attn.attn.k_cache
        dp_layer0.self_attn.attn.v_cache = orig_layer.self_attn.attn.v_cache
        decode_hs2, decode_res2 = dp_layer0(decode_pos2, decode_hs2, decode_res2)

    print(f"orig_decode_out shape: {orig_decode_out.shape}")
    print(f"dp_on_dev0_out shape: {decode_hs2.shape}")
    print(f"max diff: {(orig_decode_out - decode_hs2).abs().max().item()}")
    print(f"mean diff: {(orig_decode_out - decode_hs2).abs().mean().item()}")

reset_context()

# Tests

GPU integration and parity checks for the CoCoScale engine. They load real
checkpoints and are meant to be run directly rather than collected by pytest:

```bash
pip install -e .
python tests/test_greedy_dp_parity.py     # deterministic DP on/off output comparison
python tests/test_compare_kvcache.py      # KV-cache parity with and without layer replication
python tests/test_moe_block.py            # Qwen3-MoE fused expert block
```

Checkpoints are resolved from `COCOSCALE_MODELS_DIR` (default `~/models`), which
is expected to contain `Qwen3-8B/`, `Qwen3-14B/` and `Qwen3-32B/`. Most tests
need two visible GPUs (`CUDA_VISIBLE_DEVICES=0,1`).

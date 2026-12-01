# Tests

These are GPU integration and parity checks for the HBserve engine; they load
real checkpoints and are meant to be run directly, not collected by pytest:

```bash
pip install -e .
python tests/test_greedy_dp_parity.py     # deterministic DP on/off output comparison
python tests/test_compare_kvcache.py      # KV-cache parity with and without layer replication
python tests/test_moe_block.py            # Qwen3-MoE fused expert block
```

Checkpoints are resolved through `COCOSCALE_MODELS_DIR` (see
[`experiments/paths.py`](../experiments/paths.py)). Most tests expect two
visible GPUs (`CUDA_VISIBLE_DEVICES=0,1`).

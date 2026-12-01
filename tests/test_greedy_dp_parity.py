"""Greedy DP 开/关输出对照测试：确定性复现 local_dp 静默短输出 bug。

对同一批 prompt 做 temperature=0 生成，分别在不启用 / 启用 local_dp 的
引擎上跑（两个独立进程，避免 CUDA allocator 残留互相影响显存预算），
逐 prompt 比较 completion token 序列。任何分叉都说明 DP 路径破坏了该
请求的输出（线上表现即提前 EOS、completion_tokens 偏低）。

用法（GPU 0,1 空闲）：
  python test_greedy_dp_parity.py          # 一键跑两个子进程并对比
  python test_greedy_dp_parity.py run --dp 1 --out /tmp/tok_dp.json
  python test_greedy_dp_parity.py compare
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.environ.get("COCOSCALE_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_PATHS = {k: os.path.join(MODELS_DIR, n) for k, n in {"8B": "Qwen3-8B", "14B": "Qwen3-14B", "32B": "Qwen3-32B"}.items()}

PROMPTS = [
    "Give me a short introduction to the history of artificial intelligence.",
    "Write a Python function that computes the nth Fibonacci number.",
    "Explain the difference between a process and a thread in an operating system.",
    "What are the main causes of climate change? List them.",
    "Translate the following English sentence into French: 'The quick brown fox jumps over the lazy dog.'",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "What is the time complexity of quicksort in the worst case and why?",
    "Describe how photosynthesis works step by step.",
    "List five popular machine learning frameworks and one advantage of each.",
    "Explain what a black hole is to a ten-year-old.",
    "Write a haiku about autumn leaves falling.",
    "What is the capital of Australia and why is it not Sydney?",
    "Explain the TCP three-way handshake.",
    "Give me tips for improving sleep quality.",
    "What are prime numbers used for in cryptography?",
    "Describe the water cycle in nature.",
]

MODEL = os.environ.get("PARITY_MODEL", MODEL_PATHS["8B"])
MAX_TOKENS = 128
REF_OUT = "/tmp/greedy_parity_ref.json"
DP_OUT = "/tmp/greedy_parity_dp.json"


def run_one(dp: bool, out_path: str, dp_start: int = 10, dp_end: int = 20):
    from cocoscale import LLM
    from cocoscale.sampling_params import SamplingParams

    kwargs = dict(
        enforce_eager=False,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_model_len=2048,
        max_num_seqs=16,
    )
    if dp:
        kwargs.update(
            local_dp_start_layer=dp_start,
            local_dp_end_layer=dp_end,
            local_dp_devices=[1],
        )
    llm = LLM(MODEL, **kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    outs = llm.generate(PROMPTS, sp, use_tqdm=False)
    with open(out_path, "w") as f:
        json.dump([{"token_ids": o["token_ids"], "text": o["text"]} for o in outs], f)
    llm.exit()
    print(f"saved {out_path}")


def compare():
    with open(REF_OUT) as f:
        ref = json.load(f)
    with open(DP_OUT) as f:
        got = json.load(f)
    n_bad = 0
    for i, (r, g) in enumerate(zip(ref, got)):
        rt, gt = r["token_ids"], g["token_ids"]
        if rt == gt:
            print(f"prompt {i:2d}: IDENTICAL ({len(rt)} tokens)")
            continue
        n_bad += 1
        div = next((j for j, (a, b) in enumerate(zip(rt, gt)) if a != b), min(len(rt), len(gt)))
        print(f"prompt {i:2d}: DIVERGED at token {div} (ref {len(rt)} vs got {len(gt)} tokens)")
        print(f"  ref: {r['text'][:100]!r}")
        print(f"  got: {g['text'][:100]!r}")
    print(f"\n{'PASS' if n_bad == 0 else 'FAIL'}: {n_bad}/{len(ref)} prompts diverged")
    return n_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all", choices=["all", "run", "compare"])
    ap.add_argument("--dp", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dp-start", type=int, default=10)
    ap.add_argument("--dp-end", type=int, default=20)
    args = ap.parse_args()

    if args.cmd == "run":
        run_one(bool(args.dp), args.out or (DP_OUT if args.dp else REF_OUT),
                args.dp_start, args.dp_end)
        return
    if args.cmd == "compare":
        sys.exit(1 if compare() else 0)
        return

    py = sys.executable
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1")
    print("=== no-DP run ===")
    subprocess.check_call([py, __file__, "run", "--dp", "0", "--out", REF_OUT,
                           "--dp-start", str(args.dp_start), "--dp-end", str(args.dp_end)], env=env)
    print(f"=== DP run (layers {args.dp_start}-{args.dp_end} -> GPU1) ===")
    subprocess.check_call([py, __file__, "run", "--dp", "1", "--out", DP_OUT,
                           "--dp-start", str(args.dp_start), "--dp-end", str(args.dp_end)], env=env)
    sys.exit(1 if compare() else 0)


if __name__ == "__main__":
    main()

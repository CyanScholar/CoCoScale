import os
import argparse
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.environ.get("COCOSCALE_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_PATHS = {k: os.path.join(MODELS_DIR, n) for k, n in {"8B": "Qwen3-8B", "14B": "Qwen3-14B", "32B": "Qwen3-32B"}.items()}
from cocoscale import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="8B", choices=["8B", "14B", "32B"])
    parser.add_argument("--max_samples", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=64)
    parser.add_argument("--local-dp-start-layer", type=int, default=None)
    parser.add_argument("--local-dp-end-layer", type=int, default=None)
    parser.add_argument("--local-dp-device", type=int, default=None)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    path = MODEL_PATHS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(path)

    kwargs = {
        "enforce_eager": args.enforce_eager,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.9,
        "max_model_len": 4096,
        "max_num_seqs": 8,
    }
    if args.local_dp_start_layer is not None:
        kwargs["local_dp_start_layer"] = args.local_dp_start_layer
        kwargs["local_dp_end_layer"] = args.local_dp_end_layer or (args.local_dp_start_layer + 10)
        kwargs["local_dp_devices"] = [args.local_dp_device] if args.local_dp_device is not None else [1]

    llm = LLM(path, **kwargs)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=args.max_tokens)
    prompts = [
        "introduce yourself",
        "describe the benefits of model parallelism",
        "explain quantum computing in simple terms",
    ][:args.max_samples]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for prompt in prompts
    ]

    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    for i, (prompt, output) in enumerate(zip(prompts, outputs)):
        print(f"\n=== Sample {i} ===")
        print(f"Prompt: {prompt[:100]!r}")
        print(f"Completion: {output['text']!r}")
        print(f"Num tokens: {len(output['token_ids'])}")


if __name__ == "__main__":
    main()

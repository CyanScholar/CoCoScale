import os
import argparse
import sys
from cocoscale import LLM, SamplingParams
from transformers import AutoTokenizer
import warnings
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.environ.get("COCOSCALE_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_PATHS = {k: os.path.join(MODELS_DIR, n) for k, n in {"8B": "Qwen3-8B", "14B": "Qwen3-14B", "32B": "Qwen3-32B"}.items()}
LONGBENCH_JSONL = os.path.join(os.environ.get("COCOSCALE_DATA_DIR", os.path.expanduser("~/data")), "longbench", "2wikimqa_e.jsonl")

os.environ['PYTHONUNBUFFERED'] = '1'
warnings.filterwarnings("ignore", category=UserWarning, module="torch._dynamo")
torch._dynamo.config.cache_size_limit = 64  # 增加到64

def main():
    parser = argparse.ArgumentParser(description='Run LLM inference with configurable parameters')
    parser.add_argument('--max_samples', type=int, default=10, 
                        help='Maximum number of samples to load (default: 30)')
    parser.add_argument('--dp_start_layer', type=int, default=10,
                        help='Start layer for local DP (inclusive, default: 10)')
    parser.add_argument('--dp_end_layer', type=int, default=20,
                        help='End layer for local DP (exclusive, default: 20)')
    parser.add_argument('--dp_devices', type=int, nargs='+', default=[1],
                        help='Target GPU device IDs for DP replicas (e.g., 1 2 3)')
    parser.add_argument('--model', type=str, default='8B', choices=['8B', '14B', '32B'],
                        help='Model size to use (default: 8B)')
    parser.add_argument('--max_length', type=int, default=1024,
                        help='Max context length (prompt token cap) for LongBench prompts (default: 1024)')
    parser.add_argument('--baseline', action='store_true',
                        help='Run without layer replication (baseline)')
    parser.add_argument('--enforce-eager', action='store_true',
                        help='Disable CUDA Graphs for both baseline and replication')
    parser.add_argument('--longbench_jsonl', type=str, default=LONGBENCH_JSONL,
                        help='LongBench prompt file (default: $COCOSCALE_DATA_DIR/longbench/2wikimqa_e.jsonl)')

    args = parser.parse_args()

    path = MODEL_PATHS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(path)
    if args.baseline:
        # Baseline: no layer replication
        llm = LLM(
            path,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.9,
            enforce_eager=args.enforce_eager
        )
    else:
        llm = LLM(
            path,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.9,
            # Local DP（连续层副本）
            local_dp_start_layer=args.dp_start_layer,
            local_dp_end_layer=args.dp_end_layer,
            local_dp_devices=args.dp_devices,  # 核心修改：传入选修列表
            enforce_eager=args.enforce_eager
        )
 

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "describe the benefits of model parallelism",
        
    ]*100
    from cocoscale.utils.loader import load_longbench_prompts
    jsonl_file = args.longbench_jsonl
    prompts = load_longbench_prompts(jsonl_file, max_samples=args.max_samples, tokenizer = tokenizer, max_length = args.max_length)  
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        for prompt in prompts
    ]
    import time
    t1 = time.time()
    outputs = llm.generate(prompts, sampling_params)
    latency  = time.time() - t1
    print("latency: ",latency , " throughput: ", len(prompts) /(latency) )

    # for prompt, output in zip(prompts, outputs):
    #     print("\n")
    #     print(f"Prompt: {prompt!r}")
    #     print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()

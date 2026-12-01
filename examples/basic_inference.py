import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.environ.get("COCOSCALE_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_PATHS = {k: os.path.join(MODELS_DIR, n) for k, n in {"8B": "Qwen3-8B", "14B": "Qwen3-14B", "32B": "Qwen3-32B"}.items()}
LONGBENCH_JSONL = os.path.join(os.environ.get("COCOSCALE_DATA_DIR", os.path.expanduser("~/data")), "longbench", "2wikimqa_e.jsonl")
from cocoscale import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description='Run LLM inference with configurable parameters')
    parser.add_argument('--max_samples', type=int, default=7, 
                        help='Maximum number of samples to load (default: 15)')
    parser.add_argument('--model', type=str, default='8B', choices=['8B', '14B', '32B'],
                        help='Model size to use (default: 8B)')
    parser.add_argument('--longbench_jsonl', type=str, default=LONGBENCH_JSONL,
                        help='LongBench prompt file (default: $COCOSCALE_DATA_DIR/longbench/2wikimqa_e.jsonl)')
    args = parser.parse_args()
    
    path = MODEL_PATHS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1, gpu_memory_utilization=0.9)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "describe the benefits of model parallelism",
        
    ]*200
    from cocoscale.utils.loader import load_longbench_prompts
    jsonl_file = args.longbench_jsonl
    prompts = load_longbench_prompts(jsonl_file, max_samples=args.max_samples, tokenizer = tokenizer, max_length = 1024)  
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        for prompt in prompts
    ]
    # print("prompts:",prompts)
    import time
    t1 = time.time()
    outputs = llm.generate(prompts, sampling_params)
    latency = time.time() - t1
    throughput = len(prompts) / latency
    print(f"latency: {latency}s, throughput: {throughput} requests/s")

    # for prompt, output in zip(prompts, outputs):
    #     print("\n")
    #     print(f"Prompt: {prompt!r}")
    #     print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()

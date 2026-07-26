import os
import argparse
from HBserve import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    # 添加命令行参数解析
    parser = argparse.ArgumentParser(description='Run LLM inference with configurable parameters')
    parser.add_argument('--max_samples', type=int, default=7, 
                        help='Maximum number of samples to load (default: 15)')
    parser.add_argument('--model', type=str, default='8B', choices=['8B', '14B', '32B'],
                        help='Model size to use (default: 8B)')
    args = parser.parse_args()
    
    model_paths = {
        '8B': '/ssd2/wujingfeng/models/Qwen3-8B',
        '14B': '/ssd2/wujingfeng/models/Qwen3-14B',
        '32B': '/ssd2/wujingfeng/models/Qwen3-32B',
    }
    path = model_paths[args.model]
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1, gpu_memory_utilization=0.9)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "describe the benefits of model parallelism",
        
    ]*200
    from HBserve.utils.loader import load_longbench_prompts
    jsonl_file = "/ssd2/wujingfeng/.scho/data/longbench/2wikimqa_e.jsonl"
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

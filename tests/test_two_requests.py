import os
import sys
import time
import requests

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

# Start server manually? Easier to use subprocess.
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = sys.executable
SERVER = os.path.join(REPO_ROOT, "cocoscale", "entrypoints", "openai_api_server.py")
MODEL_PATH = os.path.join(os.environ.get("COCOSCALE_MODELS_DIR", os.path.expanduser("~/models")), "Qwen3-8B")

env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = "0,1"
env["COCOSCALE_NCCL_PORT"] = "2333"
env["no_proxy"] = "127.0.0.1,localhost"
env["NO_PROXY"] = "127.0.0.1,localhost"

cmd = [
    PYTHON, SERVER,
    "--model-path", MODEL_PATH,
    "--port", "9000",
    "--gpu-memory-utilization", "0.9",
    "--max-model-len", "2048",
    "--max-num-seqs", "4",
    "--max-num-batched-tokens", "2048",
    "--local-dp-start-layer", "10",
    "--local-dp-end-layer", "20",
    "--local-dp-devices", "1",
]

log = open("/tmp/test_two_requests_server.log", "w")
proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

try:
    # Wait for server
    ready = False
    for _ in range(120):
        try:
            r = requests.get("http://127.0.0.1:9000/health", timeout=2)
            print(f"health status {r.status_code}")
            if r.status_code == 200:
                ready = True
                break
        except Exception as e:
            print(f"health error: {e}")
            pass
        time.sleep(1)
    if not ready:
        print("Server failed to start")
        raise SystemExit

    # Send two requests concurrently
    prompts = [
        "introduce yourself",
        "describe the benefits of model parallelism",
    ]

    def send(prompt):
        payload = {
            "model": "default",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.6,
            "max_tokens": 256,
        }
        r = requests.post("http://127.0.0.1:9000/v1/chat/completions", json=payload, timeout=120)
        return r.json()

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(send, p) for p in prompts]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    for i, res in enumerate(results):
        usage = res.get("usage", {})
        comp = usage.get("completion_tokens", 0)
        print(f"Request {i}: completion_tokens={comp}")
        print(f"Text: {res['choices'][0]['message']['content'][:200]!r}")
finally:
    proc.terminate()
    proc.wait(timeout=10)
    log.close()

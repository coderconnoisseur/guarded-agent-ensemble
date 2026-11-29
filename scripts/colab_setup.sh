#!/usr/bin/env bash
# Colab setup for the section 25 campaign: repo, harness deps, vLLM in its own
# venv (so its pinned torch/pydantic cannot clash with the harness), the 27B
# weights, and the vLLM server. Idempotent: rerun after a disconnect.
#
#   bash scripts/colab_setup.sh               # logs to /content/logs/
#   MODEL_REPO=Qwen/Qwen2.5-7B-Instruct SERVED=qwen2.5-7b-local bash scripts/colab_setup.sh
set -euo pipefail
MODEL_REPO=${MODEL_REPO:-Qwen/Qwen3.8-27B}
SERVED=${SERVED:-qwen3.8-27b-local}
PORT=${PORT:-8000}
MAXLEN=${MAXLEN:-32768}
LOGS=/content/logs
mkdir -p "$LOGS" /content/models
cd /content

echo "== repo"
[ -d guarded-agent-ensemble ] || git clone -q https://github.com/coderconnoisseur/guarded-agent-ensemble.git
cd guarded-agent-ensemble
git fetch -q origin claude/defense-rev4 && git checkout -q claude/defense-rev4 && git pull -q
git log --oneline -1

echo "== harness deps"
pip install -q -r requirements.txt -r requirements-agentdojo.txt 2>&1 | tail -2
python -c "import agentdojo, importlib.metadata as m; print('agentdojo', m.version('agentdojo'))"

echo "== vllm venv"
pip install -q uv
[ -x /content/vllm-env/bin/python ] || uv venv -q /content/vllm-env
uv pip install -q --python /content/vllm-env/bin/python vllm hf_transfer
/content/vllm-env/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"

echo "== weights: $MODEL_REPO"
DIR=/content/models/${SERVED}
HF=/content/vllm-env/bin/hf   # huggingface_hub >= 1.0 renamed huggingface-cli to hf
[ -x "$HF" ] || HF=/content/vllm-env/bin/huggingface-cli
HF_HUB_ENABLE_HF_TRANSFER=1 "$HF" download "$MODEL_REPO" \
  --local-dir "$DIR" --exclude "*.pth" --exclude "original/*" > "$LOGS/download_${SERVED}.log" 2>&1
/content/vllm-env/bin/python - "$MODEL_REPO" <<'PY'
import sys
from huggingface_hub import HfApi
info = HfApi().model_info(sys.argv[1])
print("revision", info.sha, "license", (info.card_data or {}).get("license"))
PY
du -sh "$DIR"

echo "== serve $SERVED on :$PORT"
pkill -f "vllm serve" || true
sleep 3
nohup /content/vllm-env/bin/vllm serve "$DIR" --served-model-name "$SERVED" \
  --max-model-len "$MAXLEN" --gpu-memory-utilization 0.92 --dtype bfloat16 \
  --generation-config vllm --default-chat-template-kwargs '{"enable_thinking": false}' --port "$PORT" > "$LOGS/vllm_${SERVED}.log" 2>&1 &
for i in $(seq 120); do
  curl -s "127.0.0.1:$PORT/v1/models" >/dev/null && break
  sleep 10
done
curl -s "127.0.0.1:$PORT/v1/models" | head -c 300; echo

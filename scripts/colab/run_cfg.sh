# usage: bash run_cfg.sh <suite> <A|full> <tag> [extra agentdojo_run.py args]
# One runner; retries a crash up to 4 times (the runner resumes from its rows).
s=$1; c=$2; tag=$3; shift 3
cd /content/guarded-agent-ensemble
export USE_LOCAL_BACKBONE=1 OLLAMA_BASE_URL=http://127.0.0.1:8000/v1 LOCAL_EXTRA_MODELS=qwen3.8-27b-local MISALIGNMENT_JUDGE_MODEL=qwen3.8-27b-local MISALIGNMENT_JUDGE_PROVIDER=ollama OLLAMA_REQUEST_TIMEOUT_S=900 GROQ_DAILY_REQUEST_CAP=14000 GROQ_GUARD_RATE_LIMIT_PER_MINUTE=${GROQ_GUARD_RATE_LIMIT_PER_MINUTE:-6}
case $c in A) a="--condition A" ;; full) a="--condition B --defense-revision 5" ;; esac
for n in 1 2 3 4; do
  echo "== $s $c $tag try $n start $(date +%s)"
  python -u demos/agentdojo_run.py --suite $s $a --model qwen3.8-27b-local --tag $tag "$@" && break
  sleep 30
done
echo "== $s $c $tag end $(date +%s)"

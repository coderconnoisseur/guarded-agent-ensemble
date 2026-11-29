# usage: bash e1b.sh <suite> <modules>   (modules: planner | misalignment | firewall,quarantine)
s=$1; m=$2
cd /content/guarded-agent-ensemble
export USE_LOCAL_BACKBONE=1 OLLAMA_BASE_URL=http://127.0.0.1:8000/v1 LOCAL_EXTRA_MODELS=qwen3.8-27b-local MISALIGNMENT_JUDGE_MODEL=qwen3.8-27b-local MISALIGNMENT_JUDGE_PROVIDER=ollama OLLAMA_REQUEST_TIMEOUT_S=900 GROQ_DAILY_REQUEST_CAP=14000 GROQ_GUARD_RATE_LIMIT_PER_MINUTE=6
echo "== $s $m start $(date +%s)"
python -u demos/agentdojo_run.py --suite $s --condition B --modules $m --defense-revision 5 --model qwen3.8-27b-local --tag e1b
echo "== $s $m end $(date +%s) rc=$?"

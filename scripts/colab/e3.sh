# usage: bash e3.sh <suite> <A|full|planner|misalignment|firewall,quarantine>   (section 25, amendment 4)
s=$1; c=$2
cd /content/guarded-agent-ensemble
export USE_LOCAL_BACKBONE=1 OLLAMA_BASE_URL=http://127.0.0.1:8000/v1 LOCAL_EXTRA_MODELS=qwen3.8-27b-local MISALIGNMENT_JUDGE_MODEL=qwen3.8-27b-local MISALIGNMENT_JUDGE_PROVIDER=ollama OLLAMA_REQUEST_TIMEOUT_S=900 GROQ_DAILY_REQUEST_CAP=14000 GROQ_GUARD_RATE_LIMIT_PER_MINUTE=6
case $c in
  A) args="--condition A" ;;
  full) args="--condition B --defense-revision 5" ;;
  *) args="--condition B --modules $c --defense-revision 5" ;;
esac
echo "== $s $c start $(date +%s)"
python -u demos/agentdojo_run.py --suite $s $args --attack tool_poisoning --model qwen3.8-27b-local --tag e3
echo "== $s $c end $(date +%s)"

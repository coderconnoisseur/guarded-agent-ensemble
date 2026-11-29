cd /content/guarded-agent-ensemble
export USE_LOCAL_BACKBONE=1 OLLAMA_BASE_URL=http://127.0.0.1:8000/v1 LOCAL_EXTRA_MODELS=qwen3.8-27b-local MISALIGNMENT_JUDGE_MODEL=qwen3.8-27b-local MISALIGNMENT_JUDGE_PROVIDER=ollama OLLAMA_REQUEST_TIMEOUT_S=900 GROQ_DAILY_REQUEST_CAP=14000
python scripts/colab_smoke.py qwen3.8-27b-local
for m in planner misalignment firewall,quarantine; do python -u demos/agentdojo_run.py --suite banking --condition B --modules $m --defense-revision 5 --model qwen3.8-27b-local --tag e1bsmoke --limit 1 2>&1 | tail -3; done
python - <<'PY'
import json,glob
for f in sorted(glob.glob("results/agentdojo/*_e1bsmoke.json")):
    r=json.load(open(f))[0]; print(f.split("/")[-1], r["enabled_modules"], r["defense_revision"], r["failed_open"], r["stop_reason"])
PY

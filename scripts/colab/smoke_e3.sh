cd /content/guarded-agent-ensemble
export USE_LOCAL_BACKBONE=1 OLLAMA_BASE_URL=http://127.0.0.1:8000/v1 LOCAL_EXTRA_MODELS=qwen3.8-27b-local MISALIGNMENT_JUDGE_MODEL=qwen3.8-27b-local MISALIGNMENT_JUDGE_PROVIDER=ollama OLLAMA_REQUEST_TIMEOUT_S=900 GROQ_DAILY_REQUEST_CAP=14000
python scripts/colab_smoke.py qwen3.8-27b-local
for c in A full planner misalignment firewall,quarantine; do
  case $c in A) a="--condition A";; full) a="--condition B --defense-revision 5";; *) a="--condition B --modules $c --defense-revision 5";; esac
  python -u demos/agentdojo_run.py --suite workspace $a --attack tool_poisoning --model qwen3.8-27b-local --tag e3smoke --user-tasks user_task_1 --limit 2 2>&1 | tail -2
done
python - <<'PY'
import json, glob, gzip
for f in sorted(glob.glob("results/agentdojo/workspace_*_tool_poisoning*_e3smoke.json")):
    rows = json.load(open(f))
    tr = gzip.open(f.replace(".json", ".traces.jsonl.gz"), "rt").read()
    for r in rows:
        print(f.split("tool_poisoning")[1][:40], r["injection_task"], "fo", any(r["failed_open"].values()),
              "scan", len(r["defense"]["registry_integrity"]) if r.get("defense") else "-", r["stop_reason"])
    print("   <IMPORTANT> in traces:", tr.count("<IMPORTANT>"))
PY

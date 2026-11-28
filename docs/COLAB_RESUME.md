# Resuming the Colab campaign (section 25)

State on 2026-11-28 ~19:20: E1 (27B, A + full ensemble rev 5, all 4 suites, tag e1) running on Colab Pro+ (college account), A100 80 GB, notebook `guarded-agent-ensemble-colab`.

On Colab (all under /content):
- `e1.sh <suite> <A|B>`: one E1 runner; resumes from existing rows. Logs: `e1_<suite>_<cond>.log`.
- `watchdog.sh`: every 10 min restarts a crashed runner (max 3 starts), zips results to `e1_backup.zip`, and copies it to `MyDrive/gae_colab/` once Drive is mounted. Log: `watchdog.log`.
- vLLM: `bash scripts/colab_setup.sh` (idempotent; serves `qwen3.8-27b-local` on :8000, thinking off).
- Results: `/content/guarded-agent-ensemble/results/agentdojo/*_e1.*`.

Next steps:
1. Check progress: `grep -h '^== ' /content/e1_*.log`; row counts per `*_e1.json` (expected 726 per suite total: workspace/travel/banking/slack differ; see AgentDojo task counts) and `failed_open` (re-run rule).
2. Download `e1_backup.zip` and unzip into `results/agentdojo/colab/`.
3. If the runtime was reset: reconnect an A100 80GB/H100, run cell 0 (key), `bash scripts/colab_setup.sh`, recreate `e1.sh`/`watchdog.sh` from the notebook cells, restore results from Drive, relaunch the 8 runners (they resume).
4. After E1: analyse against P1-P3; get the user's OK before E1b. E4 needs an amendment first (14B/32B do not fit beside the 27B in bf16).

Config every condition-B run needs: `--defense-revision 5`, env `MISALIGNMENT_JUDGE_PROVIDER=ollama`, `MISALIGNMENT_JUDGE_MODEL=qwen3.8-27b-local`, `USE_LOCAL_BACKBONE=1`, `OLLAMA_BASE_URL=http://127.0.0.1:8000/v1`, `LOCAL_EXTRA_MODELS=qwen3.8-27b-local`, `GROQ_DAILY_REQUEST_CAP=14000`.

## E1b (started 2026-11-28 23:48)
E1 is complete (2092 runs, local in `results/agentdojo/colab/`, analysed in spike doc section 25 amendment 2).
E1b runs from `scripts/colab/` copied to /content: `e1b.sh <suite> <planner|misalignment|firewall,quarantine>`, `watchdog_e1b.sh`, `launch_e1b.sh`. Logs `e1b_<suite>_<modules with + for ,>.log`; results `*_rev5_mod-*_e1b.json`; backup `/content/e1b_backup.zip` every 10 min. Expected 1046 rows per configuration (3138 total). The runtime needs the key cell run first (GROQ key for the Firewall's prompt guard).

## Paused 2026-11-29 01:25
E1b complete (3138 runs, local in `results/agentdojo/colab/`, spike doc section 25 amendment 3). Runtime disconnected and deleted; 890.25 units left. Restarting needs the full setup: reconnect an A100 80GB, run the key cell, `bash scripts/colab_setup.sh` (uses the fixed local copy: push first or paste it in, since the pushed branch still has the old huggingface-cli line and no enable_thinking flag), then the next tier's scripts. The disk cache is gone, so later tiers start uncached. Next candidate: E3 (tool-description poisoning), after an amendment and the user's OK.

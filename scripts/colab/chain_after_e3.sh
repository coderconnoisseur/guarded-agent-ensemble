# Section 25 amendment 5: after E3 (both phases) finishes, run E2, then E5, then E6 alone.
cd /content
R=/content/guarded-agent-ensemble/results/agentdojo
idle=0
while [ $idle -lt 2 ]; do
  sleep 600
  if [ -f /content/e3_phase2_started ] && ! pgrep -f -- "--attack tool_poisoning" >/dev/null; then idle=$((idle+1)); else idle=0; fi
done
echo "$(date +%T) E3 done; E2 start"
for s in banking slack travel workspace; do for c in A full; do
  bash /content/run_cfg.sh $s $c e2 --attack tool_knowledge > /content/e2_${s}_${c}.log 2>&1 &
done; done; wait
(cd $R && zip -qu /content/e2_backup.zip *_e2.* /content/e2_*.log)
echo "$(date +%T) E2 done; E5 start"
for s in banking slack; do for c in A full; do
  ( for r in 0 1 2; do bash /content/run_cfg.sh $s $c e5 --tasks heldout --temperature 0.7 --repeat $r; done ) > /content/e5_${s}_${c}.log 2>&1 &
done; done; wait
(cd $R && zip -qu /content/e5_backup.zip *_e5.* /content/e5_*.log)
echo "$(date +%T) E5 done; E6 start (alone, A then full)"
for c in A full; do bash /content/run_cfg.sh banking $c e6 --tasks heldout --no-cache > /content/e6_banking_${c}.log 2>&1; done
(cd $R && zip -qu /content/e6_backup.zip *_e6.* /content/e6_*.log)
echo "$(date +%T) chain done"

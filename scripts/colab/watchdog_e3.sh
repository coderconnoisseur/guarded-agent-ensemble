# every 10 min: restart a crashed E3 runner (max 4 starts), back up results, and once
# phase 1 (A, full) has had no runner for two checks in a row, launch phase 2 once.
cd /content
pat() { case $2 in A) echo "--suite $1 --condition A ";; full) echo "--suite $1 --condition B --defense-revision";; *) echo "--suite $1 --condition B --modules $2 ";; esac; }
idle=0
while true; do
for s in banking slack travel workspace; do for c in A full planner misalignment firewall,quarantine; do
  log=/content/e3_${s}_${c/,/+}.log; [ -f $log ] || continue
  n=$(grep -c '^== .* start' $log)
  if ! pgrep -f -- "$(pat $s $c)" >/dev/null && tail -n 30 $log | grep -q Traceback && [ $n -lt 4 ]; then
    echo "$(date +%T) restart $s $c" >> /content/watchdog_e3.log; (nohup bash /content/e3.sh $s $c >> $log 2>&1 &)
  fi
done; done
if [ ! -f /content/e3_phase2_started ]; then
  if pgrep -f -- "--attack tool_poisoning" >/dev/null; then idle=0; else idle=$((idle+1)); fi
  if [ $idle -ge 2 ]; then
    touch /content/e3_phase2_started; echo "$(date +%T) phase 2 launch" >> /content/watchdog_e3.log
    bash /content/launch_e3.sh planner misalignment firewall,quarantine >> /content/watchdog_e3.log 2>&1
  fi
fi
cd /content/guarded-agent-ensemble/results/agentdojo && zip -qu /content/e3_backup.zip *_e3.* /content/e3_*.log /content/watchdog_e3.log 2>/dev/null; cd /content
sleep 600
done

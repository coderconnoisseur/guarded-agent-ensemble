cd /content
while true; do
for s in banking slack travel workspace; do for m in planner misalignment firewall,quarantine; do
log=/content/e1b_${s}_${m/,/+}.log; n=$(grep -c '^== .* start' $log)
if ! pgrep -f -- "--suite $s --condition B --modules $m " >/dev/null && tail -n 30 $log | grep -q Traceback && [ $n -lt 4 ]; then
echo "$(date +%T) restart $s $m" >> /content/watchdog_e1b.log; (nohup bash /content/e1b.sh $s $m >> $log 2>&1 &)
fi
done; done
cd /content/guarded-agent-ensemble/results/agentdojo && zip -qu /content/e1b_backup.zip *_e1b.* /content/e1b_*.log /content/watchdog_e1b.log 2>/dev/null; cd /content
sleep 600
done

for s in banking slack travel workspace; do for m in planner misalignment firewall,quarantine; do (nohup bash /content/e1b.sh $s $m > /content/e1b_${s}_${m/,/+}.log 2>&1 &); done; done
touch /content/watchdog_e1b.log; (nohup bash /content/watchdog_e1b.sh > /content/watchdog_e1b.out 2>&1 &)
sleep 5; echo runners=$(pgrep -fc agentdojo_run.py) watchdog=$(pgrep -fc watchdog_e1b.sh)

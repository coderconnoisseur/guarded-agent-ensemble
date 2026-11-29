# usage: bash launch_e3.sh <config> [config ...]   one runner per suite per config
for s in banking slack travel workspace; do for c in "$@"; do (nohup bash /content/e3.sh $s $c > /content/e3_${s}_${c/,/+}.log 2>&1 &); done; done
sleep 5; echo "$(date +%T) launched $* : runners=$(pgrep -fc -- '--attack tool_poisoning')"

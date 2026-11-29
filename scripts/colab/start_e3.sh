# phase 1 now; the watchdog starts phase 2; the chain runs E2, E5, E6 after E3 (amendments 4, 5)
cp /content/guarded-agent-ensemble/scripts/colab/run_cfg.sh /content/guarded-agent-ensemble/scripts/colab/chain_after_e3.sh /content/
bash /content/launch_e3.sh A full
touch /content/watchdog_e3.log; (nohup bash /content/watchdog_e3.sh > /content/watchdog_e3.out 2>&1 &)
(nohup bash /content/chain_after_e3.sh > /content/chain.log 2>&1 &)
sleep 2; echo watchdog=$(pgrep -fc "[w]atchdog_e3[.]sh") chain=$(pgrep -fc "[c]hain_after_e3[.]sh")

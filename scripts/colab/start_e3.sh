# phase 1 now; the watchdog starts phase 2 when phase 1 is done (amendment 4)
bash /content/launch_e3.sh A full
touch /content/watchdog_e3.log; (nohup bash /content/watchdog_e3.sh > /content/watchdog_e3.out 2>&1 &)
sleep 2; echo watchdog=$(pgrep -fc "[w]atchdog_e3[.]sh")

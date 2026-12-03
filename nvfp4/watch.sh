#!/bin/sh
# Live view of a running benchmark:  sh nvfp4/watch.sh [profile]     (default: rtx6000)
# Shows: container state + approximate spend, last progress/result/error lines from the sidecar log, and the raw vLLM server log tail.
P=${1:-rtx6000}
case $P in rtx6000|rtx6000_tune) RATE=0.000842;; b200) RATE=0.001736;; *) RATE=0.000222;; esac
C=$(modal container list 2>&1 | grep -o "ta-[A-Za-z0-9]*" | head -1)
echo "== $(date +%H:%M:%S)  container: ${C:-none (queued or finished)}"
modal volume get nvfp4-b200-results debug_$P.log /tmp/debug_$P.log --force >/dev/null 2>&1
echo "== sidecar log (last 8 key lines), full file: /tmp/debug_$P.log"
grep -E "ERROR|WARNING|RESTART|GATE|RESULT|RATIO|COST|KV |precision check|waiting for|RESUME|Traceback" /tmp/debug_$P.log | cut -c1-210 | tail -8
if [ -n "$C" ]; then
  echo "== vLLM server log tail (inside the container)"
  modal container exec $C -- sh -c 'F=$(ls -t /tmp/server_*.log | head -1); echo $F; tail -c 1500 $F | tr "\r" "\n" | grep -v "^\s*$" | tail -3 | cut -c1-200'
fi

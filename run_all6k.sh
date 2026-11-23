#!/bin/bash
cd ~/r8
while ! grep -q "^DONE" download_all.log; do
  if ! pgrep -f "[d]ownload_all.py" >/dev/null; then echo "DOWNLOAD_DIED" > all6k.log; exit 1; fi
  sleep 10
done
source .venv/bin/activate
python stream_all.py 256 /home/riftuser/r8/pipecat_all > all6k.log 2>&1
echo RUN_FINISHED >> all6k.log

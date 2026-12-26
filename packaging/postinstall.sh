#!/bin/sh
set -e
install -d -m 0755 /opt/squiz
if [ -d /run/systemd/system ]; then
  systemctl daemon-reload || true
  systemctl try-restart squiz.service || true
fi

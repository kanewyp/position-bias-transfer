#!/usr/bin/env bash
# Runs as root on every boot: power off after 60 min with GPU < 5% AND no SSH/VS Code connection.
cat >/usr/local/bin/posbias-idle-check <<'EOF'
#!/usr/bin/env bash
STATE=/var/tmp/posbias-idle-minutes
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
SSH_CONNS=$(ss -tn state established '( sport = :22 )' 2>/dev/null | tail -n +2 | wc -l)
if [[ "${UTIL:-0}" -lt 5 && "${SSH_CONNS}" -eq 0 ]]; then
  echo $(( $(cat "${STATE}" 2>/dev/null || echo 0) + 10 )) > "${STATE}"
else
  echo 0 > "${STATE}"
fi
if [[ $(cat "${STATE}") -ge 60 ]]; then echo 0 > "${STATE}"; /sbin/shutdown -h now; fi
EOF
chmod +x /usr/local/bin/posbias-idle-check
echo "*/10 * * * * root /usr/local/bin/posbias-idle-check" > /etc/cron.d/posbias-idle
echo 0 > /var/tmp/posbias-idle-minutes

cat > scripts/gcp/setup_network.sh <<'NETEOF'
#!/usr/bin/env bash
# One-time per-project network setup for Columbia's GCP org policy
# (constraints/compute.vmExternalIpAccess blocks public IPs on VMs).
#
#   Cloud NAT  -> outbound internet from the VM (uv, pip, HuggingFace, apt)
#   IAP firewall -> inbound SSH tunnelled through Google (35.235.240.0/20)
#
# Usage:
#   bash scripts/gcp/setup_network.sh              # create (idempotent)
#   bash scripts/gcp/setup_network.sh --delete     # tear down NAT to stop its hourly charge
#
# Cost note: a Cloud NAT gateway bills roughly $1/day while it exists, whether or
# not a VM is running. Delete it on long breaks; the firewall rule is free.
set -euo pipefail
REGION="${REGION:-us-central1}"
NETWORK="${NETWORK:-default}"
ROUTER="${ROUTER:-posbias-router}"
NAT="${NAT:-posbias-nat}"
FW="${FW:-allow-ingress-from-iap}"
PROJECT="$(gcloud config get-value project 2>/dev/null)"
[ -n "$PROJECT" ] || { echo "No active project. Run: gcloud config set project <ID>" >&2; exit 1; }

if [[ "${1:-}" == "--delete" ]]; then
  echo ">> Deleting NAT '${NAT}' and router '${ROUTER}' in ${REGION} (project ${PROJECT})"
  gcloud compute routers nats delete "${NAT}" --router="${ROUTER}" --region="${REGION}" --quiet 2>/dev/null \
    && echo "   NAT deleted" || echo "   NAT not found"
  gcloud compute routers delete "${ROUTER}" --region="${REGION}" --quiet 2>/dev/null \
    && echo "   router deleted" || echo "   router not found"
  echo ">> Firewall rule '${FW}' kept (free). VMs can no longer reach the internet."
  exit 0
fi

echo ">> Project: ${PROJECT}  Region: ${REGION}  Network: ${NETWORK}"

# 1. Private Google Access: lets the VM reach GCS/Google APIs without a public IP.
if gcloud compute networks subnets describe "${NETWORK}" --region="${REGION}" \
     --format="value(privateIpGoogleAccess)" 2>/dev/null | grep -qi true; then
  echo "   [ok] Private Google Access already on"
else
  gcloud compute networks subnets update "${NETWORK}" --region="${REGION}" \
    --enable-private-ip-google-access && echo "   [+] Private Google Access enabled"
fi

# 2. Cloud Router (required by Cloud NAT).
if gcloud compute routers describe "${ROUTER}" --region="${REGION}" >/dev/null 2>&1; then
  echo "   [ok] router ${ROUTER} exists"
else
  gcloud compute routers create "${ROUTER}" --network="${NETWORK}" --region="${REGION}" \
    && echo "   [+] router ${ROUTER} created"
fi

# 3. Cloud NAT: outbound internet for a VM with no public IP.
if gcloud compute routers nats describe "${NAT}" --router="${ROUTER}" --region="${REGION}" >/dev/null 2>&1; then
  echo "   [ok] NAT ${NAT} exists"
else
  gcloud compute routers nats create "${NAT}" --router="${ROUTER}" --region="${REGION}" \
    --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges \
    && echo "   [+] NAT ${NAT} created (~\$1/day while it exists)"
fi

# 4. Firewall rule for IAP SSH tunnels.
if gcloud compute firewall-rules describe "${FW}" >/dev/null 2>&1; then
  echo "   [ok] firewall rule ${FW} exists"
else
  gcloud compute firewall-rules create "${FW}" --network="${NETWORK}" \
    --allow=tcp:22 --source-ranges=35.235.240.0/20 \
    --description="Allow SSH from Google IAP tunnel range" \
    && echo "   [+] firewall rule ${FW} created"
fi

echo ""
echo ">> Network ready. Next:  bash scripts/gcp/create_vm.sh <vm-name>"
NETEOF
chmod +x scripts/gcp/setup_network.sh && bash -n scripts/gcp/setup_network.sh && echo "syntax OK"
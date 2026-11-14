#!/usr/bin/env bash
# 1x NVIDIA L4 VM in us-central1; tries zones a, b, c (L4 stock-outs happen).
# Usage: bash scripts/gcp/create_vm.sh <vm-name> [machine-type] [disk-gb] [--spot]
#   default:          bash scripts/gcp/create_vm.sh posbias-alice        (g2-standard-4, 100 GB)
#   more CPU RAM:     bash scripts/gcp/create_vm.sh posbias-teacher g2-standard-8
#   spot (cheaper):   bash scripts/gcp/create_vm.sh posbias-alice g2-standard-4 100 --spot
#   with public IP:   NO_ADDRESS=0 bash ...   (only outside the columbia.edu org)
#
# Columbia's org policy blocks public IPs, so VMs are created with --no-address by
# default. Run scripts/gcp/setup_network.sh ONCE per project first (Cloud NAT + IAP
# firewall), or the VM boots with no internet access.
set -euo pipefail
NAME="${1:?usage: create_vm.sh <vm-name> [machine-type] [disk-gb] [--spot]}"
MACHINE="${2:-g2-standard-4}"
DISK="${3:-100}"
SPOT="${4:-}"
NO_ADDRESS="${NO_ADDRESS:-1}"   # 1 = no public IP (Columbia org policy); 0 = request one
PROJECT="$(gcloud config get-value project 2>/dev/null)"
IMAGE_FAMILY="common-cu129-ubuntu-2204-nvidia-580"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXTRA=()
if [[ "${SPOT}" == "--spot" ]]; then
  EXTRA+=(--provisioning-model=SPOT --instance-termination-action=STOP)
fi
if [[ "${NO_ADDRESS}" == "1" ]]; then
  EXTRA+=(--no-address)
fi
# Pre-flight: a no-address VM without Cloud NAT has no internet and cannot install anything.
# `routers nats list` needs an explicit --router, so check every router in the region.
if [[ "${NO_ADDRESS}" == "1" ]]; then
  HAS_NAT=0
  for R in $(gcloud compute routers list --regions=us-central1 --format="value(name)" 2>/dev/null); do
    if gcloud compute routers nats list --router="${R}" --region=us-central1 \
         --format="value(name)" 2>/dev/null | grep -q .; then
      HAS_NAT=1
      break
    fi
  done
  if [[ "${HAS_NAT}" != "1" ]]; then
    echo "ERROR: no Cloud NAT found on any router in us-central1, so this VM would have" >&2
    echo "       no internet access (no uv, pip, HuggingFace or git)." >&2
    echo "       Run this once per project first:  bash scripts/gcp/setup_network.sh" >&2
    echo "       Already ran it? Check with:" >&2
    echo "         gcloud compute routers list --regions=us-central1" >&2
    exit 1
  fi
fi

ERRLOG="$(mktemp)"
for ZONE in us-central1-a us-central1-b us-central1-c; do
  echo ">> Trying ${ZONE} ..."
  if gcloud compute instances create "${NAME}" \
      --project="${PROJECT}" --zone="${ZONE}" \
      --machine-type="${MACHINE}" \
      --accelerator=type=nvidia-l4,count=1 \
      --maintenance-policy=TERMINATE \
      --image-family="${IMAGE_FAMILY}" --image-project=deeplearning-platform-release \
      --boot-disk-size="${DISK}GB" --boot-disk-type=pd-balanced \
      --metadata=install-nvidia-driver=True \
      --metadata-from-file=startup-script="${SCRIPT_DIR}/startup.sh" \
      --scopes=cloud-platform \
      ${EXTRA[@]+"${EXTRA[@]}"} 2>"${ERRLOG}"; then
    echo ">> Created ${NAME} in ${ZONE}."
    if [[ "${NO_ADDRESS}" == "1" ]]; then
      echo ""
      echo ">> Connect (terminal):"
      echo "   gcloud compute ssh ${NAME} --tunnel-through-iap --project ${PROJECT} --zone ${ZONE}"
      echo ""
      echo ">> Connect (VS Code): add this to ~/.ssh/config, then Remote-SSH to '${NAME}'"
      echo "   Host ${NAME}"
      echo "       HostName ${NAME}"
      echo "       IdentityFile ~/.ssh/google_compute_engine"
      echo "       User $(whoami)"
      echo "       ProxyCommand gcloud compute start-iap-tunnel %h %p --listen-on-stdin --project=${PROJECT} --zone=${ZONE}"
      echo ""
      echo "   Run the terminal command once first: it generates ~/.ssh/google_compute_engine"
      echo "   and prints the username to put in the User line."
    else
      echo ">> Connect: gcloud compute ssh ${NAME} --zone ${ZONE} -- -A"
    fi
    rm -f "${ERRLOG}"
    exit 0
  fi
  cat "${ERRLOG}" >&2
done

echo "" >&2
echo "All zones failed. The real reason is in the gcloud error above. Common causes:" >&2
echo "  ZONE_RESOURCE_POOL_EXHAUSTED  -> no L4 capacity; retry later or try --spot" >&2
echo "  QUOTA_EXCEEDED                -> request NVIDIA_L4_GPUS + GPUS_ALL_REGIONS quota" >&2
echo "  constraints/compute.vmExternalIpAccess -> org blocks public IPs (this is the" >&2
echo "                                   default already; do not set NO_ADDRESS=0 at Columbia)" >&2
rm -f "${ERRLOG}"
exit 1

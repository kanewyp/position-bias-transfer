#!/usr/bin/env bash
# 1x NVIDIA L4 VM in us-central1; tries zones a, b, c (L4 stock-outs happen).
# Usage: bash scripts/gcp/create_vm.sh <vm-name> [machine-type] [disk-gb] [--spot]
#   default:          bash scripts/gcp/create_vm.sh posbias-alice        (g2-standard-4, 100 GB)
#   more CPU RAM:     bash scripts/gcp/create_vm.sh posbias-teacher g2-standard-8
set -euo pipefail
NAME="${1:?usage: create_vm.sh <vm-name> [machine-type] [disk-gb] [--spot]}"
MACHINE="${2:-g2-standard-4}"
DISK="${3:-100}"
SPOT="${4:-}"
PROJECT="$(gcloud config get-value project 2>/dev/null)"
IMAGE_FAMILY="common-cu129-ubuntu-2204-nvidia-580"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXTRA=()
if [[ "${SPOT}" == "--spot" ]]; then
  EXTRA+=(--provisioning-model=SPOT --instance-termination-action=STOP)
fi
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
      ${EXTRA[@]+"${EXTRA[@]}"}; then
    echo ">> Created ${NAME} in ${ZONE}. Connect: gcloud compute ssh ${NAME} --zone ${ZONE} -- -A"
    exit 0
  fi
done
echo "No L4 capacity in us-central1 right now (or quota missing). Retry later." >&2
exit 1

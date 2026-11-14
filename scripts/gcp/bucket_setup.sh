#!/usr/bin/env bash
# Create the shared bucket and grant access.
# Usage: bash scripts/gcp/bucket_setup.sh <bucket> <owner-project> <member>...
#   member = user:alice@example.com | serviceAccount:123-compute@developer.gserviceaccount.com
set -euo pipefail
BUCKET="${1:?bucket name}"
PROJECT="${2:?owner project id}"
shift 2
if ! gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET}" \
    --project="${PROJECT}" --location=us-central1 --uniform-bucket-level-access
fi
for MEMBER in "$@"; do
  gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" \
    --member="${MEMBER}" --role=roles/storage.objectAdmin >/dev/null
  echo "granted objectAdmin to ${MEMBER}"
done

#!/usr/bin/env bash
# Download the frozen data and saved run outputs from the GitHub release into data/ and runs/.
#   bash scripts/download_artifacts.sh            # everything (~1.6 GB unpacked)
#   bash scripts/download_artifacts.sh data       # data/ only (needed for training)
#   bash scripts/download_artifacts.sh runs       # runs/ only (needed for the CPU analyses)
# Uses the GitHub CLI when it is installed and logged in, otherwise plain curl.
set -euo pipefail
REPO="kanewyp/position-bias-transfer"
TAG="v1.0-submission"
cd "$(dirname "$0")/.."

case "${1:-all}" in
  data) ASSETS=(data.tar.gz) ;;
  runs) ASSETS=(runs-e1.tar.gz runs-e2.tar.gz runs-e3.tar.gz runs-e4.tar.gz) ;;
  all) ASSETS=(data.tar.gz runs-e1.tar.gz runs-e2.tar.gz runs-e3.tar.gz runs-e4.tar.gz) ;;
  *) echo "usage: $0 [all|data|runs]" >&2; exit 2 ;;
esac

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fetch() {
  if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
    gh release download "$TAG" --repo "$REPO" --pattern "$1" --dir "$TMP" --clobber
  else
    curl -fL --retry 3 -o "$TMP/$1" "https://github.com/$REPO/releases/download/$TAG/$1"
  fi
}

fetch SHA256SUMS
for asset in "${ASSETS[@]}"; do
  echo "Downloading $asset"
  fetch "$asset"
  (cd "$TMP" && grep " $asset\$" SHA256SUMS | sha256sum -c -)
  tar -xzf "$TMP/$asset"
done
echo "Done."

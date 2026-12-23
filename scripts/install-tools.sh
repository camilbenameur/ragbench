#!/usr/bin/env bash
# Installs Terraform and the Floci AWS emulator for the current user (no sudo, no Docker). Linux only.
#   - Terraform: official zip from releases.hashicorp.com, checked against the signed SHA256SUMS
#     (GPG, pinned HashiCorp fingerprint) when gpg is available, and always against the sha256.
#   - Floci: release binary from github.com/floci-io/floci, checked against sha256sums.txt and, when
#     `uvx` is available, against its Sigstore bundle (identity = the project's release workflow).
# Usage: scripts/install-tools.sh [terraform|floci|all]
set -euo pipefail

TERRAFORM_VERSION="${TERRAFORM_VERSION:-1.17.3}"
FLOCI_VERSION="${FLOCI_VERSION:-2.6.0}"
HASHICORP_FPR="C874011F0AB405110D02105534365D9472D7468F"
BIN="${BIN_DIR:-${HOME}/.local/bin}"
SHARE="${HOME}/.local/share/floci"

if [ "$(uname -s)" != Linux ]; then
  echo "Linux only: this script installs Linux binaries (found $(uname -s))" >&2
  exit 2
fi

case "$(uname -m)" in
  x86_64) ARCH=amd64 ;;
  aarch64 | arm64) ARCH=arm64 ;;
  *) echo "unsupported architecture $(uname -m)" >&2; exit 2 ;;
esac

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$BIN" "$SHARE"

install_terraform() {
  if [ -x "$BIN/terraform" ] && "$BIN/terraform" version | head -1 | grep -q "v${TERRAFORM_VERSION}$"; then
    echo "terraform ${TERRAFORM_VERSION} already installed"
    return
  fi
  local base="https://releases.hashicorp.com/terraform/${TERRAFORM_VERSION}"
  local zip="terraform_${TERRAFORM_VERSION}_linux_${ARCH}.zip"
  local sums="terraform_${TERRAFORM_VERSION}_SHA256SUMS"
  curl -fsSL -o "$work/$zip" "$base/$zip"
  curl -fsSL -o "$work/$sums" "$base/$sums"
  curl -fsSL -o "$work/$sums.sig" "$base/$sums.sig"
  if command -v gpg >/dev/null; then
    export GNUPGHOME="$work/gnupg"; mkdir -m 700 "$GNUPGHOME"
    curl -fsSL -o "$work/hashicorp.asc" https://www.hashicorp.com/.well-known/pgp-key.txt
    gpg --batch --quiet --import "$work/hashicorp.asc"
    gpg --batch --status-fd 1 --verify "$work/$sums.sig" "$work/$sums" 2>/dev/null \
      | grep -q "^\[GNUPG:\] VALIDSIG .* ${HASHICORP_FPR}$" \
      || { echo "SHA256SUMS signature does not match the pinned HashiCorp key" >&2; exit 1; }
    echo "SHA256SUMS signature OK (key ${HASHICORP_FPR})"
  else
    echo "gpg not found: only the sha256 is checked" >&2
  fi
  (cd "$work" && grep " ${zip}\$" "$sums" | sha256sum -c -)
  # Python's zipfile instead of unzip, which minimal machines do not have
  python3 -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extract("terraform", sys.argv[2])' \
    "$work/$zip" "$work/tf"
  install -m 0755 "$work/tf/terraform" "$BIN/terraform"
  "$BIN/terraform" version | head -1
}

install_floci() {
  local dest="$SHARE/${FLOCI_VERSION}/floci"
  if [ -x "$dest" ]; then
    echo "floci ${FLOCI_VERSION} already installed at $dest"
    return
  fi
  local base="https://github.com/floci-io/floci/releases/download/${FLOCI_VERSION}"
  local name="floci-aws-linux-${ARCH}"
  curl -fsSL -o "$work/sha256sums.txt" "$base/sha256sums.txt"
  curl -fsSL -o "$work/$name" "$base/$name"
  (cd "$work" && grep " ${name}\$" sha256sums.txt | sha256sum -c -)
  if command -v uvx >/dev/null; then
    curl -fsSL -o "$work/$name.sigstore.json" "$base/$name.sigstore.json"
    (cd "$work" && uvx 'sigstore==4.*' verify identity --bundle "$name.sigstore.json" \
      --cert-identity "https://github.com/floci-io/floci/.github/workflows/release.yml@refs/tags/${FLOCI_VERSION}" \
      --cert-oidc-issuer https://token.actions.githubusercontent.com "$name")
  else
    echo "uvx not found: the Sigstore signature was NOT checked, only the sha256" >&2
  fi
  mkdir -p "$SHARE/${FLOCI_VERSION}"
  install -m 0755 "$work/$name" "$dest"
  echo "floci installed at $dest"
}

case "${1:-all}" in
  terraform) install_terraform ;;
  floci) install_floci ;;
  all) install_terraform; install_floci ;;
  *) echo "usage: $0 [terraform|floci|all]" >&2; exit 2 ;;
esac

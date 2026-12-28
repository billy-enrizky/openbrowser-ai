#!/bin/sh
# Installs the OpenBrowser local program for the browser extension.
#
#   curl -fsSL https://openbrowser.me/install.sh | bash
#
# Downloads the platform installer from the latest GitHub release, checks its
# SHA-256 against SHA256SUMS, and runs it with the arguments given here.
set -eu

BASE_URL="${OPENBROWSER_RELEASE_BASE:-https://github.com/billy-enrizky/openbrowser-ai/releases/latest/download}"
TMP_DIR=""

cleanup() {
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

fail() {
  printf 'OpenBrowser install failed: %s\n' "$1" >&2
  exit 1
}

case "$(uname -s)" in
  Darwin) os="macos" ;;
  Linux) os="linux" ;;
  *) fail "this system is not supported (expected macOS or Linux)" ;;
esac

case "$(uname -m)" in
  arm64|aarch64) arch="arm64" ;;
  x86_64|amd64) arch="x86_64" ;;
  *) fail "this processor is not supported: $(uname -m)" ;;
esac

asset="openbrowser-installer-${os}-${arch}"

if command -v curl >/dev/null 2>&1; then
  fetch() { curl -fsSL "$1" -o "$2"; }
elif command -v wget >/dev/null 2>&1; then
  fetch() { wget -qO "$2" "$1"; }
else
  fail "curl or wget is required"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/openbrowser-install.XXXXXX")" || fail "could not create a temporary folder"

fetch "${BASE_URL}/${asset}" "${TMP_DIR}/${asset}" || fail "could not download ${asset} from ${BASE_URL}"
fetch "${BASE_URL}/SHA256SUMS" "${TMP_DIR}/SHA256SUMS" || fail "could not download SHA256SUMS"

expected="$(awk -v name="${asset}" '$2 == name || $2 == "*" name { print $1 }' "${TMP_DIR}/SHA256SUMS" | head -n 1)"
[ -n "$expected" ] || fail "no checksum for ${asset} in SHA256SUMS"

if command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "${TMP_DIR}/${asset}" | awk '{ print $1 }')"
elif command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "${TMP_DIR}/${asset}" | awk '{ print $1 }')"
else
  fail "shasum or sha256sum is required"
fi

if [ "$expected" != "$actual" ]; then
  fail "the checksum of ${asset} does not match SHA256SUMS"
fi

chmod +x "${TMP_DIR}/${asset}"
"${TMP_DIR}/${asset}" "$@"

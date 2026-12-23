#!/bin/bash
# One-line Mac installer for Shift Happens (macOS 14+ Apple silicon, or macOS 13.3+ Intel).
# Usage:
#   curl -fsSL https://github.com/{{REPOSITORY}}/releases/latest/download/install-macos.sh | bash
#
# Downloads ShiftHappens-macos-kit.zip and SHA256SUMS.txt with curl (no Gatekeeper quarantine flag),
# verifies the SHA-256 checksum, unpacks, and opens the Shift Happens installer window.
set -eu

REPO='{{REPOSITORY}}'
BASE="${SHIFT_HAPPENS_RELEASE_BASE:-https://github.com/$REPO/releases/latest/download}"
BASE="${BASE%/}"
KIT_NAME='ShiftHappens-macos-kit.zip'

WORK=$(mktemp -d -t shifthappens-kit)
trap 'rm -rf "$WORK"' EXIT

echo "Shift Happens: downloading installer kit..."
curl -fsSL --retry 3 -o "$WORK/SHA256SUMS.txt" "$BASE/SHA256SUMS.txt"
curl -fsSL --retry 3 -o "$WORK/$KIT_NAME" "$BASE/$KIT_NAME"

EXPECTED=$(awk -v f="$KIT_NAME" '{sub(/^\*/, "", $2); if ($2 == f) print tolower($1)}' "$WORK/SHA256SUMS.txt" | head -n 1)
[ -n "$EXPECTED" ] || { echo "SHA256SUMS.txt did not list $KIT_NAME." >&2; exit 1; }
ACTUAL=$(shasum -a 256 "$WORK/$KIT_NAME" | awk '{print tolower($1)}')
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "Checksum mismatch for $KIT_NAME (expected $EXPECTED, got $ACTUAL). Download aborted." >&2
  exit 1
fi

echo "Checksum verified. Unpacking..."
UNPACK="$WORK/unpacked"
mkdir -p "$UNPACK"
if command -v ditto >/dev/null 2>&1; then
  ditto -x -k "$WORK/$KIT_NAME" "$UNPACK"
else
  unzip -q "$WORK/$KIT_NAME" -d "$UNPACK"
fi
if command -v xattr >/dev/null 2>&1; then
  xattr -dr com.apple.quarantine "$UNPACK" 2>/dev/null || true
fi

INSTALL_SH=$(find "$UNPACK" -name install.sh -type f | head -n 1)
[ -n "$INSTALL_SH" ] || { echo "install.sh was not found inside $KIT_NAME." >&2; exit 1; }

if [ "${SHIFT_HAPPENS_BOOTSTRAP_NO_RUN:-}" = "1" ]; then
  echo "Prepared installer at $INSTALL_SH"
  exit 0
fi

echo "Starting Shift Happens installer..."
# Piped from curl, this script's input is the pipe. install.sh opens the app when it is done only with a
# terminal on both ends, so it gets the Terminal window's own input where there is one.
if [ -t 1 ] && (exec </dev/tty) 2>/dev/null; then
  exec /bin/bash "$INSTALL_SH" </dev/tty
fi
exec /bin/bash "$INSTALL_SH"

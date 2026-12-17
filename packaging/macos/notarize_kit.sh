#!/bin/sh
# Sign and notarize ShiftHappens-<version>-macos-kit.zip on macOS with an Apple Developer ID.
#
# Prerequisites on macOS:
#   1. Developer ID Application certificate installed in Keychain (APPLE_SIGN_IDENTITY).
#   2. Notarytool credentials stored via:
#        xcrun notarytool store-credentials "$APPLE_NOTARY_PROFILE" \
#          --apple-id "<you@example.com>" --team-id "<TEAMID>" --password "<app-specific-password>"
#
# Usage:
#   APPLE_SIGN_IDENTITY="Developer ID Application: ..." \
#   APPLE_NOTARY_PROFILE="shift-happens-notary" \
#   sh packaging/macos/notarize_kit.sh dist/ShiftHappens-0.4.10-macos-kit.zip
set -eu

if [ $# -ne 1 ]; then
  echo "Usage: $0 <ShiftHappens-X.Y.Z-macos-kit.zip>" >&2
  exit 2
fi

KIT_ZIP="$1"
[ -f "$KIT_ZIP" ] || { echo "Not found: $KIT_ZIP" >&2; exit 1; }
: "${APPLE_SIGN_IDENTITY:?Set APPLE_SIGN_IDENTITY to your Developer ID Application identity}"
: "${APPLE_NOTARY_PROFILE:?Set APPLE_NOTARY_PROFILE to your xcrun notarytool keychain profile}"

WORK=$(mktemp -d -t shifthappens-notarize)
trap 'rm -rf "$WORK"' EXIT

ditto -x -k "$KIT_ZIP" "$WORK/unpacked"
TOP_DIR=$(find "$WORK/unpacked" -mindepth 1 -maxdepth 1 -type d | head -n 1)
APP_BUNDLE="$TOP_DIR/Install Shift Happens.app"
[ -d "$APP_BUNDLE" ] || { echo "Install Shift Happens.app not found inside $KIT_ZIP" >&2; exit 1; }

echo "Signing $APP_BUNDLE ..."
codesign --force --options runtime --timestamp --sign "$APPLE_SIGN_IDENTITY" "$APP_BUNDLE"
codesign --verify --deep --strict --verbose=2 "$APP_BUNDLE"

echo "Submitting to Apple Notary Service ..."
ditto -c -k --keepParent "$APP_BUNDLE" "$WORK/submit.zip"
xcrun notarytool submit "$WORK/submit.zip" --keychain-profile "$APPLE_NOTARY_PROFILE" --wait

echo "Stapling notarization ticket ..."
xcrun stapler staple "$APP_BUNDLE"
xcrun stapler validate "$APP_BUNDLE"

echo "Re-packing $KIT_ZIP ..."
OUT_ZIP="$WORK/repacked.zip"
ditto -c -k --keepParent "$TOP_DIR" "$OUT_ZIP"
mv "$OUT_ZIP" "$KIT_ZIP"

KIT_NAME=$(basename "$KIT_ZIP")
HASH=$(shasum -a 256 "$KIT_ZIP" | awk '{print tolower($1)}')
printf '%s  %s\n' "$HASH" "$KIT_NAME" > "${KIT_ZIP}.sha256"
echo "Signed and notarized: $KIT_ZIP ($HASH)"

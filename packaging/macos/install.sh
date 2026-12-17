#!/bin/bash
# Install Shift Happens on a Mac, for this user only and without admin rights: Apple silicon with macOS 14 or later, or
# an Intel Mac with macOS 13.3 or later.
#
# The kit's "Install Shift Happens.app" runs this script hidden behind its progress window (window.js; both are in the
# app's Contents/Resources, with the rest of the kit), and the installed "Uninstall Shift Happens.app" runs it with
# --uninstall; the executable of both apps (launcher.sh) runs it in Terminal instead when the window does not get it
# going. The installed app runs it for an update that needs new packages or models:
# --stage, then --switch. From Terminal, with R=".../Install Shift Happens.app/Contents/Resources":
#
#   bash "$R/install.sh"                 install, or repair an installation (an older one is updated)
#   bash "$R/install.sh" --uninstall     remove the program and its apps
#   bash "$R/install.sh" --stage --progress FILE
#        build the new version beside the running one, in program.next (a link to a folder program-<time>)
#   bash "$R/install.sh" --switch --wait-pid PID [--relaunch] --progress FILE
#        once process PID has ended, make program point to that folder; the old version is put back if it fails
#
# Everything goes into ~/Library/Application Support/Shift Happens/program (iCloud syncs only Desktop and Documents):
# uv (and on an Intel Mac micromamba), Python, the environment with the app and its pinned packages, and the
# prediction models. The app writes its compound library one level up, which is why the program has a folder of its
# own. A staged update is built in a folder of its own and program becomes a link to it, because the environment
# holds its own absolute path (a conda environment cannot be renamed); the app reads every file through program/. The
# apps are ~/Applications/Shift Happens.app and ~/Applications/Uninstall Shift Happens.app. Every step is logged to
# install.log in the program folder.
#
# Progress: with --progress FILE, one JSON object per line is added to FILE:
# "start" before anything else (launcher.sh waits for it), then
# "step" (index, count, title, total bytes, 0 when not a download), "progress" (done: bytes this Mac received since the
# step began, a stand-in for the download's progress, which uv and micromamba do not report), "note" (message, a
# sentence to show), then "done" (with a message after --uninstall), "error" (message, log) or "cancelled". Creating
# FILE.cancel stops it within a second. Exit codes: 0 done, 1 failed, 2 refused before starting, 3 cancelled,
# 4 another installer is running, 5 the switch failed and the old version was put back.
#
# Downloads: the two tools are fetched at once with curl, resuming a partial file
# (byte ranges) and retrying with waits of 2, 4, 8, 16 and 32 s, each checked against its SHA-256; Python, the packages
# and the models are fetched by uv, micromamba and the setup scripts, which check every file's hash, and each of those
# steps is tried three times (finished files are kept between tries) before it is reported as failed.
#
# Test hook, for running this script on Linux: SHIFT_HAPPENS_INSTALL_TEST=1 skips the platform checks (macOS, its
# version) and takes the route from SHIFT_HAPPENS_ARCH (arm64, the default, or x86_64). Only in that mode,
# SHIFT_HAPPENS_UV_ASSET with SHIFT_HAPPENS_UV_SHA256 (uv's release file for that platform and its SHA-256),
# SHIFT_HAPPENS_REQUIREMENTS (a hashed requirements file for that platform), SHIFT_HAPPENS_PYTHON (a Python version),
# SHIFT_HAPPENS_RETRY_WAIT (seconds before a step is tried again, 5 otherwise; curl's waits are not changed), and for
# the Intel route SHIFT_HAPPENS_MICROMAMBA_ASSET with SHIFT_HAPPENS_MICROMAMBA_SHA256 and SHIFT_HAPPENS_CONDA_LOCK (an
# explicit conda lock for that platform) replace the pinned values. Nothing else differs between test and real runs.
#
# Written for the bash 3.2 and BSD tools that macOS ships (shasum, curl, tar, df, netstat, cp -c); no GNU-only options.
set -u
# An app started from the Finder gets launchd's short PATH; the tools used here are all in these folders.
PATH="$PATH:/usr/bin:/bin:/usr/sbin:/sbin"

# uv rather than a bare python-build-standalone download: one pinned, checksummed binary fetches a Python it checks
# against the checksums built into that uv release, and installs the hashed package pins, with no other tool needed.
UV_VERSION=0.13.7
PYTHON_VERSION=3.13.1
NEEDED_GB=6
# Intel Macs: PyTorch publishes no macOS x86_64 wheels after 2.2.2 (built for NumPy 1, which the app no longer takes),
# so there Python and every compiled package come from conda-forge, installed by micromamba from an explicit lock that
# gives each package's SHA-256 (environment-macos-x86_64.txt), and uv adds the rest without resolving again.
MICROMAMBA_VERSION=2.10.0-0

KIT=$(cd "$(dirname "$0")" && pwd -P)
# Which Mac: a Terminal running under Rosetta on Apple silicon reports x86_64, but the Mac still has arm64.
if [ "${SHIFT_HAPPENS_INSTALL_TEST:-}" = 1 ]; then
  ARCH=${SHIFT_HAPPENS_ARCH:-arm64}
elif [ "$(uname -m)" = arm64 ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
  ARCH=arm64
else
  ARCH=x86_64
fi
if [ "$ARCH" = arm64 ]; then
  UV_ASSET=uv-aarch64-apple-darwin.tar.gz
  UV_SHA256=81b811b57e4624df7ed3aac148e0359100d9962f3d9dce00aec533dc2e086731   # the release's .sha256 file
  REQUIREMENTS="$KIT/requirements-macos-arm64.txt"
  MACOS_NEEDED=14.0
  MACOS_WORDS="macOS 14 (Sonoma) or later"
else
  UV_ASSET=uv-x86_64-apple-darwin.tar.gz
  UV_SHA256=20c47e4c1f630b8abaff8c291fa9b9aa300fef92c4fbff95adf198b55287cda7
  REQUIREMENTS="$KIT/requirements-macos-x86_64.txt"
  CONDA_LOCK="$KIT/environment-macos-x86_64.txt"
  MICROMAMBA_ASSET=micromamba-osx-64
  MICROMAMBA_SHA256=8421462a1ef1df9f7acd114f9e2a24c1332ce4f4e29f44465b4acb44e2755172   # the release's .sha256 file
  # conda-forge's rdkit needs macOS 13.3 (its libpq is built for it); PySide6 6.11 needs 13.
  MACOS_NEEDED=13.3
  MACOS_WORDS="macOS 13.3 (Ventura) or later on an Intel Mac"
fi
DATA="$HOME/Library/Application Support/Shift Happens"
PROGRAM="$DATA/program"
NEXT="$DATA/program.next"
ROOT=$PROGRAM
APP="$HOME/Applications/Shift Happens.app"
UNINSTALLER="$HOME/Applications/Uninstall Shift Happens.app"
LOCK="$DATA/install.lock"
LOG=
HAVE_LOCK= EXISTED= CHILD= PIDS= METER= WATCHER= STARTED=$SECONDS
RETRY_WAIT=5

if [ "${SHIFT_HAPPENS_INSTALL_TEST:-}" = 1 ]; then
  UV_ASSET=${SHIFT_HAPPENS_UV_ASSET:-$UV_ASSET}
  UV_SHA256=${SHIFT_HAPPENS_UV_SHA256:-$UV_SHA256}
  REQUIREMENTS=${SHIFT_HAPPENS_REQUIREMENTS:-$REQUIREMENTS}
  PYTHON_VERSION=${SHIFT_HAPPENS_PYTHON:-$PYTHON_VERSION}
  RETRY_WAIT=${SHIFT_HAPPENS_RETRY_WAIT:-$RETRY_WAIT}
  if [ "$ARCH" = x86_64 ]; then
    MICROMAMBA_ASSET=${SHIFT_HAPPENS_MICROMAMBA_ASSET:-$MICROMAMBA_ASSET}
    MICROMAMBA_SHA256=${SHIFT_HAPPENS_MICROMAMBA_SHA256:-$MICROMAMBA_SHA256}
    CONDA_LOCK=${SHIFT_HAPPENS_CONDA_LOCK:-$CONDA_LOCK}
  fi
fi

usage() {
  cat <<'EOF'
Installs Shift Happens for you on this Mac (Apple silicon with macOS 14 or later, or an Intel Mac with macOS 13.3 or
later). No administrator rights are needed. The kit's Install Shift Happens app runs this script for you.

  bash install.sh               install (running it again repairs an installation, and a newer kit updates it)
  bash install.sh --uninstall   remove the program and the apps; your experiments, your compound library and any
                                API key in the Keychain are kept
  bash install.sh --help        show this text

The program goes into ~/Library/Application Support/Shift Happens/program and the apps into ~/Applications. The app
itself runs --stage and --switch (with --progress, --wait-pid and --relaunch) for an update.
EOF
}

MODE=install PROGRESS= WAIT_PID= RELAUNCH=
while [ $# -gt 0 ]; do
  case $1 in
    --uninstall) MODE=uninstall ;;
    --stage) MODE=stage ;;
    --switch) MODE=switch ;;
    --relaunch) RELAUNCH=1 ;;
    --progress) [ $# -gt 1 ] || { usage >&2; exit 2; }; PROGRESS=$2; shift ;;
    --wait-pid) [ $# -gt 1 ] || { usage >&2; exit 2; }; WAIT_PID=$2; shift ;;
    --help|-h) usage; exit 0 ;;
    *) printf 'Unknown option %s.\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
# What a person does to carry on after a failure: the window has Try again; Terminal has the same line.
if [ -n "$PROGRESS" ]; then AGAIN="click Try again"; else AGAIN="run the same command again"; fi
case $MODE in stage) COUNT=4 ;; switch) COUNT=2 ;; uninstall) COUNT=1 ;; *) COUNT=5 ;; esac

# One JSON line for the progress file: the event, then its fields as name and value (numbers as they are).
quote() { printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\t\n' '  ')"; }
event() {
  [ -n "$PROGRESS" ] || return 0
  local line="{\"event\": \"$1\""
  shift
  while [ $# -gt 1 ]; do
    case $2 in
      ''|*[!0-9]*) line="$line, \"$1\": $(quote "$2")" ;;
      *) line="$line, \"$1\": $2" ;;
    esac
    shift 2
  done
  printf '%s}\n' "$line" >>"$PROGRESS"
}
say() {
  printf '%s\n' "$*"
  if [ -n "$LOG" ]; then printf '%s  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG"; fi
}
note() { say "$1"; event note message "$1"; }
# Before the program folder exists there is no log: the sentence alone. $2: the exit code (2, or 4 for the lock).
refuse() {
  event error message "$(printf '%s' "${1:0:1}" | tr '[:lower:]' '[:upper:]')${1:1}" log ""
  printf 'Shift Happens was not installed: %s\n' "$1" >&2
  exit "${2:-2}"
}
fail() {
  meter_stop
  if [ -n "$LOG" ]; then printf '%s  FAILED: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" >>"$LOG"; fi
  event error message "$(printf '%s' "${1:0:1}" | tr '[:lower:]' '[:upper:]')${1:1}" log "$LOG"
  printf 'Shift Happens could not be installed: %s The details are in %s\n' "$1" "$LOG" >&2
  exit "${2:-1}"
}

# Long commands run in the background and are waited for, so that a cancel (a TERM) is acted on at once rather than
# when the command ends: bash runs a trap only between commands, but it interrupts a wait.
run() { "$@" >>"$LOG" 2>&1 & CHILD=$!; wait "$CHILD"; }
pause() { sleep "$1" & CHILD=$!; wait "$CHILD"; }
# Every process this script started, and theirs.
stop_tree() {
  local child
  for child in $(pgrep -P "$1" 2>/dev/null); do stop_tree "$child"; done
  [ "$1" = $$ ] || kill "$1" 2>/dev/null
}

# Bytes received by this computer's network interfaces: macOS's netstat -ib (Wi-Fi and Ethernet, the en* rows that
# carry an address), or Linux's /proc/net/dev in test mode; 0 when neither can be read.
received() {
  if [ -r /proc/net/dev ]; then
    sed 's/:/ /' /proc/net/dev | awk 'NR > 2 && $1 != "lo" {s += $2} END {printf "%.0f\n", s}'
  else
    netstat -ib 2>/dev/null | awk '$1 ~ /^en/ && $3 ~ /^<Link#/ && $4 ~ /:/ {s += $7} END {printf "%.0f\n", s}'
  fi
}
meter_stop() { [ -z "$METER" ] || { kill "$METER" 2>/dev/null; wait "$METER" 2>/dev/null; METER=; }; }
# step N TEXT MB: says which step this is, and while the progress is watched, counts what arrives during it.
step() {
  STARTED=$SECONDS
  meter_stop
  say "$2"
  event step index "$1" count "$COUNT" title "$2" total $(($3 * 1000000))
  if [ -n "$PROGRESS" ] && [ "$3" -gt 0 ]; then
    ( base=$(received)
      while :; do sleep 1; now=$(received); got=$(( ${now:-0} - ${base:-0} )); event progress done $(( got < 0 ? 0 : got )); done ) &
    METER=$!
  fi
}
took() { meter_stop; say "  done in $((SECONDS - STARTED)) s"; }

# again N COMMAND...: the command up to N times, waiting RETRY_WAIT, then three times as long, between tries.
again() {
  local tries=$1 try=1 wait=$RETRY_WAIT
  shift
  until run "$@"; do
    [ "$try" -lt "$tries" ] || return 1
    say "  That did not work (try $try of $tries); trying again in $wait s..."
    pause "$wait"
    try=$((try + 1)) wait=$((wait * 3))
  done
}

# fetch URL FILE SHA256: one file by curl into FILE.part, resumed from where an earlier try stopped (a byte range),
# up to six tries with waits of 2, 4, 8, 16 and 32 s; a whole file whose checksum differs is fetched once more from the
# start, and so is a part that would not resume after three tries. Returns 2 when the file still differs, 1 when it
# could not be fetched.
fetch() {
  local url=$1 out=$2 sum=$3 try=1 fresh= rc
  while :; do
    if [ -f "$out.part" ] && [ "$(shasum -a 256 "$out.part" | awk '{print $1}')" = "$sum" ]; then
      mv -f "$out.part" "$out" && return 0
    fi
    run curl -fsSL --proto '=https' --connect-timeout 30 --speed-limit 1024 --speed-time 60 -C - -o "$out.part" "$url"
    rc=$?
    if [ "$rc" = 0 ]; then
      [ "$(shasum -a 256 "$out.part" | awk '{print $1}')" = "$sum" ] && { mv -f "$out.part" "$out"; return 0; }
      rm -f "$out.part"
      [ -z "$fresh" ] || return 2
      fresh=1
      continue
    fi
    # 33 and 36: the server would not resume; after three tries a part may be what stops it.
    case $rc in 33|36) rm -f "$out.part" ;; esac
    [ "$try" -lt 3 ] || rm -f "$out.part"
    [ "$try" -lt 6 ] || return 1
    pause $((1 << try))
    try=$((try + 1))
  done
}

# A cancel (FILE.cancel, a TERM from the app, Ctrl-C in Terminal): everything this script started stops. A first
# installation is then removed entirely, an earlier one is left as it was, and a staged update keeps what it fetched
# for the next try.
stopped() {
  trap - INT TERM
  meter_stop
  stop_tree $$
  wait 2>/dev/null
  if [ "$MODE" = install ] && [ -z "$EXISTED" ] && [ -n "$LOG" ]; then
    rm -rf "$ROOT" "$APP" "$UNINSTALLER"
    LOG=
  else
    say "Stopped before it finished; what was installed before is kept."
  fi
  release_lock
  rmdir "$DATA" 2>/dev/null
  event cancelled
  printf 'The installation was stopped before it finished; %s to install Shift Happens.\n' "$AGAIN" >&2
  exit 3
}

# One installer at a time: a second one (the app opened twice, Terminal beside the window, an update while the
# installer runs) says so.
take_lock() {
  mkdir -p "$DATA" || refuse "the folder $DATA could not be made."
  if ! mkdir "$LOCK" 2>/dev/null; then
    other=$(cat "$LOCK/pid" 2>/dev/null)
    if [ -n "$other" ] && kill -0 "$other" 2>/dev/null; then
      refuse "Shift Happens is already being installed or removed in another window. Wait for that to finish." 4
    fi
    rm -rf "$LOCK"
    mkdir "$LOCK" || refuse "the folder $DATA could not be written to."
  fi
  echo $$ >"$LOCK/pid"
  HAVE_LOCK=1
}
release_lock() { [ -z "$HAVE_LOCK" ] || rm -rf "$LOCK"; HAVE_LOCK=; }
finish() {
  meter_stop
  [ -z "$WATCHER" ] || kill "$WATCHER" 2>/dev/null
  release_lock
}
trap finish EXIT

# The app holds files an install replaces: it waits until no copy of the app runs from the program folder (program, or
# the folder program points to).
app_running() { pgrep -f "$DATA/program[^/]*/env/bin/python -m reactionnmr" >/dev/null 2>&1; }
wait_for_app() {
  if app_running; then
    note "Shift Happens is open. Quit it (Shift Happens menu > Quit Shift Happens) and this will go on by itself."
    while app_running; do pause 2; done
  fi
}
# A folder and everything in it, and the folder a link points to.
remove() {
  local path
  for path; do
    [ -L "$path" ] && rm -rf "$(cd "$path" && pwd -P)"
    rm -rf "$path"
  done
}

# The first line of the progress file, before any check: the apps' executable (launcher.sh) gives this script 10 s to
# write it, and runs the script in Terminal when it has not.
event start

if [ "$(id -u)" = 0 ]; then
  refuse "it was started as the administrator (with sudo, or as root). Run the same command again without sudo."
fi
if [ -z "${HOME:-}" ] || [ "$HOME" = / ]; then
  refuse "your home folder could not be found (HOME is not set)."
fi

if [ "$MODE" = uninstall ]; then
  if [ ! -e "$PROGRAM" ] && [ ! -e "$APP" ] && [ ! -e "$UNINSTALLER" ]; then
    event done message "Shift Happens is not installed for this user; nothing was removed."
    printf 'Shift Happens is not installed for this user; nothing was removed.\n'
    exit 0
  fi
  take_lock
  event step index 1 count 1 title "Removing Shift Happens" total 0
  wait_for_app
  remove "$APP" "$UNINSTALLER" "$PROGRAM" "$NEXT" "$DATA/program.old" "$DATA"/program-* \
    || refuse "Shift Happens could not be removed completely. Quit it and remove it again." 1
  release_lock
  rmdir "$DATA" 2>/dev/null
  KEPT="Kept: your experiments (in ~/Shift Happens, or the folder you chose), the app's compound library and records in $DATA, and any API key you saved, which stays in the macOS Keychain until you delete it in Keychain Access."
  event done message "Shift Happens was removed. $KEPT"
  printf 'Shift Happens was removed: the apps in ~/Applications and the program in %s.\n%s\n' "$PROGRAM" "$KEPT"
  exit 0
fi

# Whether macOS version $1 is older than $2 (major.minor).
older() {
  local have_minor need_minor
  have_minor=$(printf '%s' "$1" | awk -F. '{print $2 + 0}')
  need_minor=$(printf '%s' "$2" | awk -F. '{print $2 + 0}')
  [ "${1%%.*}" -lt "${2%%.*}" ] || { [ "${1%%.*}" -eq "${2%%.*}" ] && [ "$have_minor" -lt "$need_minor" ]; }
}

if [ "${SHIFT_HAPPENS_INSTALL_TEST:-}" != 1 ]; then
  [ "$(uname -s)" = Darwin ] || refuse "Shift Happens needs a Mac, and this computer runs $(uname -s)."
  MACOS=$(sw_vers -productVersion 2>/dev/null)
  case "${MACOS%%.*}" in
    ''|*[!0-9]*) refuse "the version of macOS could not be read." ;;
  esac
  if older "$MACOS" "$MACOS_NEEDED"; then
    if [ "$ARCH" = arm64 ]; then
      refuse "Shift Happens needs $MACOS_WORDS, and this Mac has macOS $MACOS. Update macOS in System Settings, General, Software Update, then install Shift Happens again."
    fi
    refuse "Shift Happens needs $MACOS_WORDS, and this Mac has macOS $MACOS. Update macOS in System Settings, General, Software Update, then install Shift Happens again. Intel Macs made before 2017 (2018 for the MacBook Air and Mac mini) cannot install macOS 13, and Shift Happens does not run on them."
  fi
fi

HOME_REAL=$(cd "$HOME" && pwd -P)
case "$HOME_REAL/" in
  */Dropbox*/*|*/OneDrive*/*|*/Library/CloudStorage/*)
    refuse "your home folder ($HOME_REAL) is inside Dropbox or OneDrive, which would copy and lock the program's files while it runs. Ask whoever set up this Mac to move the home folder out of it." ;;
esac
if [ "$MODE" != switch ]; then
  FREE_KB=$(df -Pk "$HOME" | awk 'NR == 2 {print $4}')
  if [ "${FREE_KB:-0}" -lt $((NEEDED_GB * 1024 * 1024)) ]; then
    refuse "Shift Happens needs about $NEEDED_GB GB of free disk space, and this Mac has $((${FREE_KB:-0} / 1024 / 1024)) GB free. Empty the Trash or move some files off this Mac, then install Shift Happens again."
  fi
fi

WHEEL=
for candidate in "$KIT"/reactionnmr_bridge-*-py3-none-any.whl; do
  [ -f "$candidate" ] && WHEEL=$candidate
done
RAINBOW=
if [ "$ARCH" = x86_64 ]; then
  for candidate in "$KIT"/rainbow_api-*-py3-none-any.whl; do
    [ -f "$candidate" ] && RAINBOW=$candidate
  done
  [ -n "$RAINBOW" ] && [ -f "$CONDA_LOCK" ] \
    || refuse "the installer is missing some of its files. Unzip the download again and open the new Install Shift Happens."
fi
for needed in "$REQUIREMENTS" "$WHEEL" "$KIT/setup_csp5.py" "$KIT/setup_nmrnet.py" "$KIT/setup_shiftdb.py" \
              "$KIT/ShiftdbBridge.java" "$KIT/ShiftHappens.icns" "$KIT/window.js" "$KIT/launcher.sh" "$KIT/kit.json" \
              "$KIT/licenses/GPL-3.0.txt"; do
  [ -n "$needed" ] && [ -f "$needed" ] \
    || refuse "the installer is missing some of its files. Unzip the download again and open the new Install Shift Happens."
done
VERSION=${WHEEL##*/reactionnmr_bridge-}
VERSION=${VERSION%%-*}

take_lock
trap stopped INT TERM
# The app's Cancel: FILE.cancel, looked for every second.
if [ -n "$PROGRESS" ]; then
  rm -f "$PROGRESS.cancel"
  ( while sleep 1; do [ -e "$PROGRESS.cancel" ] && { kill -TERM $$; exit 0; }; done ) &
  WATCHER=$!
fi
# The Mac stays awake while this script runs (it would otherwise sleep when idle during the long downloads).
if command -v caffeinate >/dev/null 2>&1; then caffeinate -i -w $$ & fi

# The apps: small bundles whose executable is a shell script, which needs no code signature. Files this script makes
# carry no quarantine flag (only files a browser or mail client downloads do), so Gatekeeper does not stop them; the
# flag is still removed from everything installed, in case macOS passed it on from the quarantined installer.
# bundle FOLDER NAME ID: an app bundle's Info.plist, with the kit's icon.
bundle() {
  rm -rf "$1"
  mkdir -p "$1/Contents/MacOS" "$1/Contents/Resources" || fail "the app could not be made in ~/Applications."
  cat >"$1/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>$2</string>
  <key>CFBundleIdentifier</key><string>$3</string>
  <key>CFBundleName</key><string>$2</string>
  <key>CFBundleIconFile</key><string>ShiftHappens.icns</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>LSMinimumSystemVersion</key><string>$MACOS_NEEDED</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
  # cat takes no flags along.
  cat "$KIT/ShiftHappens.icns" >"$1/Contents/Resources/ShiftHappens.icns" || fail "the app's icon could not be copied."
}
make_apps() {
  bundle "$APP" "Shift Happens" edu.mit.elkinlab.shifthappens
  cat >"$APP/Contents/MacOS/Shift Happens" <<'EOF'
#!/bin/sh
# Starts Shift Happens from the program folder that install.sh made, passing on any options (--diagnose-stalls);
# what the app prints goes to launch.log there.
ROOT="$HOME/Library/Application Support/Shift Happens/program"
export SHIFT_HAPPENS_PREDICTION="$ROOT/prediction"
unset PYTHONHOME PYTHONPATH
exec "$ROOT/env/bin/python" -m reactionnmr "$@" >"$ROOT/launch.log" 2>&1
EOF
  chmod 755 "$APP/Contents/MacOS/Shift Happens"
  # The uninstaller: this script and the window, started by the same executable as the installer's (launcher.sh, which
  # removes when its name begins with Uninstall). uninstall.sh is what that executable runs in Terminal when the window
  # does not work on this Mac: Terminal opens a file, and cannot be handed --uninstall with it.
  bundle "$UNINSTALLER" "Uninstall Shift Happens" edu.mit.elkinlab.shifthappens.uninstall
  cat "$KIT/install.sh" >"$UNINSTALLER/Contents/Resources/install.sh" \
    && cat "$KIT/window.js" >"$UNINSTALLER/Contents/Resources/window.js" \
    && cat "$KIT/launcher.sh" >"$UNINSTALLER/Contents/MacOS/Uninstall Shift Happens" \
    || fail "the uninstaller could not be made in ~/Applications."
  cat >"$UNINSTALLER/Contents/Resources/uninstall.sh" <<'EOF'
#!/bin/bash
# Removes Shift Happens (install.sh --uninstall), for Terminal.
exec /bin/bash "$(dirname "$0")/install.sh" --uninstall
EOF
  chmod 755 "$UNINSTALLER/Contents/MacOS/Uninstall Shift Happens" "$UNINSTALLER/Contents/Resources/uninstall.sh"
  if command -v xattr >/dev/null 2>&1; then
    xattr -dr com.apple.quarantine "$APP" "$UNINSTALLER" "$ROOT/" >>"$LOG" 2>&1
  fi
}

if [ "$MODE" = switch ]; then
  # Switch: the staged folder becomes the program once the app has closed; the old one is put back on any failure.
  [ -d "$NEXT" ] && [ -f "$NEXT/installed.json" ] \
    || refuse "the update was not ready to install (its download had not finished), so nothing was changed." 1
  ROOT=$(cd "$NEXT" && pwd -P)
  LOG="$ROOT/install.log"
  say "Switching to Shift Happens $VERSION in $ROOT"
  step 1 "Waiting for Shift Happens to close" 0
  DEADLINE=$((SECONDS + 600))
  while { [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; } || app_running; do
    [ "$SECONDS" -lt "$DEADLINE" ] \
      || fail "Shift Happens did not close within 10 minutes, so the update was not installed. Close it and update again."
    pause 1
  done
  took
  step 2 "Switching to the new version" 0
  trap '' INT TERM                      # from here it finishes or puts the old version back, never half-way
  OLD=
  if [ -L "$PROGRAM" ]; then
    OLD=$(cd "$PROGRAM" && pwd -P)
  elif [ -e "$PROGRAM" ]; then
    rm -rf "$DATA/program.old"
    mv "$PROGRAM" "$DATA/program.old" || fail "the old version could not be moved aside, so the update was not installed. Restart the Mac and update again."
    OLD="$DATA/program.old"
  fi
  put_back() {
    rm -f "$PROGRAM"
    case $OLD in
      "$DATA/program.old") mv "$OLD" "$PROGRAM" ;;
      ?*) ln -sfn "${OLD##*/}" "$PROGRAM" ;;
    esac
    fail "$1 The version that was installed is back in place and works as before." 5
  }
  ln -sfn "${ROOT##*/}" "$PROGRAM" || put_back "the new version could not be put in place."
  run "$PROGRAM/env/bin/python" -I -c "import reactionnmr" || put_back "the new version did not start."
  make_apps
  rm -f "$NEXT"
  [ -z "$OLD" ] || [ "$OLD" = "$ROOT" ] || rm -rf "$OLD"
  took
  say "Shift Happens $VERSION is installed."
  event done
  if [ -n "$RELAUNCH" ] && [ "$(uname)" = Darwin ]; then open "$APP"; fi
  exit 0
fi

if [ "$MODE" = stage ]; then
  # Stage: a new folder beside the running program, reached through program.next. It starts from clones of the
  # running program's tools, Python, download caches and models (APFS clones take no space or time; elsewhere a copy),
  # so only what changed is downloaded; the environment is built anew.
  if [ ! -d "$NEXT" ]; then
    rm -f "$NEXT"
    STAMP=program-$(date +%Y%m%d-%H%M%S)
    mkdir -p "$DATA/$STAMP" && ln -s "$STAMP" "$NEXT" || refuse "the folder $DATA could not be written to." 1
    for item in uv micromamba python cache mamba prediction prediction-downloads predictors.sha256; do
      [ -e "$PROGRAM/$item" ] || continue
      cp -cR "$PROGRAM/$item" "$NEXT/$item" 2>/dev/null || { rm -rf "${NEXT:?}/$item"; cp -R "$PROGRAM/$item" "$NEXT/$item"; }
    done
  fi
  ROOT=$(cd "$NEXT" && pwd -P)
  rm -f "$ROOT/installed.json"
else
  # Install or repair: an update staged earlier is dropped, as this kit replaces it.
  remove "$NEXT"
  [ ! -L "$PROGRAM" ] || ROOT=$(cd "$PROGRAM" && pwd -P)
  { [ -x "$ROOT/env/bin/python" ] || [ -e "$APP" ]; } && EXISTED=1
  mkdir -p "$ROOT" || refuse "the folder $ROOT could not be made."
fi
cd "$ROOT" || refuse "the folder $ROOT could not be opened."
LOG="$ROOT/install.log"
say "Installing Shift Happens $VERSION ($MODE) from $KIT into $ROOT"
{ uname -a; sw_vers 2>/dev/null; [ "${SHIFT_HAPPENS_INSTALL_TEST:-}" = 1 ] && echo "TEST MODE: $ARCH, $UV_ASSET, $REQUIREMENTS, Python $PYTHON_VERSION${CONDA_LOCK:+, $MICROMAMBA_ASSET, $CONDA_LOCK}"; } >>"$LOG" 2>&1
TOTAL=$SECONDS
# A proxy set in System Settings (Network, Details, Proxies) for secure web pages, which curl, uv, micromamba and
# Python do not read from there themselves. An automatic proxy configuration (a PAC file) is not followed.
if [ -z "${HTTPS_PROXY:-}${https_proxy:-}" ] && command -v scutil >/dev/null 2>&1; then
  PROXY=$(scutil --proxy 2>/dev/null | awk '$1 == "HTTPSEnable" {e = $3} $1 == "HTTPSProxy" {h = $3} $1 == "HTTPSPort" {p = $3}
                                           END {if (e == 1 && h != "") print h (p != "" ? ":" p : "")}')
  if [ -n "$PROXY" ]; then
    export HTTPS_PROXY="http://$PROXY" https_proxy="http://$PROXY"
    say "Using the proxy set in System Settings, $PROXY."
  fi
fi
[ "$MODE" = stage ] || wait_for_app

# uv keeps Python, its download cache and nothing else in the program folder, and reads no user or project settings.
# Each package download is retried by uv itself before a whole step is tried again.
export UV_PYTHON_INSTALL_DIR="$ROOT/python" UV_CACHE_DIR="$ROOT/cache" UV_NO_CONFIG=1 UV_HTTP_RETRIES=5 UV_HTTP_TIMEOUT=120
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV PYTHONSTARTUP CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_PYTHON_EXE
UV="$ROOT/uv/uv"
MM="$ROOT/micromamba/micromamba"

# Step 1: the tools, uv and (Intel) micromamba, fetched at once.
NEED_UV= NEED_MM=
"$UV" --version 2>/dev/null | grep -q "^uv $UV_VERSION " || NEED_UV=1
[ "$ARCH" != x86_64 ] || [ "$("$MM" --version 2>/dev/null)" = "${MICROMAMBA_VERSION%-*}" ] || NEED_MM=1
if [ -z "$NEED_UV$NEED_MM" ]; then
  say "The installing tools are already here."
else
  step 1 "Downloading the installing tools" "$([ -n "$NEED_MM" ] && echo 37 || echo 20)"
  if [ -n "$NEED_UV" ]; then
    rm -rf "$ROOT/uv"
    fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ASSET" "$ROOT/uv.tar.gz" "$UV_SHA256" &
    PIDS="$PIDS uv:$!"
  fi
  if [ -n "$NEED_MM" ]; then
    rm -rf "$ROOT/micromamba" && mkdir -p "$ROOT/micromamba"
    fetch "https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/$MICROMAMBA_ASSET" \
      "$MM" "$MICROMAMBA_SHA256" &
    PIDS="$PIDS micromamba:$!"
  fi
  for job in $PIDS; do
    wait "${job#*:}"
    case $? in
      0) ;;
      2) fail "the downloaded ${job%%:*} differs from the expected file, so it was not used. Try again later: $AGAIN." ;;
      *) fail "${job%%:*} could not be downloaded. Check the internet connection, then $AGAIN." ;;
    esac
  done
  PIDS=
  if [ -n "$NEED_UV" ]; then
    mkdir -p "$ROOT/uv" && run tar -xzf "$ROOT/uv.tar.gz" -C "$ROOT/uv" --strip-components 1 \
      || fail "uv could not be unpacked."
    rm -f "$ROOT/uv.tar.gz"
  fi
  [ -z "$NEED_MM" ] || chmod 755 "$MM"
  took
fi

# On the first real-Mac install macOS killed the new Python the moment it started (uv issue 16726): uv edits its
# signed files in place (install_name_tool), and the kernel can keep a stale code-signature verdict for such a file.
# A second run fixed it. So the new Python must start before the install goes on; if it does not, it is signed again
# as new files moved into place (Apple's advice: replace a binary, never modify it), then installed afresh once.
# uv itself runs the Python to find it, so a killed Python is looked for in its folder too.
python_starts() {
  BASE=$("$UV" python find --no-project "$PYTHON_VERSION" 2>>"$LOG")
  if [ ! -x "$BASE" ]; then
    BASE=
    for candidate in "$ROOT/python/cpython-$PYTHON_VERSION-"*/bin/python"${PYTHON_VERSION%.*}"; do
      [ -x "$candidate" ] && BASE=$candidate
    done
  fi
  [ -n "$BASE" ] || { WHY="it was not found"; return 1; }
  run "$BASE" -I -c "import sys" && return 0
  WHY="it stopped with exit status $? (137 means macOS killed it)"
  return 1
}
# cat rather than cp: the new file carries none of the old one's extended attributes.
sign_python_again() {
  folder=${BASE%/bin/*}
  for file in "$folder/bin/python${PYTHON_VERSION%.*}" "$folder"/lib/libpython*.dylib; do
    [ -f "$file" ] && [ ! -L "$file" ] || continue
    cat "$file" >"$file.new" && chmod 755 "$file.new" && run codesign --force --sign - "$file.new" \
      && mv -f "$file.new" "$file" || { rm -f "$file.new"; say "  $file could not be signed again."; }
  done
}

PY="$ROOT/env/bin/python"
# The predictors are fetched by the environment's Python, so it must make a secure connection (on macOS, uv's Python
# trusts the certificates in /etc/ssl/cert.pem; conda-forge's Python brings its own).
secure() {
  again 3 "$1" -I -c "import urllib.request; urllib.request.urlopen('https://pypi.org/simple/', timeout=60)" \
    || fail "the new Python could not make a secure connection to the internet (its certificate check failed). If this Mac reaches the internet through a proxy or a security filter, ask whoever runs it, then $AGAIN."
}
NO_PACKAGES="the app's packages could not be installed. Check the internet connection, then $AGAIN."

if [ "$ARCH" = arm64 ]; then
  export UV_MANAGED_PYTHON=1      # only uv's own Python, never one found on the Mac
  step 2 "Installing Python $PYTHON_VERSION" 30
  again 3 "$UV" python install --no-bin "$PYTHON_VERSION" \
    || fail "Python could not be downloaded. Check the internet connection, then $AGAIN."
  for repair in sign install sign ""; do
    python_starts && break
    [ -n "$repair" ] || fail "macOS stopped the new Python each time it started. Restart the Mac, then install Shift Happens again."
    case $repair in
      sign) [ -n "$BASE" ] || continue      # nothing was found to sign
            say "  The new Python did not start: $WHY. Signing it again..."; sign_python_again ;;
      install) say "  The new Python did not start: $WHY. Installing it again..."; rm -rf "$ROOT/python"
               again 3 "$UV" python install --no-bin "$PYTHON_VERSION" \
                 || fail "Python could not be downloaded. Check the internet connection, then $AGAIN." ;;
    esac
  done
  secure "$BASE"
  took

  step 3 "Installing the app and its packages" 700
  run "$UV" venv --clear --no-project --python "$BASE" "$ROOT/env" || fail "the Python environment could not be made."
  again 3 "$UV" pip install --python "$PY" --require-hashes --only-binary :all: --compile-bytecode -r "$REQUIREMENTS" \
    || fail "$NO_PACKAGES"
else
  # micromamba keeps its package cache in the program folder and reads no user settings (.condarc); a try that stops
  # keeps the packages it finished in that cache. Its root prefix alone left the cache in ~/.mamba/pkgs (micromamba
  # 2.10 on Linux, 2026-11-30), outside the program and never removed, so the cache is named too.
  export MAMBA_ROOT_PREFIX="$ROOT/mamba" CONDA_PKGS_DIRS="$ROOT/mamba/pkgs"
  mkdir -p "$CONDA_PKGS_DIRS"
  step 2 "Installing Python and the scientific packages" 300
  rm -rf "$ROOT/env"
  again 3 "$MM" create --yes --no-rc --prefix "$ROOT/env" --file "$CONDA_LOCK" \
    || fail "Python and the scientific packages could not be installed. Check the internet connection, then $AGAIN."
  run "$MM" clean --yes --no-rc --tarballs
  # micromamba writes each file anew (never edits a signed one in place), so a failure here is not the one above.
  run "$PY" -I -c "import sys" || fail "the new Python did not start (exit status $?). Restart the Mac, then install Shift Happens again."
  secure "$PY"
  took

  step 3 "Installing the app and its other packages" 450
  again 3 "$UV" pip install --python "$PY" --require-hashes --no-deps --only-binary :all: --compile-bytecode -r "$REQUIREMENTS" \
    || fail "$NO_PACKAGES"
  run "$UV" pip install --python "$PY" --no-deps --compile-bytecode "$RAINBOW" || fail "the LC-MS reader could not be installed."
fi
run "$UV" pip install --python "$PY" --no-deps --compile-bytecode "$WHEEL" || fail "the app itself could not be installed."
# The licence texts beside the environment, where the app's About looks for them (the folder above sys.prefix).
rm -rf "$ROOT/licenses" && cp -R "$KIT/licenses" "$ROOT/licenses" || fail "the license texts could not be copied."
# The read-only token for a private repository of updates, when the kit carries one (make_kit.py
# --update-token-file), beside the environment where the app's Update button reads it, readable by this user alone. A
# public kit carries no update-token and removes any stale private token from an older 0.3.x install so public updates
# work cleanly.
if [ -f "$KIT/update-token" ]; then
  cp "$KIT/update-token" "$ROOT/update-token" && chmod 600 "$ROOT/update-token" \
    || fail "the update access file could not be copied."
else
  rm -f "$ROOT/update-token"
fi
took

# The models are fetched again only when this kit's setup scripts (which pin every file's hash) differ from those of
# the last installation; the scripts themselves reuse any file already there with the right hash.
PINS=$(cd "$KIT" && shasum -a 256 setup_csp5.py setup_nmrnet.py setup_shiftdb.py ShiftdbBridge.java)
PREDICTION="$ROOT/prediction"
if [ "$(cat "$ROOT/predictors.sha256" 2>/dev/null)" = "$PINS" ] && [ -f "$PREDICTION/csp5.json" ] \
   && [ -f "$PREDICTION/nmrnet.json" ] && [ -f "$PREDICTION/shiftdb.json" ]; then
  say "The prediction models are unchanged and were kept."
else
  rm -f "$ROOT/predictors.sha256"
  # The three run at once: they write separate files, so the downloads overlap and the step takes about as long as
  # NMRNet alone. Each writes its own log, added to install.log when it ends. One that failed is run again, up to
  # three tries, and keeps the files it finished; one that still fails is named, and the others stay.
  # With the read-only token, NMRNet's trimmed models come from the release (381 MB, not 920 MB).
  MODELS_MB=760
  step 4 "Fetching the prediction models" "$MODELS_MB"
  LEFT="csp5 nmrnet shiftdb" FINISHED= try=1 wait=$RETRY_WAIT
  while :; do
    for model in $LEFT; do
      if [ "$model" = nmrnet ] && [ -f "$ROOT/update-token" ]; then
        "$PY" -I "$KIT/setup_$model.py" --root "$PREDICTION" --token-file "$ROOT/update-token" >"$ROOT/setup_$model.log" 2>&1 &
      else
        "$PY" -I "$KIT/setup_$model.py" --root "$PREDICTION" >"$ROOT/setup_$model.log" 2>&1 &
      fi
      PIDS="$PIDS $model:$!"
    done
    # Someone watching in Terminal sees it working: every 10 s one line, rewritten in place.
    if [ -t 1 ]; then
      BEGAN=$SECONDS
      while for job in $PIDS; do kill -0 "${job#*:}" 2>/dev/null && break; done; do
        pause 10
        MB=$(du -sm "$PREDICTION" "$ROOT/prediction-downloads" 2>/dev/null | awk '{s += $1} END {print s + 0}')
        printf '\r  still working: %d min %02d s, %s MB so far   ' $(((SECONDS - BEGAN) / 60)) $(((SECONDS - BEGAN) % 60)) "$MB"
      done
      printf '\n'
    fi
    FAILED=
    for job in $PIDS; do
      model=${job%%:*}
      case $model in csp5) name=CSP5 ;; nmrnet) name=NMRNet ;; *) name=nmrshiftdb2 ;; esac
      if wait "${job#*:}"; then FINISHED="$FINISHED, $name"; say "  $name is ready."; else FAILED="$FAILED $model"; fi
      { echo "--- setup_$model.py (try $try)"; cat "$ROOT/setup_$model.log"; } >>"$LOG"
      rm -f "$ROOT/setup_$model.log"
    done
    PIDS= LEFT=$FAILED
    [ -n "$LEFT" ] && [ "$try" -lt 3 ] || break
    say "  Some models did not arrive (try $try of 3); trying again in $wait s..."
    pause "$wait"
    try=$((try + 1)) wait=$((wait * 3))
  done
  if [ -n "$LEFT" ]; then
    NAMES=$(echo "$LEFT" | sed 's/csp5/CSP5/; s/nmrnet/NMRNet/; s/shiftdb/nmrshiftdb2/; s/^ //; s/ /, /g')
    fail "the $NAMES prediction models could not be fetched${FINISHED:+ (${FINISHED#, } did finish, and are kept)}. Check the internet connection, then $AGAIN."
  fi
  took
  printf '%s\n' "$PINS" >"$ROOT/predictors.sha256"
  rm -rf "$ROOT/prediction-downloads"
fi

if [ "$MODE" = install ]; then
  step 5 "Making the app in Applications" 0
  make_apps
  took
fi
# The record the app compares with a release's needs, written last: only a complete install has it.
cp "$KIT/kit.json" "$ROOT/installed.json" || fail "the installation record could not be written."
SIZE_MB=$(du -sk "$ROOT" | awk '{print int($1 / 1024)}')
if [ "$MODE" = stage ]; then
  say "Shift Happens $VERSION is ready to switch to ($SIZE_MB MB, in $((SECONDS - TOTAL)) s)."
  event done
  exit 0
fi
say "Shift Happens $VERSION is installed ($SIZE_MB MB, in $((SECONDS - TOTAL)) s)."
say "Next time, open it from Applications in your home folder, or with Spotlight: press Command-Space and type Shift Happens."
event done
# Someone at the keyboard in Terminal gets the app at once; the window opens it itself.
if [ -z "$PROGRESS" ] && [ -t 0 ] && [ -t 1 ] && [ "$(uname)" = Darwin ]; then
  say "Opening Shift Happens now..."
  open "$APP"
fi

#!/bin/bash
# The executable of "Install Shift Happens.app" and of "Uninstall Shift Happens.app" (its own name says which). It
# runs install.sh behind its progress window (window.js; both in Contents/Resources), and in Terminal when the window
# does not get the script going on this Mac.
#
# install.sh writes {"event": "start"} to the status file as its first act, and this script, not the window, looks for
# it. Twice in December 2026 (the first time on macOS 26.6, where install.sh was checked and was not running) the
# window's process stayed up and nothing was reported; only when the person force-quit the window did the same install
# run in Terminal, where it worked. The cause is not known, so what decides this must not depend on the window: with
# nothing reported after LIMIT seconds, the window and whatever it started are stopped and the script runs in
# Terminal. It also does when the window ends in an error with nothing reported. A window that ends without an error
# has dealt with it itself (Cancel, or its own hand-over to Terminal), and Cancel in a window that is still up stops
# this script too.
LIMIT=10
R=$(cd "$(dirname "$0")/../Resources" && pwd -P)
case ${0##*/} in
  Uninstall*) MODE=uninstall IN_TERMINAL="$R/uninstall.sh" ;;
  *) MODE=install IN_TERMINAL="$R/install.sh" ;;
esac
STATUS=$(mktemp -t shifthappens) || exit 1
# Kept beside the status file, for whoever looks into a window that did not work: what osascript says, bash's own
# report of a window this script stopped (bash 3.2, which macOS has, reports a child it killed), and the note below.
exec 2>"$STATUS.window"
/usr/bin/osascript -l JavaScript "$R/window.js" "$MODE" "$R/install.sh" "$STATUS" &
WINDOW=$!
# bash takes note of a child that has ended, so from then on kill -0 fails and wait gives the child's exit code.
WAITED=0
while [ ! -s "$STATUS" ] && [ ! -e "$STATUS.cancel" ] && kill -0 "$WINDOW" 2>/dev/null && [ "$WAITED" -lt "$LIMIT" ]; do
  sleep 1
  WAITED=$((WAITED + 1))
done
if [ -s "$STATUS" ]; then                # install.sh runs under the window, which shows it from here on
  wait "$WINDOW"
  exit 0
fi
if kill -0 "$WINDOW" 2>/dev/null; then
  WHY="the window was still up"
  pkill -P "$WINDOW" 2>/dev/null        # install.sh, if the window started it and it is stuck
  kill "$WINDOW" 2>/dev/null
  sleep 1
  kill -9 "$WINDOW" 2>/dev/null
  [ ! -e "$STATUS.cancel" ] || exit 0
else
  wait "$WINDOW"
  CODE=$?
  [ "$CODE" != 0 ] || exit 0
  WHY="the window ended with exit code $CODE"
fi
echo "launcher: install.sh reported nothing in $WAITED s ($WHY); running $IN_TERMINAL in Terminal" >&2
open -a Terminal "$IN_TERMINAL"

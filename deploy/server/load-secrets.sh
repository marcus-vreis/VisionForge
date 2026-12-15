#!/bin/sh
# Puts the operator's secrets into the variables VisionForge reads, then runs
# the command it was given (ADR-253, ADR-250). POSIX sh: Docker and systemd.
#
#   load-secrets.sh visionforge gui --server ...
#
# Each variable below is read from the first of, and only when it is not
# already set:
#   1. the file named by <VARIABLE>_FILE;
#   2. $CREDENTIALS_DIRECTORY/<variable in lower case> (systemd LoadCredential=);
#   3. $VISIONFORGE_SECRETS_DIR/<variable in lower case>, by default /run/secrets
#      (Docker and Compose secrets).
# The value never goes on a command line or into a log; one trailing newline is
# dropped. The variable set and a _FILE given at once, an unreadable _FILE or an
# empty file stop the start: a secret the operator meant to give and that did
# not arrive would leave tokens in plain text or GitHub sign-in off, silently.
set -eu

secrets_dir="${VISIONFORGE_SECRETS_DIR:-/run/secrets}"

fail() {
  echo "load-secrets.sh: $*" >&2
  exit 78 # EX_CONFIG
}

load() {
  name="$1"
  lower="$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')"
  eval "current=\${$name:-}"
  eval "named=\${${name}_FILE:-}"
  unset "${name}_FILE"
  if [ -n "$named" ]; then
    [ -z "$current" ] || fail "$name and ${name}_FILE are both set; keep one"
    [ -r "$named" ] || fail "${name}_FILE names a file that cannot be read: $named"
    file="$named"
  elif [ -n "$current" ]; then
    return 0
  elif [ -n "${CREDENTIALS_DIRECTORY:-}" ] && [ -r "$CREDENTIALS_DIRECTORY/$lower" ]; then
    file="$CREDENTIALS_DIRECTORY/$lower"
  elif [ -r "$secrets_dir/$lower" ]; then
    file="$secrets_dir/$lower"
  else
    return 0
  fi
  # $(...) drops trailing newlines, the one an editor leaves at the end.
  value="$(cat "$file")"
  [ -n "$value" ] || fail "$name: $file is empty"
  export "$name=$value"
  echo "load-secrets.sh: $name read from $file" >&2
}

load VISIONFORGE_TOKEN_KEY
load VISIONFORGE_GITHUB_CLIENT_SECRET
unset value current named file

[ "$#" -gt 0 ] || fail "no command to run"
exec "$@"

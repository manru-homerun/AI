#!/bin/sh
# Model releases on the EC2 host. ai-api mounts MODEL_ROOT read-only at /app/models and loads /app/models/current.
#
#   MODEL_ROOT/releases/<name>/   one folder per model release
#   MODEL_ROOT/current            relative symlink -> releases/<name> (relative, so it also resolves in the container)
#
#   model_release.sh bootstrap <src_dir> <name>
#       Seed current from src_dir when current is missing or broken. An existing current is never touched.
#   model_release.sh deploy <tarball> <name> <expected_model_version>
#       Unpack the tarball as releases/<name>, point current at it, restart ai-api, and wait until /health
#       reports expected_model_version. On failure current goes back to the previous release, ai-api is
#       restarted on it, and the command exits 1. A tarball with missing files is refused before anything changes.
set -eu

MODEL_ROOT="${MODEL_ROOT:-/opt/travel-ai/models}"
API_CONTAINER="${API_CONTAINER:-travel-ai-api}"
NGINX_CONTAINER="${NGINX_CONTAINER:-travel-ai-nginx}"
HEALTH_TIMEOUT_SECONDS="${HEALTH_TIMEOUT_SECONDS:-90}"
REQUIRED_FILES="model.onnx content_id_vocab.json train_config.json model_known_pois.json feature_encoder.pkl poi_master.csv model_version.json"

log() {
  echo "[model_release] $*"
}

check_name() {
  case "$1" in
    "" | *[!A-Za-z0-9._-]* | .*) log "invalid release name: '$1'"; return 1 ;;
  esac
}

check_release_dir() {
  for file in $REQUIRED_FILES; do
    if [ ! -s "$1/$file" ]; then
      log "missing or empty $file in $1"
      return 1
    fi
  done
}

# Replace current in one rename, so it never points nowhere. $1 is relative to MODEL_ROOT (releases/<name>).
point_current() {
  ln -sfn "$1" "$MODEL_ROOT/current.tmp"
  mv -Tf "$MODEL_ROOT/current.tmp" "$MODEL_ROOT/current"
  log "current -> $1"
}

model_version_of() {
  sed -n 's/.*"model_version": *"\([^"]*\)".*/\1/p' "$1/model_version.json" | head -n 1
}

# ai-api resolves /app/models/current when it starts, so a restart is what switches models.
restart_and_wait() {
  expected="$1"
  docker restart "$API_CONTAINER" >/dev/null || return 1
  waited=0
  body=""
  while [ "$waited" -lt "$HEALTH_TIMEOUT_SECONDS" ]; do
    body="$(docker exec "$API_CONTAINER" curl -sS --max-time 3 http://127.0.0.1:8000/health 2>/dev/null || true)"
    case "$body" in
      *'"status":"ok"'*'"model_version":"'"$expected"'"'*)
        log "ai-api healthy with $expected after ${waited}s"
        return 0
        ;;
      *'"status":"'*)
        # The app answers only after its runtime has loaded, so any other answer is final.
        log "ai-api is up but not serving $expected: $body"
        return 1
        ;;
    esac
    sleep 2
    waited=$((waited + 2))
  done
  log "ai-api did not answer /health within ${HEALTH_TIMEOUT_SECONDS}s"
  return 1
}

# Re-resolve the upstream in case ai-api came back with a new address. Graceful: open connections are kept.
reload_nginx() {
  if docker exec "$NGINX_CONTAINER" nginx -s reload >/dev/null 2>&1; then
    log "nginx reloaded"
  else
    log "warning: nginx reload failed (is $NGINX_CONTAINER running?)"
  fi
}

bootstrap() {
  src_dir="$1"
  name="$2"
  check_name "$name"
  # -e follows the link: true only when current resolves to an existing folder.
  if [ -e "$MODEL_ROOT/current" ]; then
    log "current already set ($(readlink "$MODEL_ROOT/current")); leaving it"
    return 0
  fi
  check_release_dir "$src_dir"
  mkdir -p "$MODEL_ROOT/releases"
  if [ ! -d "$MODEL_ROOT/releases/$name" ]; then
    rm -rf "$MODEL_ROOT/releases/$name.tmp"
    cp -R "$src_dir" "$MODEL_ROOT/releases/$name.tmp"
    mv "$MODEL_ROOT/releases/$name.tmp" "$MODEL_ROOT/releases/$name"
  fi
  check_release_dir "$MODEL_ROOT/releases/$name"
  point_current "releases/$name"
}

deploy() {
  tarball="$1"
  name="$2"
  expected="$3"
  check_name "$name"
  releases="$MODEL_ROOT/releases"
  previous="$(readlink "$MODEL_ROOT/current" 2>/dev/null || true)"

  # Release names carry the registry version, so an existing folder already holds this model.
  if [ ! -d "$releases/$name" ]; then
    mkdir -p "$releases"
    rm -rf "$releases/$name.tmp"
    mkdir "$releases/$name.tmp"
    if ! tar -xzf "$tarball" -C "$releases/$name.tmp" || ! check_release_dir "$releases/$name.tmp"; then
      rm -rf "$releases/$name.tmp"
      log "refused $tarball; current is unchanged"
      return 1
    fi
    mv "$releases/$name.tmp" "$releases/$name"
  fi
  check_release_dir "$releases/$name"
  actual="$(model_version_of "$releases/$name")"
  if [ "$actual" != "$expected" ]; then
    log "releases/$name holds model_version '$actual', expected '$expected'; current is unchanged"
    return 1
  fi

  point_current "releases/$name"
  if restart_and_wait "$expected"; then
    reload_nginx
    log "deployed $name (previous: ${previous:-none})"
    return 0
  fi

  if [ -z "$previous" ] || [ ! -d "$MODEL_ROOT/$previous" ]; then
    log "no previous release to roll back to"
    return 1
  fi
  log "rolling back to $previous"
  point_current "$previous"
  if restart_and_wait "$(model_version_of "$MODEL_ROOT/$previous")"; then
    reload_nginx
    log "rolled back to $previous"
  else
    log "ROLLBACK FAILED: ai-api is not healthy on $previous either"
  fi
  return 1
}

command="${1:-}"
case "$command" in
  bootstrap)
    [ "$#" -eq 3 ] || { echo "usage: $0 bootstrap <src_dir> <name>" >&2; exit 2; }
    bootstrap "$2" "$3"
    ;;
  deploy)
    [ "$#" -eq 4 ] || { echo "usage: $0 deploy <tarball> <name> <expected_model_version>" >&2; exit 2; }
    deploy "$2" "$3" "$4"
    ;;
  *)
    echo "usage: $0 bootstrap <src_dir> <name> | deploy <tarball> <name> <expected_model_version>" >&2
    exit 2
    ;;
esac

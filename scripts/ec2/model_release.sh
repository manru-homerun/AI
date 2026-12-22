#!/bin/sh
# Model releases on the EC2 host. ai-api mounts MODEL_ROOT read-only at /app/models and loads /app/models/current.
#
#   MODEL_ROOT/releases/<name>/   one folder per model release
#   MODEL_ROOT/current            relative symlink -> releases/<name> (relative, so it also resolves in the container)
#
#   model_release.sh bootstrap <src_dir> <name>
#       Seed current from src_dir when current is missing or broken. An existing current is never touched.
set -eu

MODEL_ROOT="${MODEL_ROOT:-/opt/travel-ai/models}"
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

# Replace current in one rename, so it never points nowhere.
point_current() {
  ln -sfn "releases/$1" "$MODEL_ROOT/current.tmp"
  mv -Tf "$MODEL_ROOT/current.tmp" "$MODEL_ROOT/current"
  log "current -> releases/$1"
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
  point_current "$name"
}

command="${1:-}"
case "$command" in
  bootstrap)
    [ "$#" -eq 3 ] || { echo "usage: $0 bootstrap <src_dir> <name>" >&2; exit 2; }
    bootstrap "$2" "$3"
    ;;
  *)
    echo "usage: $0 bootstrap <src_dir> <name>" >&2
    exit 2
    ;;
esac

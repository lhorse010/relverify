#!/usr/bin/env bash
set -euo pipefail

TARGET_MODEL_PATH="${1:-${GUARDIAN_MODEL_PATH:-/mnt/ssd/user/models/guardian-thinking}}"
SOURCE_MODEL_PATH="${2:-${INTERNVL_REMOTE_CODE_SOURCE:-}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDORED_CODE_DIR="$SCRIPT_DIR/InternVL/internvl_chat/internvl/model/internvl_chat"
VENDORED_CONVERSATION="$SCRIPT_DIR/InternVL/internvl_chat/internvl/conversation.py"

if [[ ! -d "$TARGET_MODEL_PATH" ]]; then
  echo "[error] target model directory does not exist: $TARGET_MODEL_PATH" >&2
  exit 1
fi

copy_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -f "$src" ]]; then
    cp -f "$src" "$dst"
    echo "[copy] $src -> $dst"
    return 0
  fi
  return 1
}

copy_required() {
  local name="$1"
  if [[ -n "$SOURCE_MODEL_PATH" ]] && copy_if_exists "$SOURCE_MODEL_PATH/$name" "$TARGET_MODEL_PATH/$name"; then
    return
  fi
  if copy_if_exists "$VENDORED_CODE_DIR/$name" "$TARGET_MODEL_PATH/$name"; then
    return
  fi
  echo "[error] cannot find required remote-code file: $name" >&2
  exit 2
}

copy_required "configuration_internvl_chat.py"
copy_required "modeling_internvl_chat.py"
copy_required "configuration_intern_vit.py"
copy_required "modeling_intern_vit.py"

if [[ -n "$SOURCE_MODEL_PATH" ]] && copy_if_exists "$SOURCE_MODEL_PATH/conversation.py" "$TARGET_MODEL_PATH/conversation.py"; then
  :
elif copy_if_exists "$VENDORED_CONVERSATION" "$TARGET_MODEL_PATH/conversation.py"; then
  :
else
  echo "[error] cannot find required remote-code file: conversation.py" >&2
  exit 2
fi

if [[ -n "$SOURCE_MODEL_PATH" ]]; then
  copy_if_exists "$SOURCE_MODEL_PATH/preprocessor_config.json" "$TARGET_MODEL_PATH/preprocessor_config.json" || true
fi

echo "[done] Guardian checkpoint remote-code files repaired: $TARGET_MODEL_PATH"

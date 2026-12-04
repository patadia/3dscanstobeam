#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <input.pts>" >&2
  exit 1
fi

INPUT_PTS="$1"
CloudCompare -SILENT -O "$INPUT_PTS" -C_EXPORT_FMT E57 -SAVE_CLOUDS

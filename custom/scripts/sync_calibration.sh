#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO_CAL_DIR="$REPO_ROOT/custom/config/motor_calibration"
LEROBOT_CAL_DIR="${HF_LEROBOT_CALIBRATION:-$HOME/.cache/huggingface/lerobot/calibration}"

mkdir -p "$REPO_CAL_DIR" "$LEROBOT_CAL_DIR"

case "${1:-}" in
  export)
    # Copy local LeRobot follower calibration JSONs -> repo (run this when YOU recalibrate)
    if ! find "$LEROBOT_CAL_DIR" -type f -name "*.json" | grep -q .; then
      echo "ERROR: No calibration JSONs found in $LEROBOT_CAL_DIR"
      exit 1
    fi
    rsync -av --include="*/" --include="*.json" --exclude="*" "$LEROBOT_CAL_DIR/" "$REPO_CAL_DIR/"
    echo "Exported local LeRobot motor calibrations -> $REPO_CAL_DIR"
    ;;

  install)
    # Copy repo calibration JSONs -> local LeRobot cache (teammates run this after git pull)
    if ! find "$REPO_CAL_DIR" -type f -name "*.json" | grep -q .; then
      echo "ERROR: No calibration JSONs found in $REPO_CAL_DIR"
      exit 1
    fi
    # Back up existing local calibration before overwriting
    if find "$LEROBOT_CAL_DIR" -type f -name "*.json" | grep -q .; then
      BACKUP_DIR="${LEROBOT_CAL_DIR}_backup_$(date +%Y%m%d_%H%M%S)"
      cp -r "$LEROBOT_CAL_DIR" "$BACKUP_DIR"
      echo "Backed up previous local calibration -> $BACKUP_DIR"
    fi
    rsync -av --include="*/" --include="*.json" --exclude="*" "$REPO_CAL_DIR/" "$LEROBOT_CAL_DIR/"
    echo "Installed team motor calibrations -> $LEROBOT_CAL_DIR"
    ;;

  *)
    echo "Usage: $0 {export|install}"
    echo "  export   Copy YOUR local LeRobot motor calibration into custom/config/motor_calibration/"
    echo "  install  Install repo motor calibration into YOUR local LeRobot cache (~/.cache/...)"
    exit 1
    ;;
esac

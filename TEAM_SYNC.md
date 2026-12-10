# Team Config & Motor Calibration Sync Guide

Shared repo: [https://github.com/shahriitkgp-venus/homi-chess-autonomy](https://github.com/shahriitkgp-venus/homi-chess-autonomy) (branch: main)

## 1. Pull Latest Configs & Install Follower Motor Limits (Teammates)

Run this after cloning or whenever Tanush updates motor/board calibrations:

    cd ~/SO101Chess
    git pull origin main
    ./custom/scripts/sync_calibration.sh install

What this updates:
- Follower Motor Limits (~/.cache/huggingface/lerobot/calibration/...): installs verified range_min, range_max, and homing_offset values (0-4095 ticks) so no joint exceeds its mechanical stop. Automatically backs up your previous calibration with a timestamp.
- Vision & Board Configs (custom/config/, via git pull): camera.yaml, board.yaml, poses.yaml, hand_eye.json, board_poses.json, empty_board_baseline.json + empty_board_baseline.npz (the 3d_column classifier needs both). Runtime output (custom/vision/output/, events.jsonl) is git-ignored and not shared.

## 2. Local Machine Setup (Do Not Commit .env)

Create your machine-specific custom/config/.env (ignored by Git):

    export SO101_FOLLOWER_PORT="/dev/ttyACM0"
    export SO101_CAMERA_INDEX="0"

## 3. Pushing Updated Calibrations to the Team (Maintainer)

    cd ~/SO101Chess
    ./custom/scripts/sync_calibration.sh export
    git add custom/config/
    git commit -m "chore(config): update follower motor limits and board configs"
    git push team HEAD:main

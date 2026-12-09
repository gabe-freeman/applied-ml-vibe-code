#!/usr/bin/env bash
# Downloads the RecoFit dataset into data/ (1.56 GB). Safe to re-run: skips it if it exists.
# RecoFit / Microsoft "Exercise Recognition from Wearable Sensors" (Morris et al., CHI 2014):
# 94 people, one arm-worn sensor (accelerometer + gyroscope), 50 Hz.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
if [ ! -f data/recofit_singleonly.mat ]; then
  curl -L --fail \
    "https://media.githubusercontent.com/media/microsoft/Exercise-Recognition-from-Wearable-Sensors/main/exercise_data.50.0000_singleonly.mat" \
    -o data/recofit_singleonly.mat
fi
ls -lh data

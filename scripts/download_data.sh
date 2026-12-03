#!/usr/bin/env bash
# Reproducible data acquisition for the exercise-recognition project.
# Both sources are public; neither requires scraping.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

# 1) Physical Therapy Exercises (~47 MB zip -> 124 MB) — 5 subjects, 8 exercises, 25 Hz.
#    Kaggle CLI must be authenticated (~/.kaggle/access_token).
if [ ! -d data/ptx ]; then
  .venv/bin/kaggle datasets download -d rabieelkharoua/physical-therapy-exercises-dataset \
      -p data --unzip
  mv data/s1 data/s2 data/s3 data/s4 data/s5 data/Description.pdf data/ptx/ 2>/dev/null || true
fi

# 2) RecoFit / Microsoft Exercise Recognition (1.56 GB, Git LFS) — 94 subjects, 50 Hz.
#    Pinned to the archived repo's main branch, which is read-only and will not move.
if [ ! -f data/recofit_singleonly.mat ]; then
  curl -L --fail \
    "https://media.githubusercontent.com/media/microsoft/Exercise-Recognition-from-Wearable-Sensors/main/exercise_data.50.0000_singleonly.mat" \
    -o data/recofit_singleonly.mat
fi

echo "done:"
ls -la data

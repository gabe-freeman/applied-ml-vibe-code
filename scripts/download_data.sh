#!/usr/bin/env bash
# Downloads both public datasets into data/ (about 1.7 GB). Safe to re-run: skips what exists.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

# 1) Physical Therapy Exercises (47 MB zip -> data/ptx/s1..s5) - 5 subjects, 8 exercises, 25 Hz.
#    Needs the Kaggle CLI with credentials in ~/.kaggle/.
if [ ! -d data/ptx/s1 ]; then
  mkdir -p data/ptx
  .venv/bin/kaggle datasets download -d rabieelkharoua/physical-therapy-exercises-dataset -p data/ptx
  unzip -q -o data/ptx/physical-therapy-exercises-dataset.zip -d data/ptx
  rm data/ptx/physical-therapy-exercises-dataset.zip
fi

# 2) RecoFit / Microsoft Exercise Recognition (1.56 GB, Git LFS) - 94 subjects, 50 Hz.
if [ ! -f data/recofit_singleonly.mat ]; then
  curl -L --fail \
    "https://media.githubusercontent.com/media/microsoft/Exercise-Recognition-from-Wearable-Sensors/main/exercise_data.50.0000_singleonly.mat" \
    -o data/recofit_singleonly.mat
fi

ls data data/ptx

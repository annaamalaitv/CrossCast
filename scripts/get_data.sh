#!/usr/bin/env bash
# Downloads the PIE and JAAD annotations (GitHub, MIT licence) and builds their databases.
# Video clips are only needed for the demo: JAAD_clips.zip from
# http://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip  ->  unzip into data/JAAD_clips/
set -e
cd "$(dirname "$0")/../data"
[ -d PIE ] || git clone --depth 1 https://github.com/aras62/PIE.git
[ -d JAAD ] || git clone --depth 1 https://github.com/ykotseruba/JAAD.git
(cd PIE/annotations && for z in *.zip; do unzip -q -o "$z"; done)
python - <<'P'
import sys
sys.path[:0] = ["PIE/utilities", "JAAD"]
from pie_data import PIE; from jaad_data import JAAD
PIE(data_path="PIE/annotations").generate_database()
JAAD(data_path="JAAD").generate_database()
P

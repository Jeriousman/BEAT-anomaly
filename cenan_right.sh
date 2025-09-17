#!/bin/bash
source /home/sdt/workspace/mlmv/anomaly/hojun_venv/bin/activate
python /home/sdt/workspace/mlmv/anomaly/cenan_right/ptz_capture_cam12.py --cam_num 2 #2: right
cd /home/sdt/workspace/mlmv/anomaly/cenan_right
python run.py -c configs/vitad/vitad_visa.py -m infer
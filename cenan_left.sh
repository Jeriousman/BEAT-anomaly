#!/bin/bash
source /home/sdt/workspace/mlmv/anomaly/hojun_venv/bin/activate
python /home/sdt/workspace/mlmv/anomaly/cenan_left/ptz_capture_cam12.py --cam_num 1
cd /home/sdt/workspace/mlmv/anomaly/cenan_left
python run.py -c configs/vitad/vitad_visa.py -m infer

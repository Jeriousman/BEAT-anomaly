



#!/usr/bin/env python3
import os
import shutil
import datetime
from pathlib import Path
import traceback



def cleanup_old_folders(parent_dir):
    """보관 기간이 지난 폴더 삭제"""
    # two_weeks_ago_date  = datetime.datetime.now() + datetime.timedelta(days=1) 
    two_weeks_ago_date  = datetime.datetime.now() - datetime.timedelta(days=14) 
    two_weeks_ago_date_str = two_weeks_ago_date.strftime("%Y-%m-%d")      
    # two_weeks_ago_date_str = two_weeks_ago_date.strftime("%Y-%m-%d_%H-%M-%S")      
                                                            
    parent_dir = parent_dir 
    two_weeks_ago_date_dir_path = os.path.join(parent_dir,two_weeks_ago_date_str)

    if not os.path.exists(two_weeks_ago_date_dir_path):
        print(f"the folder does not exist")
        return

    # 디렉토리인지 확인
    if os.path.isdir(two_weeks_ago_date_dir_path):
        try:
            shutil.rmtree(two_weeks_ago_date_dir_path)
            print(f"{two_weeks_ago_date_dir_path} folder is deleted")
            # print(f"[삭제] 오래된 폴더 삭제됨 ({diff.days}일 경과): {entry}")
            
        except Exception as e:
            traceback.print_exc()
            
                



def create_todays_folder(parent_dir):
    """오늘 날짜의 폴더를 생성하고 경로를 반환"""
    tmr= datetime.datetime.now()
    tmr_str = tmr.strftime("%Y-%m-%d")
    # tmr_str = tmr.strftime("%Y-%m-%d_%H-%M-%S")
    target_dir = os.path.join(parent_dir, tmr_str)
    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)
        print(f"tomorrow folder created: {target_dir}")
    else:
        print(f"Tomorrow folder already exists: {target_dir}")
    
    return target_dir



parent_dir = "/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result_copy"

def create_delete_folders(parent_dir):
    for i, (dirpath, dirnames, filenames) in enumerate(os.walk(parent_dir)):
        if i > 0:
            break   
        for dirname in dirnames:
            # print(dirname)
            # print(dirpath)
            parent_dir = os.path.join(dirpath, dirname)
            anomaly_path = os.path.join(parent_dir, "anomaly")
            normal_path = os.path.join(parent_dir, "normal")

            cleanup_old_folders(anomaly_path)
            cleanup_old_folders(normal_path)
            
            today_anomaly_folder = create_todays_folder(anomaly_path)
            today_normal_folder = create_todays_folder(normal_path)



create_delete_folders(parent_dir)


# cleanup_old_folders(parent_dir)
# today_folder = create_todays_folder(parent_dir)
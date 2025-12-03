import os
import time
from datetime import datetime
import shutil
## 삭제할 폴더 경로 
import traceback



def delete_all_files_keep_dirs(root_dir):
    deleted_count = 0

    for root, dirs, files in os.walk(root_dir, topdown=True):

        for file_name in files:
            file_path = os.path.join(root, file_name)
            print(file_path)
            try:
                # 파일 삭제 (디렉토리 삭제 X)
                os.remove(file_path)
                deleted_count += 1
                
            except OSError as e:
                traceback.print_exc()
                
    print(f"Total {deleted_count} images deleted.")



root_dir="/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result"
delete_all_files_keep_dirs(root_dir)






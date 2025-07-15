import os
import shutil
import argparse

# 🔹 명령줄 인자 처리
parser = argparse.ArgumentParser(description="이미지의 sharpness, brightness, noise을 분석하여 CSV 저장")
parser.add_argument("--input_folder", type=str, help="원본 이미지 폴더 경로")
args = parser.parse_args()

# INPUT
input_folder = args.input_folder
anno_csv = f"{input_folder}_image_anno.csv"
one_cls_csv = f"{input_folder}_1cls.csv"
normal_folder = f"{input_folder}_filtered_aug_matched"
anomaly_folder = f"{input_folder}_filtered_aug_matched_anomalies_strong"
anomaly_mask_folder = f"{input_folder}_filtered_aug_matched_anomalies_strong_mask"

# 🔹 폴더가 없으면 처리
if not os.path.exists(normal_folder):
    normal_folder = f"{input_folder}_filtered_aug"
if not os.path.exists(anomaly_folder):
    anomaly_folder = f"{input_folder}_filtered_aug_anomalies_strong"
if not os.path.exists(anomaly_mask_folder):
    anomaly_mask_folder = f"{input_folder}_filtered_aug_anomalies_strong_mask"

# 새로운 폴더 구조 정의
base_dir = f"../ader/data/visa_{input_folder}"
candle_dir = os.path.join(base_dir, "candle")
data_dir = os.path.join(candle_dir, "Data")
images_dir = os.path.join(data_dir, "Images")
masks_dir = os.path.join(data_dir, "Masks")
split_csv_dir = os.path.join(base_dir, "split_csv")

# 새 폴더 생성
os.makedirs(images_dir, exist_ok=True)
os.makedirs(masks_dir, exist_ok=True)
os.makedirs(split_csv_dir, exist_ok=True)

# 파일 및 폴더 복사
def copy_and_rename(src, dst):
    if os.path.exists(src):
        shutil.copy2(src, dst)
        print(f"Copied: {src} -> {dst}")

def copy_folder(src, dst):
    if os.path.exists(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print(f"Copied Folder: {src} -> {dst}")

# 폴더 복사 및 이름 변경
copy_folder(anomaly_folder, os.path.join(images_dir, "Anomaly"))
copy_folder(normal_folder, os.path.join(images_dir, "Normal"))
copy_folder(anomaly_mask_folder, os.path.join(masks_dir, "Anomaly"))

# 파일 복사 및 이름 변경
copy_and_rename(anno_csv, os.path.join(candle_dir, "image_anno.csv"))
copy_and_rename(one_cls_csv, os.path.join(split_csv_dir, "1cls.csv"))

print("복사 완료.")
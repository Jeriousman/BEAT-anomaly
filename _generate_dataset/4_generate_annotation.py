import os
import pandas as pd
import argparse

# 🔹 명령줄 인자 처리
parser = argparse.ArgumentParser(description="이미지의 sharpness, brightness, noise을 분석하여 CSV 저장")
parser.add_argument("--input_folder", type=str, help="원본 이미지 폴더 경로")
args = parser.parse_args()

# INPUT
input_folder = args.input_folder
csv_file = f"{input_folder}_image_anno.csv"
normal_folder = f"{input_folder}_filtered_aug"
anomaly_folder = f"{input_folder}_filtered_aug_anomalies_strong"
anomaly_mask_folder = f"{input_folder}_filtered_aug_nomalies_strong_mask"

# 🔹 폴더가 없으면 처리
if not os.path.exists(normal_folder):
    normal_folder = f"{input_folder}_filtered"
if not os.path.exists(anomaly_folder):
    anomaly_folder = f"{input_folder}_filtered_aug_anomalies_strong"
if not os.path.exists(anomaly_mask_folder):
    anomaly_mask_folder = f"{input_folder}_filtered_aug_anomalies_strong_mask"

# b, c 폴더의 모든 이미지 파일 처리
b_files = sorted(os.listdir(anomaly_folder))
c_files = sorted(os.listdir(anomaly_mask_folder))

if b_files and c_files:

    # 데이터 리스트
    data = []

    # a 폴더의 모든 이미지 파일 처리
    for filename in os.listdir(normal_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = f"candle/Data/Images/Normal/{filename}"
            data.append([image_path, "normal", ""])

    for b_filename, c_filename in zip(b_files, c_files):
        if b_filename.lower().endswith(('.png', '.jpg', '.jpeg')) and c_filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = f"candle/Data/Images/Anomaly/{b_filename}"
            mask_path = f"candle/Data/Masks/Anomaly/{c_filename}"
            data.append([image_path, "chunk of wax missing", mask_path])

    # 데이터프레임 생성 및 CSV 파일 저장
    df = pd.DataFrame(data, columns=["image", "label", "mask"])
    df = df.sort_values(by=["label", "image"], ascending=[False, True])

    # CSV 파일 저장
    df.to_csv(csv_file, index=False)

    print(f"CSV 파일이 생성되었습니다: {csv_file}")
else:
    print(f"📂 '폴더에 데이터를 넣어주세요.")
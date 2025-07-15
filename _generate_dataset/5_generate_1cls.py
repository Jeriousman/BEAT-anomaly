import os
import pandas as pd
import argparse

# 🔹 명령줄 인자 처리
parser = argparse.ArgumentParser(description="이미지의 sharpness, brightness, noise을 분석하여 CSV 저장")
parser.add_argument("--input_folder", type=str, help="원본 이미지 폴더 경로")
args = parser.parse_args()

# INPUT
input_folder = args.input_folder
csv_file = f"{input_folder}_1cls.csv"
normal_folder = f"{input_folder}_filtered_aug"
anomaly_folder = f"{input_folder}_filtered_aug_anomalies_strong"
anomaly_mask_folder = f"{input_folder}_filtered_aug_anomalies_strong_mask"

# 🔹 폴더가 없으면 처리
if not os.path.exists(normal_folder):
    normal_folder = f"{input_folder}_filtered"
if not os.path.exists(anomaly_folder):
    anomaly_folder = f"{input_folder}_filtered_aug_anomalies_strong"
if not os.path.exists(anomaly_mask_folder):
    anomaly_mask_folder = f"{input_folder}_filtered_aug_anomalies_strong_mask"

# 기존 CSV 파일이 있으면 삭제
if os.path.exists(csv_file):
    os.remove(csv_file)

# 데이터 리스트 초기화
data = []

# a 폴더 이미지 파일 읽기
for filename in sorted(os.listdir(normal_folder)):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = f"candle/Data/Images/Normal/{filename}"
        data.append(["candle", "-", "normal", image_path, ""])

# b, c 폴더 이미지 파일 읽기
b_files = sorted(os.listdir(anomaly_folder))
c_files = sorted(os.listdir(anomaly_mask_folder))

for b_filename, c_filename in zip(b_files, c_files):
    if b_filename.lower().endswith(('.png', '.jpg', '.jpeg')) and c_filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = f"candle/Data/Images/Anomaly/{b_filename}"
        mask_path = f"candle/Data/Masks/Anomaly/{c_filename}"
        data.append(["candle", "-", "anomaly", image_path, mask_path])

# 데이터프레임 생성
df = pd.DataFrame(data, columns=["object", "split", "label", "image", "mask"])

# 정렬: label 내림차순, image 오름차순
df = df.sort_values(by=["label", "image"], ascending=[False, True]).reset_index(drop=True)

# split 컬럼 값 설정 (앞 80%는 train, 나머지는 test)
split_index = int(len(df) * 0.95)
df.loc[:split_index, "split"] = "train"
df.loc[split_index:, "split"] = "test"

# CSV 파일 저장
df.to_csv(csv_file, index=False)

print(f"CSV 파일 생성 완료: {csv_file}")


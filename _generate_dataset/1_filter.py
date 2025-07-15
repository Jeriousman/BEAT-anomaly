import cv2
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import shutil
import argparse

# 🔹 명령줄 인자 처리
parser = argparse.ArgumentParser(description="이미지의 sharpness, brightness, noise을 분석하여 CSV 저장")
parser.add_argument("--input_folder", type=str, help="원본 이미지 폴더 경로")
parser.add_argument("--filter_strictness", type=float, default=1.0, help="이상치 필터 엄격도 (기본: 1.5, 더 엄격: 1.0, 덜 엄격: 2.0)")
args = parser.parse_args()

# INPUT
input_folder = args.input_folder
filter_strictness = args.filter_strictness

# 🔹 저장할 CSV 파일명
csv_output = f"{input_folder}_sbn.csv"

# 🔹 폴더 내 모든 이미지 가져오기
image_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
total_images = len(image_files)

# 결과 저장을 위한 리스트
image_data = []

print(f"\n📌 총 {total_images} 개의 이미지 처리 시작...\n")

# 🔄 tqdm을 사용한 진행 바 출력
for filename in tqdm(image_files, desc="이미지 분석 진행", unit="img"):
    input_path = os.path.join(input_folder, filename)

    # 이미지 읽기
    image = cv2.imread(input_path)
    if image is None:
        continue  # 이미지 로드 실패 시 무시
    
    # 그레이스케일 변환
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Sharpness(선명도) 측정
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Brightness(밝기) 측정
    brightness = np.mean(gray)

    # Noise 측정
    noise = np.var(gray)

    # 결과 리스트에 추가
    image_data.append([filename, sharpness, brightness, noise])

# 🔹 DataFrame 생성 및 CSV 저장
df = pd.DataFrame(image_data, columns=["Filename", "Sharpness", "Brightness", "Noise"])
df.to_csv(csv_output, index=False)

print(f"\n📌 이미지 정보 CSV 저장 완료! ✅ (파일명: {csv_output})")
print(f"   🔹 총 이미지 개수: {total_images} 개")

# 🔹 IQR 기법을 사용하여 이상치 탐지
def detect_outliers(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - filter_strictness * IQR
    upper_bound = Q3 + filter_strictness * IQR
    return data[(data[column] < lower_bound) | (data[column] > upper_bound)]

# 🔹 이상치 탐지 실행
sharpness_outliers = detect_outliers(df, "Sharpness")
brightness_outliers = detect_outliers(df, "Brightness")
noise_outliers = detect_outliers(df, "Noise")

# 🔹 이상치 개수 출력 및 저장
if not sharpness_outliers.empty:
    sharpness_outliers.to_csv(f"{input_folder}_sharpness_outliers.csv", index=False)
    print("📂 Sharpness 이상치 저장 완료")

if not brightness_outliers.empty:
    brightness_outliers.to_csv(f"{input_folder}_brightness_outliers.csv", index=False)
    print("📂 Brightness 이상치 저장 완료")

if not noise_outliers.empty:
    noise_outliers.to_csv(f"{input_folder}_noise_outliers.csv", index=False)
    print("📂 Noise 이상치 저장 완료")

# 🔹 정상/이상 데이터 분류 폴더 설정
filtered_folder = f"{input_folder}_filtered"
outlier_folder = f"{input_folder}_outlier"

# 🔹 기존 폴더 삭제 후 새로 생성
for folder in [filtered_folder, outlier_folder]:
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder, exist_ok=True)

def load_outliers(file_path):
    return pd.read_csv(file_path)["Filename"].tolist() if os.path.exists(file_path) else []

# 🔹 이상치 파일 불러오기
sharpness_outliers = load_outliers(f"{input_folder}_sharpness_outliers.csv")
brightness_outliers = load_outliers(f"{input_folder}_brightness_outliers.csv")
noise_outliers = load_outliers(f"{input_folder}_noise_outliers.csv")

all_outliers = set(sharpness_outliers + brightness_outliers + noise_outliers)

# 🔹 이미지 분류 진행
filtered_count = 0
for filename in tqdm(image_files, desc="이미지 분류 진행", unit="img"):
    input_path = os.path.join(input_folder, filename)
    image = cv2.imread(input_path)

    if image is None:
        continue

    if filename in all_outliers:
        outlier_label = []
        if filename in sharpness_outliers:
            outlier_label.append("sharpness_outlier")
        if filename in brightness_outliers:
            outlier_label.append("brightness_outlier")
        if filename in noise_outliers:
            outlier_label.append("noise_outlier")

        new_filename = f"{os.path.splitext(filename)[0]}_{'_'.join(outlier_label)}{os.path.splitext(filename)[1]}"
        output_path = os.path.join(outlier_folder, new_filename)
    else:
        new_filename = f"{filtered_count:05d}{os.path.splitext(filename)[1]}"
        output_path = os.path.join(filtered_folder, new_filename)
        filtered_count += 1

    cv2.imwrite(output_path, image)

# ✅ 최종 결과 출력
print(f"\n📌 이미지 분류 완료! ✅")
print(f"   🔹 총 이미지 개수: {total_images} 개")
print(f"   ✅ 정상 데이터 개수: {filtered_count} 개 (폴더: {filtered_folder})")
print(f"   ❌ 이상 데이터 개수: {len(all_outliers)} 개 (폴더: {outlier_folder})")
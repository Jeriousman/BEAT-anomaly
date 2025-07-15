'''특정 폴더의 첫 몇개의 이미지만 N배 증강'''

import cv2
import os
import shutil
import albumentations as A
from tqdm import tqdm
import argparse

# 🔹 명령줄 인자 처리
parser = argparse.ArgumentParser(description="이미지의 sharpness, brightness, noise을 분석하여 CSV 저장")
parser.add_argument("--input_folder", type=str, help="원본 이미지 폴더 경로")
parser.add_argument("--aug", type=int, help="각 증강 기법을 몇 번 적용할지") # 예. 3
# parser.add_argument("--p", type=float, help="각 증강 기법이 적용될 확률") # 예. 0.7
args = parser.parse_args()

# INPUT
input_folder = f"{args.input_folder}_filtered"
output_folder = f"{input_folder}_aug"  # 증강된 이미지 저장 폴더
num_augmentations = args.aug  # 각 증강 기법을 몇 번 적용할지
p_value = 1  # 각 증강 기법이 적용될 확률

# 출력 디렉토리 생성
if os.path.exists(output_folder):
    shutil.rmtree(output_folder)  # 폴더 삭제
    print(f"기존 '{output_folder}' 폴더 삭제 완료")
os.makedirs(output_folder, exist_ok=True)
print(f"'{output_folder}' 폴더 생성 완료")

# 📌 적용할 증강 기법 리스트 (각 변환을 N번씩 실행)
transformations = [
    # ("blur", A.GaussianBlur(blur_limit=(3, 5), p=p_value)),  # 블러 (Gaussian Blur)
    # ("noise", A.GaussNoise(var_limit=(10, 20), p=p_value)),  # 노이즈 추가 (Gaussian Noise)
    # ("speckle_noise", A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=p_value)),  # 프린트 노이즈 반영
    ("brightness", A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.1, p=p_value)),  # 밝기 & 대비 변화
    # ("hue_saturation", A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=p_value)),  # 색상 변화
    # ("shadow", A.RandomShadow(num_shadows_lower=1, num_shadows_upper=3, shadow_dimension=5, p=p_value)),  # 그림자 추가
    # ("coarse_dropout", A.CoarseDropout(max_holes=5, max_height=20, max_width=20, p=p_value)),  # 결함 (스크래치) 추가
]

# 폴더 내 이미지 파일 목록 가져오기 (상위 max_images개만 사용)
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

# 이미지 하나씩 처리
for image_file in tqdm(image_files, desc="이미지 증강 중", unit="img"):
    image_path = os.path.join(input_folder, image_file)
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    if image is None:
        print(f"Error: Failed to load image {image_path}")
        continue

    # 파일 이름에서 확장자 분리
    base_name, ext = os.path.splitext(image_file)

    # 원본 파일도 output_folder에 저장
    original_output_path = os.path.join(output_folder, f"{base_name}_original{ext}")
    cv2.imwrite(original_output_path, image)

    # 변환 적용 및 저장
    for name, transform in transformations:
        for i in range(num_augmentations):
            augmented = transform(image=image)["image"]
            output_path = os.path.join(output_folder, f"{base_name}_{name}_{i+1}{ext}")
            cv2.imwrite(output_path, augmented)

print(f"총 {len(image_files) * num_augmentations * len(transformations)} 개의 증강된 이미지가 생성되었습니다.")

# 📌 저장된 파일명을 00000.JPG 형식으로 정리
augmented_files = sorted([f for f in os.listdir(output_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

for idx, file_name in tqdm(enumerate(augmented_files), total=len(augmented_files), desc="파일 이름 변경 중", unit="file"):
    old_path = os.path.join(output_folder, file_name)
    new_file_name = f"{idx:07d}.JPG"  # 5자리 숫자로 변환 (00000.JPG, 00001.JPG ...)
    new_path = os.path.join(output_folder, new_file_name)
    
    os.rename(old_path, new_path)

print(f"✅ 모든 파일명이 5자리 숫자로 변경되었습니다. ({len(augmented_files)}개)")
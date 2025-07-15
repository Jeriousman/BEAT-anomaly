from collections.abc import Generator
import albumentations as A
import cv2
import os
import numpy as np
import random
from tqdm import tqdm
from albumentations.core.transforms_interface import ImageOnlyTransform
import shutil
import argparse

# 🔹 명령줄 인자 처리
parser = argparse.ArgumentParser(description="이미지의 sharpness, brightness, noise을 분석하여 CSV 저장")
parser.add_argument("--input_folder", type=str, help="원본 이미지 폴더 경로")
parser.add_argument("--num", type=int, help="이상 데이터로의 각 변환에 적용할 이미지 개수")
args = parser.parse_args()

# INPUT
input_folder = f"{args.input_folder}_filtered_aug"  # 증강할 이미지가 들어있는 폴더
anomaly_img_num = args.num

if os.path.exists(input_folder):
    # 📌 저장 폴더 설정
    weak_output_folder = f"{input_folder}_anomalies_weak"
    strong_output_folder = f"{input_folder}_anomalies_strong"
    weak_mask_output_folder = f"{input_folder}_anomalies_weak_mask"
    strong_mask_output_folder = f"{input_folder}_anomalies_strong_mask"

    for folder in [weak_output_folder, strong_output_folder, weak_mask_output_folder, strong_mask_output_folder]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
            print(f"기존 '{folder}' 폴더 삭제 완료")
        os.makedirs(folder, exist_ok=True)

# 📌 변형 함수 정의
def bezier(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Generator[np.ndarray, None, None]:
    def calc(t):
        return t * t * p1 + 2 * t * (1 - t) * p2 + (1 - t) * (1 - t) * p3

    approx = cv2.arcLength(np.array([calc(t)[:2] for t in np.linspace(0, 1, 10)], dtype=np.float32), False)
    for t in np.linspace(0, 1, round(approx * 1.2)):
        yield np.round(calc(t)).astype(np.int32)

def generate_scratch(img: np.ndarray, min_length: float, max_length: float, end_brush_range: tuple[float, float], mid_brush_range: tuple[float, float]) -> np.ndarray:
    H, W = img.shape[:2]

    # 중앙 80% 영역 내에서 시작점과 끝점 선택
    x_min, x_max = int(0.1 * W), int(0.9 * W)
    y_min, y_max = int(0.1 * H), int(0.9 * H)

    x, y = np.random.uniform([x_min, y_min], [x_max, y_max])
    rho1 = np.random.uniform(min_length, max_length)  # 최소 및 최대 길이 적용
    theta1 = np.random.uniform(0, np.pi * 2)
    
    p1 = np.array([x, y, 0])
    p3 = p1 + [rho1 * np.cos(theta1), rho1 * np.sin(theta1), 0]

    # 중간 점 생성 (너무 멀어지지 않도록 조정)
    rho2 = np.random.uniform(min_length / 2, rho1 / 2)  # 중간점도 최소 거리 고려
    theta2 = np.random.uniform(0, np.pi * 2)
    p2 = (p1 + p3) / 2 + [rho2 * np.cos(theta2), rho2 * np.sin(theta2), 0]

    # 브러시 크기 설정 (중간은 더 두껍게)
    p1[2], p2[2], p3[2] = np.random.uniform(*np.transpose([end_brush_range, mid_brush_range, end_brush_range]))

    for x, y, brush in bezier(p1, p2, p3):
        x, y = int(x), int(y)
        if x_min <= x <= x_max and y_min <= y <= y_max:  # 중앙 80% 영역 내에서만 그리기
            cv2.circle(img, (x, y), int(brush), (0, 0, 0), -1)

    return img

def generate_scratched_image(img: np.ndarray, num_scratches: int, min_length: float, max_length: float, end_brush_range: tuple[float, float], mid_brush_range: tuple[float, float]) -> np.ndarray:
    img = img.copy()  # 원본 손상 방지
    for _ in range(num_scratches):
        generate_scratch(img, min_length, max_length, end_brush_range, mid_brush_range)
    return img


def generate_defect_image(img: np.ndarray, num_defects: int, width_range: tuple[int, int], height_range: tuple[int, int]) -> np.ndarray:
    """이미지 중앙 80% 영역 내에서 검정 네모 박스를 생성하는 함수"""
    H, W = img.shape[:2]
    img = img.copy()  # 원본 이미지 손상 방지

    x_min, x_max = int(0.1 * W), int(0.9 * W)
    y_min, y_max = int(0.1 * H), int(0.9 * H)

    for _ in range(num_defects):
        box_width = np.random.randint(width_range[0], width_range[1])
        box_height = np.random.randint(height_range[0], height_range[1])

        x1 = np.random.randint(x_min, x_max - box_width)
        y1 = np.random.randint(y_min, y_max - box_height)
        x2 = x1 + box_width
        y2 = y1 + box_height

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), -1)  # 검정색 네모 박스 추가

    return img

def create_anomaly_mask(original, transformed):
    gray_original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray_transformed = cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray_original, gray_transformed)
    _, mask = cv2.threshold(diff, 10, 255, cv2.THRESH_BINARY)
    return mask

# 📌 데이터 변형 강도 설정
weak_transformations = [
    ("custom_defect", lambda image: generate_defect_image(
        image, num_defects=1, width_range=(15, 30), height_range=(15, 30)
    )),
    ("custom_scratch", lambda image: generate_scratched_image(
        image, num_scratches=1, min_length=50, max_length=100, end_brush_range=(1, 2), mid_brush_range=(3, 5)
    ))
]

strong_transformations = [
    ("custom_defect", lambda image: generate_defect_image(
        image, num_defects=1, width_range=(30, 60), height_range=(30,60)
    )),
    ("custom_scratch", lambda image: generate_scratched_image(
        image, num_scratches=1, min_length=100, max_length=150, end_brush_range=(1, 2), mid_brush_range=(3, 5)
    ))
]

# 📌 이미지 변형 및 저장
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:anomaly_img_num]

for filename in tqdm(image_files, desc="이상 데이터 변형 및 마스크 생성 진행", unit="img"):
    input_path = os.path.join(input_folder, filename)
    image = cv2.imread(input_path)
    
    if image is not None:
        for name, transform in weak_transformations:
            augmented = transform(image=image)
            output_path = os.path.join(weak_output_folder, f"{filename[:-4]}_{name}_weak.jpg")
            cv2.imwrite(output_path, augmented)
            mask = create_anomaly_mask(image, augmented)
            mask_output_path = os.path.join(weak_mask_output_folder, f"{filename[:-4]}_{name}_weak_mask.png")
            cv2.imwrite(mask_output_path, mask)
        
        for name, transform in strong_transformations:
            augmented = transform(image=image)
            output_path = os.path.join(strong_output_folder, f"{filename[:-4]}_{name}_strong.jpg")
            cv2.imwrite(output_path, augmented)
            mask = create_anomaly_mask(image, augmented)
            mask_output_path = os.path.join(strong_mask_output_folder, f"{filename[:-4]}_{name}_strong_mask.png")
            cv2.imwrite(mask_output_path, mask)

# 📌 저장된 파일명을 7자리 숫자로 변경
for folder, ext in [(weak_output_folder, ".JPG"), (strong_output_folder, ".JPG")]:
    files = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    for idx, file_name in tqdm(enumerate(files), total=len(files), desc=f"파일 이름 변경 중: {folder}", unit="file"):
        old_path = os.path.join(folder, file_name)
        new_path = os.path.join(folder, f"{idx:07d}{ext}")
        os.rename(old_path, new_path)

for folder, ext in [(weak_mask_output_folder, ".png"), (strong_mask_output_folder, ".png")]:
    files = sorted([f for f in os.listdir(folder) if f.lower().endswith('.png')])
    for idx, file_name in tqdm(enumerate(files), total=len(files), desc=f"파일 이름 변경 중: {folder}", unit="file"):
        old_path = os.path.join(folder, file_name)
        new_path = os.path.join(folder, f"{idx:07d}{ext}")
        os.rename(old_path, new_path)

print("\n📌 이상 데이터 변형 및 마스크 생성 완료! ✅")
print(f"   🔹 약한 변형 데이터 저장 폴더: {weak_output_folder}")
print(f"   🔹 강한 변형 데이터 저장 폴더: {strong_output_folder}")
print(f"   🔹 약한 변형 마스크 저장 폴더: {weak_mask_output_folder}")
print(f"   🔹 강한 변형 마스크 저장 폴더: {strong_mask_output_folder}")
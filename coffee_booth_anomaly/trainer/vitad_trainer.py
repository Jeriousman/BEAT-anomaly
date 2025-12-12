import time
import torch
import numpy as np
import os
import json
import logging
import datetime
import xml.etree.ElementTree as ET
import paho.mqtt.client as mqtt
from datetime import datetime
from PIL import Image
from torchvision import transforms
from scipy.ndimage import label, find_objects
import cv2
from PIL import Image, ImageDraw
import shutil
from ._base_trainer import BaseTrainer
from . import TRAINER
from util.metric import get_evaluator
import subprocess
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from util.vis import vis_rgb_gt_amp
from util.ptz_capture import PTZ_cam

###############################################
#               Logger Setting                #
###############################################
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
os.makedirs('logs',exist_ok=True)
log_fileHandler = logging.handlers.RotatingFileHandler(
    filename='logs/anomaly_detection.log',
    maxBytes=1024000,
    backupCount=3,
    mode='a')

log_fileHandler.setFormatter(formatter)
logger.addHandler(log_fileHandler)

# PTZ cam init
ptz_cam = PTZ_cam()

# XML 설정 로드
tree = ET.parse('/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/conf.xml')
root = tree.getroot()
booth_id = root.find('booth_id').text
mqtt_host = root.find('mqtt_url').text
port = int(root.find('port').text)
topic = root.find('topic_output').text


@TRAINER.register_module
class ViTADTrainer(BaseTrainer):
    def __init__(self, cfg):
        super(ViTADTrainer, self).__init__(cfg)
        self.amp_autocast = lambda: (yield)  # 빈 컨텍스트 매니저 (CPU 전용)
        self.cfg.dist = False
        self.model_name = cfg.model.name if hasattr(cfg, 'model') else "UnknownModel"
        self.checkpoint_path = cfg.logdir if hasattr(cfg, 'logdir') else "UnknownCheckpoint"
        self.left_mask_path = "/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_mask/mask_left.jpg"
        self.right_mask_path = "/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_mask/mask_right.jpg"
        self.center_mask_path = "/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_mask/mask_center.jpg"
        self.left_contours = None
        self.center_contours = None
        self.right_contours = None
        #self.make_contour()
        
        # 모델 로드 시 로그 기록
        logger.info(f"[Model Load] Model: {self.model_name} | Checkpoint: {self.checkpoint_path}")
    
    def forward(self, image):
        return self.net(image)
    def make_contour(self):
        '''
        inference 결과 이미지에 그릴 contour 미리 생성
        '''
        mask_path_list = [self.left_mask_path, self.center_mask_path, self.right_mask_path]
        for idx, mask_path in enumerate(mask_path_list):
            outer_contours = []
            inner_contours = []
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            hierarchy = hierarchy[0]  # shape: (n, 4)
            for i, h in enumerate(hierarchy):
                parent = h[3]
                area = cv2.contourArea(contours[i])
                if area < 100:  # 작은 노이즈 제거 (픽셀 수 기준 조절 가능)
                    continue

                if parent == -1:
                    outer_contours.append((i, area))  # 외곽
                else:
                    inner_contours.append((i, area))  # 구멍 (자식 contour)

            # 면적 기준으로 외곽 contour 1개, 구멍 1개 선택
            outer_index = max(outer_contours, key=lambda x: x[1])[0]
            inner_index = max(inner_contours, key=lambda x: x[1])[0]

            outer_contour = contours[outer_index]
            inner_contour = contours[inner_index]
            if idx == 1:
                self.left_contours = {"outer_contour": outer_contour, "inner_contour": inner_contour}
            elif idx == 2:
                self.center_contours = {"outer_contour": outer_contour, "inner_contour": inner_contour}
            elif idx == 3:
                self.right_contours = {"outer_contour": outer_contour, "inner_contour": inner_contour}                    

    @torch.no_grad()
    def test(self):
        print(f"cfg_path_left: {self.cfg.cfg_path_left}")
        logger.info(f"cfg_path_left: {self.cfg.cfg_path_left}")
        print(f"cfg_path_right: {self.cfg.cfg_path_right}")
        logger.info(f"cfg_path_right: {self.cfg.cfg_path_right}")
        print(f"cfg_path_center: {self.cfg.cfg_path_center}")
        logger.info(f"cfg_path_center: {self.cfg.cfg_path_center}")

        def setup_temp_dir(self):
            """임시 디렉토리 초기화 및 리셋"""
            if self.master:
                if os.path.exists(self.tmp_dir):
                    shutil.rmtree(self.tmp_dir)
                os.makedirs(self.tmp_dir, exist_ok=True)
            self.reset(isTrain=False)

        def run_ptz_capture(cam):
            try:
                ptz_cam.capture(cam)
                print("스크립트 실행 완료")
            except subprocess.CalledProcessError as e:
                logger.error(f"스크립트 실행 중 오류 발생: {e}")

        def get_latest_images(folder_path, extensions=('png', 'jpg', 'jpeg', 'JPG'), num_files=1):
            """지정된 폴더에서 최신 이미지 파일 경로를 num_files 개 반환"""
            files = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if os.path.isfile(os.path.join(folder_path, f)) and f.lower().endswith(extensions)
            ]
            if not files:
                print("폴더에 이미지 파일이 없습니다.")
                logger.error("폴더에 이미지 파일이 없습니다.")
                return []
            sorted_files = sorted(files, key=os.path.getmtime, reverse=True)

            # return sorted_files
            return sorted_files[:num_files]

        def preprocess_image(image_path):
            transform = transforms.Compose([
                transforms.Resize((512, 512)), # 256, 256
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            image = Image.open(image_path).convert("RGB")
            return transform(image)


        def check_points_in_polygon(box_centers, object_masks, cam_location, mask, img_bgr, output_dir, output_filename):
            """
            마스크 이미지를 참고하여 마스크 범위 안에 detect된 모든 object가 어느 비율로 겹치는지 확인
            object 픽셀 면적의 10% 이상이 마스크와 겹치는 객체가 하나라도 있다면 결과를 시각화합니다.
            """
            threshold_ratio = 0.30

            results = []
            for obj_mask, bbox in zip(object_masks, box_centers):
                obj_mask_origin_size = cv2.resize(obj_mask.astype(np.uint8), (img_bgr.shape[1], img_bgr.shape[0]))
                # bool 마스크 생성    
                anomaly_bool = obj_mask_origin_size > 0  # 이물 후보 영역
                roi_bool = mask > 0                      # 내가 보고자 하는 영역
                # 교집합 계산
                intersection = anomaly_bool & roi_bool
                anomaly_bool_cnt = np.count_nonzero(anomaly_bool)
                roi_area = np.count_nonzero(roi_bool)
                intersect_area = np.count_nonzero(intersection)

                if roi_area == 0:
                    ratio = 0.0
                else:
                    ratio = intersect_area / anomaly_bool_cnt
                #print(f"교집합 비율: {ratio:.4f}")
                # 임계값 비교 (임계값 이상이면 이물로 간주)
                if ratio >= threshold_ratio and intersect_area > 250:
                    has_anomaly = True
                else:
                    has_anomaly = False
                results.append(has_anomaly)

                # 오버레이 색상: 이물 있음 → 빨강, 없음 → 초록
                if has_anomaly:
                    overlay_color = (0, 0, 255)  # BGR 빨강
                    alpha = 0.6
                else:
                    overlay_color = (0, 255, 0)  # BGR 
                    alpha = 0.4
                # 관심영역(roi_bool)에만 오버레이 색을 칠함
                overlay = np.zeros_like(img_bgr, dtype=np.uint8)
                overlay[anomaly_bool] = overlay_color
                
                img_bgr = cv2.addWeighted(img_bgr, 1.0, overlay, alpha, 0.0)

                # bbox 표시
                x_min, y_min, x_max, y_max = bbox["bbox"]
                cv2.rectangle(img_bgr, (x_min, y_min), (x_max, y_max), overlay_color, 2)
               

            # 저장 (원하면 경로 바꿔서 사용)
            result_root_path = "/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/result"
            today_date = datetime.now().strftime("%Y-%m-%d")
            os.makedirs(f"{result_root_path}/{cam_location}/{output_dir[0]}/{today_date}", exist_ok=True)
            if True in results:
                out_path = f"{result_root_path}/{cam_location}/{output_dir[0]}/{today_date}/{output_filename}.jpg"
                cv2.imwrite(out_path, img_bgr)
                return True
            else: 
                out_path = f"{result_root_path}/{cam_location}/{output_dir[1]}/{today_date}/{output_filename}.jpg"
                cv2.imwrite(out_path, img_bgr)
                return False

        def process_anomaly(self, anomaly_map, latest_images):
            """
            anomaly_map을 기반으로 이상 영역 탐지 및 연결 영역(Connected Components) 분석 후
            원본 이미지에 박스와 중심점을 표시하고 부스 내부에 이상이 있는지 판단합니다.
            """
            binary_mask = (np.mean(anomaly_map, axis=0) > threshold).astype(np.float32)
            print("anomaly_map stats:", np.min(anomaly_map), np.max(anomaly_map), np.mean(anomaly_map))
            
            indices = np.argwhere(binary_mask > 0)
            
            if len(indices) == 0:
                print("=> 0: 부스 내부가 깨끗합니다.")
                logger.info("=> 0: 부스 내부가 깨끗합니다.")
                # output_dir = 'output_img_normal'
                # output_filename = f"{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                # normal_output_path = os.path.join(output_dir, output_filename)
                # cv2.imwrite(normal_output_path, latest_images[0])
                return 0
            else:
                labeled_array, num_features = label(binary_mask)
                objects = find_objects(labeled_array)
                object_masks = []
                for idx in range(1, num_features + 1):   # 라벨 1 ~ num
                    obj_mask = (labeled_array == idx)   # True/False mask
                    object_masks.append(obj_mask)
                #breakpoint()
                
                # 원본 이미지 로드 (원본 크기 유지)
                original_image = Image.open(latest_images[0])
                original_width, original_height = original_image.size
                draw = ImageDraw.Draw(original_image)

                # 512x512 기준 anomaly_map을 원본 좌표계로 변환
                scale_x = original_width / 512 # 256
                scale_y = original_height / 512 # 256

                img_np = np.array(original_image)
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                
                # 카메라 위치에 따른 변수 설정
                cam_location = None
                mask_path = None
                
                if self.cfg.cfg_path_left is not None:
                    cam_location = "beat_left"
                    mask_path = self.left_mask_path
                elif self.cfg.cfg_path_right is not None:
                    cam_location = "beat_right"
                    mask_path = self.right_mask_path
                elif self.cfg.cfg_path_center is not None:
                    cam_location = "beat_center"
                    mask_path = self.center_mask_path
                
                # 원본 이미지에 마스크 영역 표시
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(f"mask_path를 찾을 수 없습니다: {mask_path}")
                mask_bool = mask > 0
                # 노란색 오버레이 생성 (BGR: 0,255,255)
                overlay = np.zeros_like(img_bgr, dtype=np.uint8)
                overlay[mask_bool] = (0, 255, 255)
                # 투명도 적용
                alpha = 0.1   # 원하는 투명도
                mask_over_img = cv2.addWeighted(img_bgr, 1.0, overlay, alpha, 0.0)
                
                # 박스 그리기
                box_centers = []
                for obj_slice in objects:
                    y_min, y_max = obj_slice[0].start, obj_slice[0].stop
                    x_min, x_max = obj_slice[1].start, obj_slice[1].stop

                    # confidence 계산 (512x512 기준)
                    anomaly_region = anomaly_map[0][y_min:y_max, x_min:x_max]
                    region_confidence = round(np.mean(anomaly_region), 4)
                    
                    # 원본 이미지 좌표로 변환
                    x_min = int(x_min * scale_x)
                    x_max = int(x_max * scale_x)
                    y_min = int(y_min * scale_y)
                    y_max = int(y_max * scale_y)

                    x_center = (x_min + x_max) // 2
                    y_center = (y_min + y_max) // 2

                    box_centers.append({
                        "coord": (x_center, y_center),
                        "confidence": region_confidence,
                        "bbox": (x_min, y_min, x_max, y_max)
                    })

                    # 박스 및 점 그리기
                    box_coords = (x_min, y_min, x_max, y_max)
                    draw.rectangle(box_coords, outline="red", width=3)
                    draw.ellipse(
                        (x_center - 5, y_center - 5, x_center + 5, y_center + 5),
                        fill="blue",
                        outline="blue"
                    )
                
                # 박스가 그려진 결과 이미지를 저장
                output_dir = ["anomaly", "normal"]
                for directory in output_dir:
                    os.makedirs(directory, exist_ok=True)
                output_filename = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                    
                is_any_point_inside = check_points_in_polygon(box_centers, object_masks, cam_location, mask, mask_over_img, output_dir, output_filename)

                if is_any_point_inside:
                    print("=> 1: 이물질이 감지되었습니다.")
                    logger.info("=> 1: 이물질이 감지되었습니다.")
                    return 1
                else:
                    print("=> 0: 부스 내부가 깨끗합니다.")
                    logger.info("=> 0: 부스 내부가 깨끗합니다.")
                    return 0


        def run_inference(self, preprocessed_image, latest_images):
            """
            전처리된 이미지와 기타 데이터를 이용하여 추론을 수행하고,
            추론 시간 기록, 결과 시각화 및 이상 영역 처리를 진행합니다.
            """
            inference_time = datetime.now()
            feats_t, feats_s = self.forward(preprocessed_image.unsqueeze(0).cpu())
            anomaly_map, _ = self.evaluator.cal_anomaly_map(feats_t, feats_s, [512, 512]) # 256, 256
            
            anomaly_flag = process_anomaly(self, anomaly_map, latest_images)
            
            # 로그 기록 (모델 이름과 체크포인트 포함, 인퍼런스 결과 기록)
            logger.info(f"[Inference Info] Booth: {booth_id} | Time: {inference_time} | Model: {self.model_name} | Checkpoint: {self.checkpoint_path} | Inference result: {anomaly_flag}")
            
            # MQTT 메시지 발행 (결과 기록 포함)
            # mqtt_publish(booth_id, topic, mqtt_host, port, anomaly_flag)
            return anomaly_flag


        """
        전체 테스트 프로세스를 실행합니다.
        1. 임시 디렉토리 설정 및 리셋
        2. 최신 이미지 불러오기 및 전처리
        3. 추론 실행 및 결과 처리
        """
        setup_temp_dir(self)

        folder_path = 'data'
        # threshold = 0.092 #천안 버전:0.059
        # threshold = 0.075 #천안 버전:0.059
        threshold = 0.03 #천안 버전:0.059
        # from glob import glob
        # len(glob(f"{folder_path}/*"))

        if self.cfg.cfg_path_left is not None:
            run_ptz_capture(cam='left') #왼쪽 실제 사진 캡쳐
            latest_images = get_latest_images(f"{folder_path}/beat_left", num_files=1)
        elif self.cfg.cfg_path_right is not None:
            run_ptz_capture(cam='right') #오른쪽 실제 사진 캡쳐
            latest_images = get_latest_images(f"{folder_path}/beat_right", num_files=1)
        elif self.cfg.cfg_path_center is not None:
            run_ptz_capture(cam='center') #센터 실제 사진 캡쳐
            latest_images = get_latest_images(f"{folder_path}/beat_center", num_files=1)
        
        # num_files = 1
        # num_files = len(glob(f"{folder_path}/*"))
        # latest_images = get_latest_images(folder_path, num_files=num_files)
        # if not latest_images:
        #     return None
        # result = 0 # 기본값 설정 (정상)
        # results = []
        for image_path in latest_images:
            print(f"images: {latest_images}")
            print(f'추론 대상: {image_path}')
            logger.info(f"[Target] Image_path: {image_path}")
            preprocessed_image = preprocess_image(image_path)
            result = run_inference(self, preprocessed_image, [image_path])
            logger.info("################################################################")
            # results.append(result)
            #logger.info(f"RESULT: {result}") 
        return result

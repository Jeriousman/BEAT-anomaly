import os
import copy
import glob
import shutil
import datetime
import time

import tabulate
import torch
from util.util import makedirs, log_cfg, able, log_msg, get_log_terms, update_log_term
from util.net import trans_state_dict, print_networks, get_timepc, reduce_tensor
from util.net import get_loss_scaler, get_autocast, distribute_bn
from optim.scheduler import get_scheduler
from data import get_loader
from model import get_model
from optim import get_optim
from loss import get_loss_terms
from util.metric import get_evaluator
from timm.data import Mixup

import os
import time
from datetime import datetime
from data.utils import get_transforms
from data.ad_dataset import DefaultAD, get_data_transforms
from scipy.ndimage import label, find_objects
from PIL import Image, ImageDraw
from torchvision import datasets, transforms

import numpy as np
from torch.nn.parallel import DistributedDataParallel as NativeDDP

try:
    from apex import amp
    from apex.parallel import DistributedDataParallel as ApexDDP
    from apex.parallel import convert_syncbn_model as ApexSyncBN
except:
    from timm.layers.norm_act import convert_sync_batchnorm as ApexSyncBN
from timm.layers.norm_act import convert_sync_batchnorm as TIMMSyncBN
from timm.utils import dispatch_clip_grad

from ._base_trainer import BaseTrainer
from . import TRAINER
from util.vis import vis_rgb_gt_amp

import cv2
import numpy as np

#(수정)
from contextlib import contextmanager
@contextmanager
def amp_autocast():
    yield

@TRAINER.register_module
class ViTADTrainer(BaseTrainer):
    def __init__(self, cfg):
        super(ViTADTrainer, self).__init__(cfg)

        #(수정)
        # device = next(self.net.parameters()).device
        self.amp_autocast = amp_autocast  # GPU 의존성 제거
        device = torch.device('cpu')  # 강제로 CPU 사용
        self.cfg.dist = False  # 분산 학습 비활성화
        print(f"Model is loaded on: {device}")
        print("#############################################################")
    

    def set_input(self, inputs):
        self.imgs = inputs['img']
        self.imgs_mask = inputs['img_mask']
        self.cls_name = inputs['cls_name']
        self.anomaly = inputs['anomaly']
        self.img_path = inputs['img_path']
        self.bs = self.imgs.shape[0]

    def forward(self):
        self.feats_t, self.feats_s = self.net(self.imgs)

        #(수정)
        # device = next(self.net.parameters()).device
        device = torch.device('cpu')
        # print(f"Forward pass on device: {device}")
        # print("#############################################################")


    def optimize_parameters(self):
        if self.mixup_fn is not None:
            
            #(수정)
            # self.imgs, _ = self.mixup_fn(self.imgs, torch.ones(self.imgs.shape[0], device=self.imgs.device))
            self.imgs, _ = self.mixup_fn(self.imgs, torch.ones(self.imgs.shape[0], device='cpu'))  # 강제 CPU

        #(수정)
        # with self.amp_autocast():
        #     self.forward()
        #     loss_cos = self.loss_terms['cos'](self.feats_t, self.feats_s)
        # 빈 컨텍스트 매니저로 amp_autocast 대체 (CPU 전용)
        with self.amp_autocast():
            self.forward()
            # 손실 계산
            loss_cos = self.loss_terms['cos'](self.feats_t, self.feats_s)

        self.backward_term(loss_cos, self.optim)

        #(수정)
        # update_log_term(self.log_terms.get('cos'), reduce_tensor(loss_cos, self.world_size).clone().detach().item(), 1, self.master)
        update_log_term(self.log_terms.get('cos'), loss_cos.clone().detach().item(), 1, self.master)

    @torch.no_grad()
    def test(self):
        def setup_temp_dir():
            if self.master:
                if os.path.exists(self.tmp_dir):
                    shutil.rmtree(self.tmp_dir)
                os.makedirs(self.tmp_dir, exist_ok=True)
            self.reset(isTrain=False)

        # 특정 폴더의 최신 이미지 N개 불러오기
        def get_latest_images(folder_path, extensions=('png', 'jpg', 'jpeg'), num_files=1):
            # 폴더 내 모든 이미지 파일 경로 가져오기
            files = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if os.path.isfile(os.path.join(folder_path, f)) and f.lower().endswith(extensions)
            ]
            
            if not files:
                print("폴더에 이미지 파일이 없습니다.")
                return []
            
            # 파일을 수정 시간 기준으로 정렬 (최신순)
            sorted_files = sorted(files, key=os.path.getmtime, reverse=True)
            
            # 최신 파일 상위 num_files 개 반환
            return sorted_files[:num_files]
        folder_path = 'data/beat'  # 탐색할 폴더 경로 설정
        latest_images = get_latest_images(folder_path, num_files=1)
        print(f'추론 대상: {latest_images[0]}')

        # 전처리 파이프라인 정의
        def get_transform_pipeline():
            transform = transforms.Compose([
                transforms.Resize((256, 256)),  # 이미지 크기 256x256으로 조정
                transforms.ToTensor(),         # 텐서 변환
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 정규화
            ])
            return transform

        # 이미지에 전처리 적용
        def preprocess_image(image_path, transform):
            image = Image.open(image_path).convert("RGB")
            processed_image = transform(image)
            return processed_image
        
        # 전처리 적용
        transform = get_transform_pipeline()
        image_path = latest_images[0]
        preprocessed_image = preprocess_image(image_path, transform)
        # print("전처리된 이미지 텐서 크기:", preprocessed_image.shape)
        # print("전처리된 이미지 텐서 값:", preprocessed_image)

        batch_idx = 0
        # test_length = self.cfg.data.test_size
        test_length = 1
        # test_loader = iter(self.test_loader)

        # 각 이미지별 추론 시간을 기록할 리스트----
        inference_times = []
        #---------------------------------

        while batch_idx < test_length:
            t1 = time.perf_counter()

            batch_idx += 1
            # test_data = next(test_loader)
            test_data = {
                "img": preprocessed_image.unsqueeze(0).cpu(),  # (B, C, H, W) 형식으로 배치 추가
                "img_mask": torch.zeros((1, 256, 256), dtype=torch.float32).unsqueeze(0).cpu(),  # (B, C, H, W) 형식으로 배치 추가
                "cls_name": ['candle'],  # 리스트 형식 유지
                "anomaly": torch.tensor([0], dtype=torch.float32).cpu(),  # 이상 여부 텐서
                "img_path": latest_images,  # 리스트로 경로 포함
            }
            # print("test_data:")
            # print(test_data)

            #(추가) 추론 시작 시간 기록----
            start_time = time.time()
            #---------------------------------

            self.set_input(test_data)
            self.forward()
            loss_cos = self.loss_terms['cos'](self.feats_t, self.feats_s)

            #(수정)
            # update_log_term(self.log_terms.get('cos'), reduce_tensor(loss_cos, self.world_size).clone().detach().item(), 1, self.master)
            update_log_term(self.log_terms.get('cos'), loss_cos.clone().detach().item(), 1, self.master)
            
            # get anomaly maps
            anomaly_map, _ = self.evaluator.cal_anomaly_map(self.feats_t, self.feats_s,
                                                            [self.imgs.shape[2], self.imgs.shape[3]], uni_am=False,
                                                            amap_mode='add', gaussian_sigma=4)
            # self.imgs_mask[self.imgs_mask > 0.5], self.imgs_mask[self.imgs_mask <= 0.5] = 1, 0
            if self.cfg.vis:
                if self.cfg.vis_dir is not None:
                    root_out = self.cfg.vis_dir
                else:
                    root_out = self.writer.logdir
                vis_rgb_gt_amp(self.img_path, self.imgs, self.imgs_mask.cpu().numpy().astype(int), anomaly_map,
                               self.cfg.model.name, root_out, self.cfg.data.root.split('/')[1])
                
            
            # imgs_masks.append(self.imgs_mask.cpu().numpy().astype(int))
            # anomaly_maps.append(anomaly_map)
            # cls_names.append(np.array(self.cls_name))
            # anomalys.append(self.anomaly.cpu().numpy().astype(int))


            #(추가) 추론 종료 시간 기록-----
            end_time = time.time()
            elapsed_time = end_time - start_time  # 추론 경과 시간 계산
            inference_times.append(elapsed_time)
            print(f'추론 시간: {elapsed_time:.4f}초')
            #---------------------------------


            # (추가: 이상 영역 중심 좌표 구하기)
            # Step 1: 이상 영역 중심점 계산
            # Threshold 이상 값만 남기기 (예: 이상 값이 0.001 이상인 경우)
            threshold = 0.029 #범위 0.05~0.002
            binary_mask = (np.mean(anomaly_map, axis=0) > threshold).astype(np.float32)
            # print(f"Binary Mask Shape: {binary_mask.shape}, {binary_mask.sum().item()}")

            # 이상 영역의 좌표 구하기
            indices = np.argwhere(binary_mask > 0)  # Non-zero coordinates (y, x)
            if len(indices) == 0:
                print("이상 탐지 결과: 0")
            else:
                # Connected Components Labeling
                labeled_array, num_features = label(binary_mask)
                objects = find_objects(labeled_array)
                print("이상 탐지 결과: 1")
                # print(f'anomaly_maps: {anomaly_map}, shape: {anomaly_map.shape}, max: {anomaly_map.max().item()}, min: {anomaly_map.min().item()}')

                # print(f'Objects: {objects}')
                original_image = Image.open(self.img_path[0])
                original_width, original_height = original_image.size
                # print(f'원본 이미지 패스 및 사이즈: {self.img_path[0]}, {original_image.size}')
                resized_width, resized_height = self.imgs.shape[2], self.imgs.shape[3]
                # print(f'훈련 이미지 사이즈: ({resized_width}, {resized_height})')

                # Draw on the original image
                draw = ImageDraw.Draw(original_image)

                # Calculate scaling factors
                scale_x = original_width / resized_width
                scale_y = original_height / resized_height

                # Store box center coordinates
                box_centers = []

                # Draw bounding boxes for detected anomalies
                for obj_slice in objects:
                    # print(f'objects 내용물: {obj_slice}')
                    y_min, y_max = obj_slice[0].start, obj_slice[0].stop
                    x_min, x_max = obj_slice[1].start, obj_slice[1].stop

                    # Calculate the center point
                    x_center = (x_min + x_max) / 2 * scale_x
                    y_center = (y_min + y_max) / 2 * scale_y
                    box_centers.append((x_center, y_center))

                    # Draw a rectangle around the box and a point for the center
                    box_coords = (
                        x_min * scale_x, y_min * scale_y,
                        x_max * scale_x, y_max * scale_y
                    )
                    draw.rectangle(box_coords, outline="red", width=3)
                    draw.ellipse(
                        (x_center - 5, y_center - 5, x_center + 5, y_center + 5),
                        fill="blue",
                        outline="blue"
                    )

                # Save the result in a specific directory
                output_dir = "testdataset_boxes"  # 저장할 디렉토리 이름
                os.makedirs(output_dir, exist_ok=True)  # 디렉토리가 없으면 생성
                # output_path = os.path.join(
                #     output_dir, 
                #     f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed.png"
                # )
                # original_image.save(output_path)

                # Print the center coordinates
                # print(f'총 탐지된 {len(box_centers)}개 이상 영역의 중심 좌표는:')
                # for i, center in enumerate(box_centers):
                #     print(f"Box {i + 1} 중심 좌표: {center}")
                # print(f"박스가 그려진 이미지가 {output_path}에 저장되었습니다.")

                # 탐지된 영역의 중심 좌표가 부스 내부에 있는지 판단 시작:
                def check_points_in_polygon(test_points, reference_image_path, output_dir="output", output_filename="annotated_image.png"):
                    """
                    흑백 이미지에서 흰색 영역의 코너를 추출하고, 여러 테스트 좌표 중 하나라도 영역 안에 있는지 확인하며,
                    참조 이미지 위에 결과를 시각화하여 저장합니다.

                    :param image_path: 흑백 이미지의 경로
                    :param test_points: 확인할 좌표 리스트 [(x1, y1), (x2, y2), ...]
                    :param reference_image_path: 참조 이미지의 경로
                    :param output_dir: 시각화된 이미지를 저장할 폴더 경로
                    :param output_filename: 저장할 파일 이름
                    :return: 코너 좌표 리스트와 하나라도 영역 내부에 있으면 True, 아니면 False
                    """

                    # 참조 이미지의 크기 가져오기
                    reference_image = cv2.imread(reference_image_path, cv2.IMREAD_COLOR)  # 참조 이미지는 컬러로 로드
                    if reference_image is None:
                        raise ValueError("참조 이미지를 로드할 수 없습니다. 경로를 확인하세요.")
                    reference_height, reference_width = reference_image.shape[:2]

                    # 참조 이미지의 네 모서리 좌표로 corner_points 설정
                    corner_points = [
                        (0, 0),  # 좌상단
                        (reference_width, 0),  # 우상단
                        (reference_width, reference_height),  # 우하단
                        (0, reference_height)  # 좌하단
                        ]
                    
                    # 테스트 좌표가 하나라도 다각형 안에 있는지 확인
                    contour_array = np.array(corner_points, dtype=np.int32)
                    is_any_point_inside = False
                    for point in test_points:
                        # 소수점을 없애고 정수형으로 변환
                        point = (int(point[0]), int(point[1]))
                        
                        result = cv2.pointPolygonTest(contour_array, point, False)
                        if result >= 0:  # 하나라도 내부(1) 또는 경계(0)에 있으면 True 반환
                            print(f'이상 영역 중심 좌표: {point}')
                            is_any_point_inside = True

                    # 시각화 및 저장
                    visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename)
                
                    return corner_points, is_any_point_inside

                def visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename):
                    """
                    참조 이미지 위에 코너 좌표와 테스트 포인트를 시각화하고 저장합니다.

                    :param reference_image: 참조 이미지 (컬러)
                    :param corner_points: 다각형 코너 좌표
                    :param test_points: 테스트 좌표 리스트
                    :param is_any_point_inside: 하나라도 영역 내부에 있는지 여부
                    :param output_dir: 시각화된 이미지를 저장할 폴더 경로
                    :param output_filename: 저장할 파일 이름
                    """
                    # # 다각형 그리기
                    cv2.polylines(reference_image, [np.array(corner_points, np.int32)], isClosed=True, color=(255, 0, 0), thickness=5)

                    # 테스트 포인트 그리기
                    for point in test_points:
                        # 좌표를 정수형으로 변환
                        point = (int(point[0]), int(point[1]))
                        color = (0, 0, 255) if is_any_point_inside else (0, 255, 0)  # 내부는 초록, 외부는 빨강
                        cv2.circle(reference_image, point, 10, color, -1)

                    # 저장할 디렉토리가 없으면 생성
                    if not os.path.exists(output_dir):
                        os.makedirs(output_dir)

                    # 이미지 저장
                    output_path = os.path.join(output_dir, output_filename)
                    cv2.imwrite(output_path, reference_image)
                    print(f"이상 영역 시각화: {output_path}")

                # 실행
                reference_image_path = latest_images[0]  # 참조 이미지 경로
                # Save the result in a specific directory
                output_filename = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                corner_points, is_any_point_inside = check_points_in_polygon(box_centers, reference_image_path, output_dir, output_filename)

                # 결과 출력
                if is_any_point_inside:
                    print(">> 부스 안을 청소하세요! <<")
                else:
                    print(">> 부스 안이 깨끗합니다! <<")


            #(수정)
            # t2 = get_timepc()
            t2 = time.perf_counter()

            update_log_term(self.log_terms.get('batch_t'), t2 - t1, 1, self.master)
            print(f'\r{batch_idx}/{test_length}', end='') if self.master else None
            # ---------- log ----------
            if self.master:
                if batch_idx % self.cfg.logging.test_log_per == 0 or batch_idx == test_length:
                    msg = able(self.progress.get_msg(batch_idx, test_length, 0, 0, prefix=f'Test'), self.master, None)
                    log_msg(self.logger, msg)

        self.cfg.dist = False

        results = dict(imgs_masks=imgs_masks, anomaly_maps=anomaly_maps, cls_names=cls_names, anomalys=anomalys)

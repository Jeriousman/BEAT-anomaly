import numpy as np
import torch
import os
import matplotlib.cm as cm
import torch.nn as nn
import cv2
from PIL import Image
# import accimage
from PIL import Image
import torchvision
import torchvision.transforms as transforms
from skimage import color
import torch.nn.functional as F

def vis_rgb_gt_amp(img_paths, imgs, img_masks, anomaly_maps, method, root_out, dataset_name):
    if imgs.shape[-1] != img_masks.shape[-1]:
        imgs = F.interpolate(imgs, size=img_masks.shape[-1], mode='bilinear', align_corners=False)
    for idx, (img_path, img, img_mask, anomaly_map) in enumerate(zip(img_paths, imgs, img_masks, anomaly_maps)):
        parts = img_path.split('/')
        needed_parts = parts[1:-1]
        specific_root = '/'.join(needed_parts)
        img_num = parts[-1].split('.')[0]

        # out_dir = f'{root_out}/{method}/{specific_root}'
        os.makedirs(root_out, exist_ok=True)
        img_path = f'{root_out}/{img_num}_img.png'
        img_ano_path = f'{root_out}/{img_num}_amp.png'
        mask_path = f'{root_out}/{img_num}_mask.png'

        mean = torch.tensor([0.485, 0.456, 0.406], device=img.device)
        std = torch.tensor([0.229, 0.224, 0.225], device=img.device)
        img_rec = img * std[:, None, None] + mean[:, None, None]
        # RGB image
        img_rec = Image.fromarray((img_rec * 255).type(torch.uint8).cpu().numpy().transpose(1, 2, 0))
        # img_rec.save(img_path)
        # RGB image with anomaly map
        anomaly_map = anomaly_map / anomaly_map.max()
        anomaly_map = cm.jet(anomaly_map)
        # anomaly_map = cm.rainbow(anomaly_map)
        anomaly_map = (anomaly_map[:, :, :3] * 255).astype('uint8')
        anomaly_map = Image.fromarray(anomaly_map)
        img_rec_anomaly_map = Image.blend(img_rec, anomaly_map, alpha=0.4)
        img_rec_anomaly_map.save(img_ano_path)
        # mask
        img_mask = Image.fromarray((img_mask * 255).astype(np.uint8).transpose(1, 2, 0).repeat(3, axis=2))
        # img_mask.save(mask_path)


        # #마스크 이미지 테스트
        # print(img_path)
        # a = (img_mask * 255).astype(np.uint8).transpose(1, 2, 0).repeat(3, axis=2)

        # # 비정상 이미지만 처리하는 조건 추가
        # if a.max() > 0:  # 마스크 값이 0보다 큰 경우에만 저장
        #     # 신규 폴더 생성 및 이미지 저장
        #     output_dir = "./output_folder"  # 현재 폴더 하위에 신규 폴더 생성
        #     os.makedirs(output_dir, exist_ok=True)  # 폴더가 없으면 생성

        #     output_path = os.path.join(output_dir, f"{img_num}_mask.png")  # 저장할 이미지 경로
        #     img = Image.fromarray(a)  # 이미지 객체 생성
        #     img.save(output_path)  # 이미지 저장

        #     print(f"Shape of a: {a.shape}")
        #     print(f"Data type of a: {a.dtype}")
        #     print(f"Value range of img_mask: min={a.min()}, max={a.max()}")
        #     print(f"Saved")
        # else:
        #     print("No save")
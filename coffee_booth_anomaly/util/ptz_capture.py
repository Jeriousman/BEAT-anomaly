import time
import argparse
import os
import xmltodict
import requests
from requests.auth import HTTPDigestAuth
import traceback
from datetime import datetime
import logging
import json
import xml.etree.ElementTree as ET



###############################################
#               Logger Setting                #
###############################################
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
os.makedirs('logs',exist_ok=True)
log_fileHandler = logging.handlers.RotatingFileHandler(
    filename='logs/ptz_setting.log',
    maxBytes=1024000,
    backupCount=3,
    mode='a')

log_fileHandler.setFormatter(formatter)
logger.addHandler(log_fileHandler)



###################################################
#                   PTZ cam                       #
###################################################

class PTZ_cam():
    def __init__(self):
        # 카메라 정보
        self.config = self.set_config()

        self.target_pan = self.config["target_pan"]
        self.target_tilt = self.config["target_tilt"]
        self.target_zoom = self.config["target_zoom"] 

        self.nvr_ip = self.config["nvr_ip"] # nvr ip
        self.username = self.config["username"]   # 사용자 이름
        self.password =  self.config["password"]   # 비밀번호
        self.cam_ip = self.search_ptz_ip() # 카메라 IP 찾기
        self.auth = HTTPDigestAuth(self.username, self.password)



    def set_config(self):
        with open('./configs/config_ptz_cam.json', 'r') as f:
            data = json.load(f)
        return data

    def check_nvr_connection(self, max_retries=3, delay=3):
        """NVR 연결 확인 함수 — 실패 시 최대 3회 재시도 후 None 반환"""
        API_URL = f"http://{self.nvr_ip}/ISAPI/ContentMgmt/InputProxy/channels"

        for attempt in range(1, max_retries + 1):
            try:
                response = requests.get(API_URL, auth=HTTPDigestAuth(self.username, self.password), timeout=5)
                response.raise_for_status()
                logging.info(f"[NVR] 연결 성공 (시도 {attempt}/{max_retries})")
                return response  # 정상 응답 반환

            except requests.exceptions.RequestException as e:
                logging.warning(f"[NVR] 연결 실패 ({attempt}/{max_retries}) - {e}")
                if attempt < max_retries:
                    time.sleep(delay)
                else:
                    logging.error(f"[NVR] 연결 3회 실패 - None 반환")
                    return None

    def search_ptz_ip(self):
        try:
            camera_ip_dict = {}
            API_URL = f"http://{self.nvr_ip}/ISAPI/ContentMgmt/InputProxy/channels"
            response = requests.get(API_URL, auth=HTTPDigestAuth(self.username, self.password))
            if response.status_code == 200:
                # XML 파싱
                root = ET.fromstring(response.text)

                # 네임스페이스 추출
                namespace = {'hik': 'http://www.hikvision.com/ver20/XMLSchema'}

                # 연결된 카메라 정보 가져오기
                for channel in root.findall(".//hik:InputProxyChannel", namespace):
                    channel_id = channel.find("hik:id", namespace).text
                    ip_element = channel.find(".//hik:ipAddress", namespace)

                    if ip_element is not None:
                        camera_ip = ip_element.text
                        if channel_id == "1":
                            camera_ip_dict["left"] =  camera_ip
                            logger.info(f"채널 {channel_id}: 카메라 IP - {camera_ip}")
                        elif channel_id == "2":
                            camera_ip_dict["right"] =  camera_ip
                            logger.info(f"채널 {channel_id}: 카메라 IP - {camera_ip}")
                        elif channel_id == "3":
                            camera_ip_dict["center"] =  camera_ip
                            logger.info(f"채널 {channel_id}: 카메라 IP - {camera_ip}")
                        else:
                            logger.error(f"{channel_id}는 카메라 연결 용도로 사용하지 않는 포트.")
                    else:
                        logger.error(f"채널 {channel_id}: IP 주소 없음")
                return camera_ip_dict

                
            else:
                logger.info(f"CH1 PTZ IP 검색 실패: {response.status_code}")
                logger.info(response.text)
                return None

        except Exception as e:
            logger.info(traceback.format_exc())
            return None
    

    def get_ptz_status(self, cam):
    # 현재 PTZ cam의 pan, tilt, zoom 수치를 반환하는 함수
        try:
            status_url = f"http://{self.cam_ip[cam]}/ISAPI/PTZCtrl/channels/1/status"
            response = requests.get(status_url, auth=self.auth)
            response.raise_for_status()
            status = xmltodict.parse(response.text)  # convert xml to dict
            
            pan = status['PTZStatus']['AbsoluteHigh']['azimuth']
            tilt = status['PTZStatus']['AbsoluteHigh']['elevation']
            zoom = status['PTZStatus']['AbsoluteHigh']['absoluteZoom']
            #print(f"현재 PTZ 상태: Pan={pan}, Tilt={tilt}, Zoom={zoom}")
            return pan, tilt, zoom
        except:
            logger.info("PTZ 상태를 가져오는 데 실패했습니다.")
            logger.info(traceback.format_exc())
            return None, None, None

       
    def target_set_ptz(self, cam):
        try:
            # 현재 PTZ 상태: Pan=0, Tilt=395, Zoom=30 이 값으로 고정하여 캡쳐해야 함
            pan = self.target_pan[cam]  # azimuth (pan)
            tilt = self.target_tilt[cam]  # elevation (tilt)
            zoom = self.target_zoom[cam]  # absoluteZoom
            set_url = f"http://{self.cam_ip[cam]}/ISAPI/PTZCtrl/channels/1/absolute"

            xml_data = f"""<PTZData>
                    <AbsoluteHigh>
                        <azimuth>{pan}</azimuth>
                        <elevation>{tilt}</elevation>
                        <absoluteZoom>{zoom}</absoluteZoom>
                    </AbsoluteHigh>
                </PTZData>"""


            # JSON 형식으로 POST 요청을 보냄
            response = requests.put(
                set_url,
                auth=self.auth,
                headers={'Content-Type': 'application/xml'},
                data=xml_data
            )

            # 응답 상태 코드와 내용 출력
            logger.info(f"Response Status Code: {response.status_code}")
            #print("Response Text:", response.text)
        except:
            logger.info(traceback.format_exc())
            
    def download_image(self, cam):
        timestamp = time.strftime("%y%m%d-%H%M%S") + str(int(time.time() * 1000) % 1000).zfill(3)
        filename = f"img_{timestamp}"
        # filename = 'ptz_image.jpg'
        dir_path = f"data/beat_{cam}" 
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
        # 이미지 저장
        cap_url = f"http://{self.cam_ip[cam]}/ISAPI/Streaming/channels/1/picture"
        os.system(f'wget --user={self.username} --password={self.password} {cap_url} -O ./{dir_path}/{filename}.jpg')
        return f'{dir_path}/{filename}.jpg'



    # PTZ 설정 함수
    def set_ptz(self, pan, tilt, zoom):
        try:
            xml_data = f"""<PTZData>
                    <AbsoluteHigh>
                        <azimuth>{pan}</azimuth>
                        <elevation>{tilt}</elevation>
                        <absoluteZoom>{zoom}</absoluteZoom>
                    </AbsoluteHigh>
                </PTZData>"""


            # JSON 형식으로 POST 요청을 보냄
            response = requests.put(
                set_url,
                auth=auth,
                headers={'Content-Type': 'application/xml'},
                data=xml_data

            )
            # 응답 상태 코드와 내용 출력
            print("Response Status Code:", response.status_code)
            #print("Response Text:", response.text)
        except:
            print(traceback.format_exc())


    # PTZ 변경될 우려를 대비
    def set_and_verify_ptz(self, cam, wait_time=5):
        """
        PTZ 설정 후 설정 값을 출력하고, 반영될 시간을 기다립니다.
        """

        # PTZ 설정
        self.target_set_ptz(cam)

        # 설정 값 반영 확인
        logger.info(f"설정 후 {wait_time}초 대기.")
        time.sleep(wait_time)  # 대기 시간 추가

    # 이미지 캡쳐
    def capture(self, cam):
        try:
            # 초기 PTZ 설정
            self.target_set_ptz(cam)

            logger.info("이미지 캡처를 시작합니다.")
            while True:
                current_pan, current_tilt, current_zoom = self.get_ptz_status(cam)

                # PTZ 상태 확인 및 이미지 캡쳐
                if current_pan == self.target_pan[cam] and current_tilt == self.target_tilt[cam] and current_zoom == self.target_zoom[cam]:
                    self.download_image(cam)
                    # time.sleep(3)
                    # 1번만 실행
                    break
                else:
                    print(f"설정값과 일치하지 않아서 수정 예정: Pan={current_pan}, Tilt={current_tilt}, Zoom={current_zoom}")
                    # 설정 및 대기 반복
                    self.set_and_verify_ptz(cam)


        except:
            logger.error(traceback.format_exc())


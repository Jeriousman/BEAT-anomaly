import time
import argparse
import os
import xmltodict
import requests
from requests.auth import HTTPDigestAuth
import traceback
from datetime import datetime

# ArgumentParser 설정
parser = argparse.ArgumentParser()
parser.add_argument("--cam_num", type=int, default=1, help="PTZ camera number, 1:400M, 2:200M")
args = parser.parse_args()

# 카메라 설정
if args.cam_num == 1: ## Left PTZ
    cam_ip = '192.168.254.4'
    pan, tilt, zoom = 300, 400, 10  # 기본값 설정
    dir_path = '/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_left'
    # dir_path = '/home/sdt/workspace/mlmv/anomaly/_collect_dataset/1'
elif args.cam_num == 2: ## Right PTZ
    cam_ip = '192.168.254.7'
    pan, tilt, zoom = 2950, 365, 10  # 기본값 설정
    dir_path = '/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_right'
    # dir_path = '/home/sdt/workspace/mlmv/anomaly/_collect_dataset/2'

elif args.cam_num == 3:  ## Center PTZ
    cam_ip = '192.168.254.8' 
    pan, tilt, zoom = 1625, 580, 10  # 기본값 설정 <<<<<<<<<<< 무조건 수정해야됨!!!!!
    dir_path = '/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_center'

else:
    raise ValueError("Invalid camera number. Choose 1, 2, or 3.")

username = "admin"
password = "sdt_beat"

cap_url = f"http://{cam_ip}/ISAPI/Streaming/channels/1/picture"
status_url = f"http://{cam_ip}/ISAPI/PTZCtrl/channels/1/status"
set_url = f"http://{cam_ip}/ISAPI/PTZCtrl/channels/1/absolute"
auth = HTTPDigestAuth(username, password)

# PTZ 상태 가져오기 함수
def get_ptz_status():
    try:
        response = requests.get(status_url, auth=auth)
        response.raise_for_status()
        status = xmltodict.parse(response.text)
        get_pan = int(status['PTZStatus']['AbsoluteHigh']['azimuth'])
        get_tilt = int(status['PTZStatus']['AbsoluteHigh']['elevation'])
        get_zoom = int(status['PTZStatus']['AbsoluteHigh']['absoluteZoom'])
        print(f"현재 PTZ 상태: Pan={get_pan}, Tilt={get_tilt}, Zoom={get_zoom}")
        return get_pan, get_tilt, get_zoom
    except Exception:
        print("PTZ 상태를 가져오는 데 실패했습니다.")
        print(traceback.format_exc())
        return None, None, None

# PTZ 설정 함수
def set_ptz(pan, tilt, zoom):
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

# 이미지 다운로드 함수
def download_image(pan, tilt, zoom):
    now = datetime.now()
    # formatted_time = now.strftime("%Y%m%d-%H%M%S") + f"-{now.microsecond // 1000:03d}"
    # filename = f"{formatted_time}_cam{args.cam_num}-{pan}-{tilt}-{zoom}.jpg"
    filename = 'ptz_image.jpg'
    print(filename)
    print('====================================')

    # 디렉토리가 없으면 생성
    # dir_path = f'./anomaly/capture_cenan_{args.cam_num}_anomaly'
    print("dir_path:", dir_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        # print(f"디렉토리를 생성했습니다: {dir_path}")

    # 이미지 저장
    #os.system(f'wget --user={username} --password={password} {cap_url} -O {dir_path}/{filename}')

# PTZ 변경될 우려를 대비
def set_and_verify_ptz(pan, tilt, zoom, wait_time=5):
    """
    PTZ 설정 후 설정 값을 출력하고, 반영될 시간을 기다립니다.
    """
    # 설정 값 출력
    print(f"현재 위치:", get_ptz_status())
    print(f"설정할 위치: Pan={pan}, Tilt={tilt}, Zoom={zoom}")



    # PTZ 설정
    set_ptz(pan, tilt, zoom)

    # 설정 값 반영 확인
    print(f"설정 후 {wait_time}초 대기.")
    time.sleep(wait_time)  # 대기 시간 추가

# 메인 함수
def main():
    try:
        # 초기 PTZ 설정
        
        # set_and_verify_ptz(pan, tilt, zoom)

        # 주기적으로 이미지 캡처
        print("이미지 캡처를 시작합니다.")
        while True:
            current_pan, current_tilt, current_zoom = get_ptz_status()

            # 결과 확인
            if current_pan == pan and current_tilt == tilt and current_zoom == zoom:
                download_image(pan, tilt, zoom)
                # time.sleep(3)
                # 1번만 실행
                break
            else:
                print(f"설정값과 일치하지 않아서 수정 예정: Pan={current_pan}, Tilt={current_tilt}, Zoom={current_zoom}")
                # 설정 및 대기 반복
                set_and_verify_ptz(pan, tilt, zoom)


    except KeyboardInterrupt:
        print("프로그램을 종료합니다.")

if __name__ == "__main__":
    main()
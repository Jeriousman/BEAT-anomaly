import argparse
import json
import warnings
import paho.mqtt.client as mqtt
import logging
import xml.etree.ElementTree as ET
from configs import get_cfg
from util.net import init_training
from util.util import run_pre, init_checkpoint
from trainer import get_trainer
import subprocess
warnings.filterwarnings("ignore")

#(수정)----------------------------------------------------------------------
import os
import torch
# ---------------------------------------------------------------------------------

# 로깅 설정----------------------------------------------------------------------
log_file = "inference.log"
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', filename=log_file, filemode='a')
logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------------

#(수정)MQTT 브로커 추가---------------------------------------------------------------
import paho.mqtt.client as mqtt

# XML 설정 로드
tree = ET.parse('/home/sdt/workspace/mlmv/anomaly/cenan_left/conf.xml')
root = tree.getroot()
BROKER = root.find('mqtt_url').text
PORT = int(root.find('port').text)
TOPIC_INPUT = root.find('topic_input').text
print('BROKER',BROKER, PORT, TOPIC_INPUT)
# TOPIC_OUTPUT = "/beat/booth/BOOTH_ID/ml_to_center"
# trainer = None

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("연결 성공! 토픽 구독 중...")
        logger.info("연결 성공! 토픽 구독 중...")

        client.subscribe(TOPIC_INPUT)
    else:
        print(f"연결 실패, 오류 코드: {rc}")
        logger.error(f"연결 실패, 오류 코드: {rc}")

def on_message(client, userdata, msg):
    payload = msg.payload.decode()
    print(f"Received message: {payload}")
    try:
        payload = msg.payload.decode()
        print(f"Received message: {payload}")
        
        # 문자열을 JSON 객체로 파싱
        data = json.loads(payload)

        # 저장할 파일 이름에 timestamp 추가 (겹치지 않도록)
        filename = f"received_message.json"

        # 파일로 저장
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
            
        # 👉 인퍼런스 실행
        trainer.run()

    except Exception as e:
        print("❌ Error during inference:", e)
# ---------------------------------------------------------------------------------

def main():
    global trainer
    # CUDA 사용 안 함 (CPU 전용 설정)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_USE_CUDA"] = "0"
    device = torch.device("cpu")
    print(f"🖥️ Using device: {device}")

    # Argument parser
    parser = argparse.ArgumentParser()
	# parser.add_argument('-c', '--cfg_path', default='configs/rd_mvtec_debug.py')
	# parser.add_argument('-c', '--cfg_path', default='configs/invad_mvtec_debug.py')
    parser.add_argument('-c', '--cfg_path', default='configs/vitad_mvtec_debug.py')
    parser.add_argument('-m', '--mode', default='train', choices=['train', 'test', 'infer'])
    parser.add_argument('--sleep', type=int, default=-1)
    parser.add_argument('--memory', type=int, default=-1)
    parser.add_argument('--dist_url', default='env://', type=str, help='url used to set up distributed training')
    parser.add_argument('--logger_rank', default=0, type=int, help='GPU id to use.')
    parser.add_argument('opts', help='path.key=value', default=None, nargs=argparse.REMAINDER)
    cfg_terminal = parser.parse_args()

    # Config 및 초기화
    cfg = get_cfg(cfg_terminal)
    run_pre(cfg)
    init_training(cfg)
    init_checkpoint(cfg)


    trainer = get_trainer(cfg)

    # if not hasattr(trainer, "infer"):
    #     raise NotImplementedError("trainer 객체에 infer(input_data) 함수가 필요합니다.")

    # MQTT 클라이언트 설정------------------------------------------------------------------
    if cfg.mode == "train" or cfg.mode == "test":
        print('trainer in test:', trainer)
        trainer.run()
    elif cfg.mode == "infer":
        cfg.mode = "test"
        client = mqtt.Client()
        client.on_connect = on_connect
        client.on_message = on_message
        client.connect(BROKER, PORT)
        print("🚀 MQTT Listening started...")
        client.loop_forever()
    else:
        print("❌ Unknown mode:", cfg.mode)
	# ---------------------------------------------------------------------------------
    
if __name__ == '__main__':
    main()

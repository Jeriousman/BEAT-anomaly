import argparse
import json
import warnings
import paho.mqtt.client as mqtt
import logging
import xml.etree.ElementTree as ET
from configs import get_cfg_left, get_cfg_right, get_cfg_center
from util.net import init_training
from util.util import run_pre, init_checkpoint
from trainer import get_trainer
import subprocess
import traceback
from datetime import datetime
import pickle
warnings.filterwarnings("ignore")

#(수정)----------------------------------------------------------------------
import os
import torch
# ---------------------------------------------------------------------------------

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


trainer_left = None
trainer_right = None
trainer_center = None


#(수정)MQTT 브로커 추가---------------------------------------------------------------
import paho.mqtt.client as mqtt

# XML 설정 로드
tree = ET.parse('/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/conf.xml')
root = tree.getroot()

## SDT subscribe용 변수
BROKER = root.find('mqtt_url').text
PORT = int(root.find('port').text)
TOPIC_INPUT = root.find('topic_input').text
print('BROKER',BROKER, PORT, TOPIC_INPUT)
logger.info(f'BROKER: {BROKER}, {PORT}, {TOPIC_INPUT}')
# TOPIC_OUTPUT = "/beat/booth/BOOTH_ID/ml_to_center"
# trainer = None


## SDT -> BEAT 전송용 변수
booth_id = root.find('booth_id').text
mqtt_host = root.find('mqtt_url').text
port = int(root.find('port').text)
topic = root.find('topic_output').text


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("연결 성공! 토픽 구독 중...")
        logger.info("연결 성공! 토픽 구독 중...")

        client.subscribe(TOPIC_INPUT)
    else:
        print(f"연결 실패, 오류 코드: {rc}")
        logger.error(f"연결 실패, 오류 코드: {rc}")

def on_message(client, userdata, msg):
    global trainer_left
    global trainer_right
    global trainer_center
    payload = msg.payload.decode()
    print(f"Received message: {payload}")
    logger.info(f"Received message: {payload}")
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
        anomaly_flag_left = trainer_left.run()
        print(anomaly_flag_left)
        anomaly_flag_right = trainer_right.run()
        print(anomaly_flag_right)
        anomaly_flag_center = trainer_center.run()
        print(anomaly_flag_center)

        if anomaly_flag_left == 1 or anomaly_flag_right == 1 or anomaly_flag_center == 1:
            final_anomaly_flag = 1
        elif anomaly_flag_left == 0 and anomaly_flag_right == 0 and anomaly_flag_center == 0:
            final_anomaly_flag = 0
        mqtt_publish(booth_id, topic, mqtt_host, port, final_anomaly_flag)
        # with open("/home/sdt/workspace/mlmv/anomaly/zaz.pkl", "wb") as f:
        #     pickle.dump(final_anomaly_flag, f)
    

    except Exception as e:
        print("❌ Error during inference:", e)
        logger.error("Error during inference")
        logger.error(traceback.format_exc())




# MQTT 전송 함수 publish = 데이터를 SDT -> beat측으로 보내는 함수
def mqtt_publish(booth_id, topic, host, port, anomaly_flag):
    client = mqtt.Client()
    client.connect(host, port)
    client.loop_start()

    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open('/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/received_message.json', 'r') as f:
        received_message = json.load(f)
        
    # 기본 응답 메시지
    message = {
        "uuid": received_message.get("uuid", ""),
        "booth_id": booth_id,
        "type": received_message.get("type", "booth_check"),
        "value": str(anomaly_flag),
        "datetime": now
    }

    try:
        # MQTT 메시지 전송 전에 성공 여부 설정
        message["result_code"] = "2000"
        message["description"] = "부스 이물감지 인퍼런스 실행에 성공하였습니다."
        messageJson = json.dumps(message, ensure_ascii=False)

        result = client.publish(topic, messageJson, 1)
        success = result.rc == mqtt.MQTT_ERR_SUCCESS

        if not success:
            message["result_code"] = "3000"
            message["description"] = "부스 이물감지를 실패하였습니다."
            messageJson = json.dumps(message, ensure_ascii=False)

        logger.info(f"[MQTT Publish] Booth: {booth_id} | Topic: {topic} | Message: {messageJson} | Success: {success}")

    except Exception as e:
        message["result_code"] = "3000"
        message["description"] = "부스 이물감지를 실패하였습니다."
        messageJson = json.dumps(message, ensure_ascii=False)
        logger.error(f"[MQTT Error] {str(e)}")

    finally:
        client.loop_stop()
        client.disconnect()



# ---------------------------------------------------------------------------------

def main():
    global trainer_left, trainer_right, trainer_center
    # global trainer
    # CPU 전용 설정
    device = torch.device("cpu")
    print(f"🖥️ Using device: {device}")

    # Argument parser
    parser = argparse.ArgumentParser()
	# parser.add_argument('-c', '--cfg_path', default='configs/rd_mvtec_debug.py')
    #parser.add_argument('-c', '--cfg_path', default='configs/invad_mvtec_debug.py')
    #parser.add_argument('-cl', '--cfg_path_left', default='configs/vitad/vitad_mvtec_left.py')
    #parser.add_argument('-cr', '--cfg_path_right', default='configs/vitad/vitad_mvtec_right.py')
    #parser.add_argument('-cc', '--cfg_path_center', default='configs/vitad/vitad_mvtec_center.py')
    parser.add_argument('-m', '--mode', default='train', choices=['train', 'test', 'infer'])
    parser.add_argument('--sleep', type=int, default=-1)
    parser.add_argument('--memory', type=int, default=-1)
    parser.add_argument('--dist_url', default='env://', type=str, help='url used to set up distributed training')
    parser.add_argument('--logger_rank', default=0, type=int, help='GPU id to use.')
    parser.add_argument('opts', help='path.key=value', default=None, nargs=argparse.REMAINDER)
    cfg_terminal= parser.parse_args()

    # Config 및 초기화
    cfg_left = get_cfg_left(cfg_terminal)
    run_pre(cfg_left)
    init_training(cfg_left)
    init_checkpoint(cfg_left)
    trainer_left = get_trainer(cfg_left)
    # print('trainer_left:', trainer_left)

    cfg_right = get_cfg_right(cfg_terminal)
    run_pre(cfg_right)
    init_training(cfg_right)
    init_checkpoint(cfg_right)
    trainer_right = get_trainer(cfg_right)
    # print('trainer_right:', trainer_right)

    cfg_center = get_cfg_center(cfg_terminal)
    run_pre(cfg_center)
    init_training(cfg_center)
    init_checkpoint(cfg_center)
    trainer_center = get_trainer(cfg_center)
    # print('trainer_center:', trainer_center)


    # if not hasattr(trainer, "infer"):
    #     raise NotImplementedError("trainer 객체에 infer(input_data) 함수가 필요합니다.")

    # MQTT 클라이언트 설정------------------------------------------------------------------
    if cfg_right.mode == "train" or cfg_right.mode == "test":
        # print('Left trainer in test:', trainer_left)
        # print('Right trainer in test:', trainer_right)
        # print('Center trainer in test:', trainer_center)
        trainer_left.run()
        trainer_right.run()
        trainer_center.run()
    elif cfg_right.mode == "infer":
        cfg_left.mode = "test"
        cfg_right.mode = "test"
        cfg_center.mode = "test"
        client = mqtt.Client()
        client.on_connect = on_connect
        client.on_message = on_message
        client.connect(BROKER, PORT)
        print("🚀 MQTT Listening started...")
        logger.info("🚀 MQTT Listening started...")
        client.loop_forever()
    else:
        print("❌ Unknown mode:", cfg_right.mode)
        logger.error("[Error] Unknown mode: {cfg_right.mode}")

if __name__ == '__main__':
    try:
        main()
    except:
        logger.error(traceback.format_exc())

import paho.mqtt.client as mqtt
import subprocess
import json
import xml.etree.ElementTree as ET
import time
import os

# 설정 로드
tree = ET.parse('/home/sdt/workspace/mlmv/anomaly/cenan_left/conf.xml')
root = tree.getroot()
BROKER = root.find('mqtt_url').text
PORT = int(root.find('port').text)
TOPIC_INPUT = root.find('topic_input').text
TOPIC_OUTPUT = "beat/booth/result" # 결과를 보낼 토픽

def run_inference_process(config_path, input_file):
    """subprocess를 이용해 run.py를 실행하는 함수"""
    cmd = [
        "python", "run.py",
        "-c", config_path,
        "-m", "onetime",  # 위에서 만든 onetime 모드 사용
        "--input_file", input_file
    ]
    
    # 비동기 실행 (Popen 사용)
    return subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE, 
        text=True
    )

def on_message(client, userdata, msg):
    print("\n📨 Message Received!")
    payload = msg.payload.decode()
    
    # 1. 데이터를 임시 파일로 저장 (두 프로세스가 공유)
    input_filename = f"input_{int(time.time())}.json"
    with open(input_filename, "w", encoding="utf-8") as f:
        f.write(payload)
        
    try:
        # 2. 두 개의 프로세스 동시에 시작 (Parallel Execution)
        print("🚀 Starting Left & Right Inference...")
        proc_left = run_inference_process("configs/vitad/vitad_visa_left.py", input_filename)
        proc_right = run_inference_process("configs/vitad/vitad_visa_right.py", input_filename)

        # 3. 두 프로세스가 끝날 때까지 대기
        stdout_left, stderr_left = proc_left.communicate()
        stdout_right, stderr_right = proc_right.communicate()

        # 4. 결과 파싱 (run.py에서 출력한 JSON 캡처)
        # 간단한 파싱 함수 (stdout에서 JSON 부분만 추출)
        def extract_result(stdout_text):
            try:
                # __RESULT_START__ 와 __RESULT_END__ 사이의 텍스트 추출
                start = stdout_text.find("__RESULT_START__") + len("__RESULT_START__")
                end = stdout_text.find("__RESULT_END__")
                if start != -1 and end != -1:
                    return json.loads(stdout_text[start:end].strip())
                return {"error": "No result found", "raw": stdout_text}
            except Exception:
                return {"error": "Parse failed"}

        result_left = extract_result(stdout_left)
        result_right = extract_result(stdout_right)

        # 5. 결과 합치기
        final_result = {
            "left": result_left,
            "right": result_right,
            "timestamp": time.time()
        }
        
        print("✅ Inference Done. Sending results...")
        print(json.dumps(final_result, indent=2))

        # 6. MQTT로 결과 전송
        client.publish(TOPIC_OUTPUT, json.dumps(final_result))

    except Exception as e:
        print(f"❌ Error: {e}")
    
    finally:
        # 임시 파일 삭제
        if os.path.exists(input_filename):
            os.remove(input_filename)

def main():
    client = mqtt.Client()
    client.on_connect = lambda c, u, f, r: c.subscribe(TOPIC_INPUT)
    client.on_message = on_message
    
    print(f"📡 Connecting to MQTT Broker {BROKER}:{PORT}...")
    client.connect(BROKER, PORT)
    client.loop_forever()

if __name__ == '__main__':
    main()
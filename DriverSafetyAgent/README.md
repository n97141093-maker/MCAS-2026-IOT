# AI 駕駛疲勞與分心偵測系統（DriverSafetyAgent）

以 Raspberry Pi 4 為核心的 AIoT 駕駛安全輔助研究專案。透過電腦攝影機擷取即時影像，結合 OpenCV 人臉特徵辨識、EAR、MAR、YOLO、DHT11、SQLite、Flask 與 Gemini AI Agent，監測駕駛疲勞及可能的分心行為。

## 1. 專案功能

| 功能 | 技術與說明 |
| --- | --- |
| 即時影像 | Mac 攝影機、OpenCV、ZeroMQ JPEG 傳輸 |
| 持續閉眼偵測 | LBF 人臉特徵點、EAR 眼睛長寬比、持續閉眼 2 秒 |
| 打哈欠偵測 | MAR 嘴巴長寬比與持續時間判定 |
| 頻繁打哈欠 | 5 分鐘內累計 3 次疑似哈欠 |
| 手機辨識 | YOLOv8n ONNX、COCO cell phone |
| 溫濕度偵測 | Raspberry Pi GPIO4、DHT11 |
| 即時監控 | Flask 網頁、MJPEG 即時影像、風險等級及事件統計 |
| 事件紀錄 | SQLite 儲存疲勞及手機事件 |
| AI Agent | Gemini Function Calling，自動取得監測資料並提供分析建議 |
| 多執行緒 | 影像、模型推論、感測、資料庫、AI 分析獨立處理 |
| 狀態遙測 | ZeroMQ PUB/SUB 發布即時 JSON 狀態（選配） |

**即時風險判定在 Raspberry Pi 本地完成，不依賴 Gemini API。**

## 2. 系統架構

~~~mermaid
flowchart LR
    PC["Mac 攝影機 / OpenCV"] -->|"ZeroMQ PUSH/PULL :5555"| PI["Raspberry Pi 4"]
    DHT["DHT11 / GPIO4"] --> PI
    PI --> CV["LBF / EAR / MAR"]
    PI --> YOLO["YOLOv8n ONNX"]
    CV --> RULE["本地風險判定"]
    YOLO --> RULE
    RULE --> DB["SQLite 事件紀錄"]
    RULE --> WEB["Flask :5000"]
    PI -->|"即時影像與溫濕度"| WEB
    RULE --> AGENT["Gemini AI Agent"]
    DHT --> AGENT
    DB --> AGENT
    AGENT --> WEB
    WEB --> BROWSER["瀏覽器監控介面"]
    PI -->|"選配 :5556"| PUB["ZeroMQ PUB/SUB 狀態遙測"]
~~~

Mac 將攝影機 JPEG 畫面送往 Raspberry Pi，Pi 負責人臉特徵和手機辨識、感測數值、事件統計與網頁服務。Gemini 透過唯讀工具取得監測狀態，而非直接分析攝影機影像。

## 3. 專案檔案結構

以下為執行所需的主要檔案與設定：

~~~text
DriverSafetyAgent/
├── main.py
├── vision.py
├── agent.py
├── camera_sender.py
├── templates/
│   └── index.html
├── models/
│   ├── lbfmodel.yaml
│   └── yolov8n.onnx
├── data/
│   └── events.db
├── requirements.txt
├── requirements-agent.txt
├── requirements-hardware.txt
├── requirements-sender.txt
├── .env.example
├── .env
├── .gitignore
└── README.md
~~~

| 檔案 | 用途 |
| --- | --- |
| main.py | 系統啟動、設定、共享狀態、DHT11、SQLite、Flask、多執行緒與狀態遙測 |
| vision.py | 攝影機接收、人臉特徵辨識、EAR/MAR、YOLO 手機辨識及事件判定 |
| agent.py | Gemini Function Calling 與本地規則分析 |
| camera_sender.py | 電腦攝影機擷取、JPEG 傳輸及 YOLO ONNX 匯出 |
| templates/index.html | 即時監控網頁 |
| models/ | LBF 及 YOLO 模型權重，須自行準備 |
| data/ | SQLite 資料庫，執行時自動建立 |
| .env | 個人設定與 Gemini API Key，須自行建立 |
| .env.example | 公開的設定範本 |
| WIRING.md | DHT11 接線說明 |

## 4. 硬體與軟體環境

- Raspberry Pi 4，Raspberry Pi OS 64-bit / Debian trixie。
- Mac 電腦及可供 OpenCV 擷取的攝影機。
- DHT11 溫濕度感測器與杜邦線（選配）。
- 電腦與 Raspberry Pi 連接相同且可信任的區域網路。
- Python 3、OpenCV contrib、NumPy、pyzmq、Flask、SQLite、python-dotenv。
- Gemini API Key、google-genai SDK（選配）。
- Adafruit Blinka、adafruit-circuitpython-dht（使用 DHT11 時）。

### DHT11 接線

請先關閉 Raspberry Pi 電源，依感測器標示接線。

| DHT11 | Raspberry Pi 實體腳位 | BCM |
| --- | ---: | --- |
| VCC | Pin 1（3.3V） | — |
| DATA / OUT | Pin 7 | GPIO4 |
| GND | Pin 9（GND） | — |
| NC（若有） | 不接 | — |

~~~text
Raspberry Pi               DHT11
Pin 1  (3.3V)  ──────────  VCC
Pin 7  (GPIO4) ──────────  DATA
Pin 9  (GND)   ──────────  GND
~~~

裸感測器需在 DATA 與 3.3V 之間配置約 4.7–10kΩ 上拉電阻；模組若已有上拉電阻通常不必另外加裝。核對模組規格與腳位標示，勿將 5V 訊號接入 GPIO。啟用感測器後每約 3 秒讀取一次溫度（°C）與相對濕度（%）。

## 5. 安裝步驟

### 5.1 下載專案

在 Raspberry Pi 與 Mac 各自下載專案，並進入 DriverSafetyAgent 資料夾。

~~~bash
git clone https://github.com/n97141093-maker/MCAS-2026-IOT.git
cd MCAS-2026-IOT/DriverSafetyAgent
~~~

若已下載，只需進入實際專案目錄。不同裝置須各自建立 Python 虛擬環境。

### 5.2 Raspberry Pi 安裝

~~~bash
sudo apt update
sudo apt install -y python3-full python3-venv python3-pip python3-opencv python3-numpy opencv-data

python3 -m venv --system-site-packages .venv
source .venv/bin/activate

./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip install -r requirements-hardware.txt
./.venv/bin/python -m pip install -r requirements-agent.txt
~~~

hardware 與 agent 套件分別供 DHT11 及 Gemini 使用。未啟用該模組時可不安裝其選配套件。

確認 OpenCV 是否支援 LBF 人臉特徵辨識：

~~~bash
./.venv/bin/python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'face'))"
~~~

若不支援 cv2.face，可在虛擬環境安裝 contrib 版本：

~~~bash
./.venv/bin/python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
./.venv/bin/python -m pip install --only-binary=:all: "opencv-contrib-python-headless>=4.10,<5"
./.venv/bin/python -c "import cv2; print(cv2.face.createFacemarkLBF)"
~~~

應避免同一個虛擬環境同時安裝多種 pip OpenCV 套件。如果目前 Python 或 CPU 架構沒有相容 wheel，需選用支援 contrib 的 Python/OpenCV 環境。

**Debian trixie 注意事項：** 使用 venv 安裝 Python 套件，不使用 sudo pip 或 --break-system-packages，以避免影響系統 Python。

### 5.3 Mac 安裝

在 Mac 本機終端機執行：

~~~bash
python3 -m venv .venv
source .venv/bin/activate
./.venv/bin/python -m pip install -r requirements-sender.txt
./.venv/bin/python -c "import cv2, zmq; print('OK')"
~~~

如 macOS 詢問攝影機使用權限，請允許終端機或執行程式的 IDE 使用攝影機。

### 5.4 模型準備

**LBF 人臉特徵模型（Raspberry Pi）：**

~~~bash
mkdir -p models
curl -fL https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml -o models/lbfmodel.yaml
~~~

**YOLOv8n ONNX 模型（Mac）：**

~~~bash
./.venv/bin/python -m pip install ultralytics onnx
./.venv/bin/python camera_sender.py --export-yolo
~~~

程式匯出 YOLOv8n COCO 320×320、opset 12、固定輸入、不內建 NMS 的 ONNX 模型。將產生的 yolov8n.onnx 複製到 Raspberry Pi 專案的 models/：

~~~bash
scp yolov8n.onnx <Pi帳號>@<Pi_IP>:~/lab/MCAS-2026-IOT/DriverSafetyAgent/models/
~~~

請將帳號、IP 及目錄替換為實際值，並確認模型授權與使用條件。Raspberry Pi 透過 OpenCV DNN 執行 ONNX 推論，不需安裝桌機版 PyTorch。確認模型及環境：

~~~bash
ls -lh models/lbfmodel.yaml models/yolov8n.onnx
./.venv/bin/python main.py --check
~~~

## 6. 環境變數

在 Raspberry Pi 專案目錄建立 .env：

~~~bash
test -f .env || touch .env
nano .env
~~~

程式的預設設定如下，依設備與辨識需求調整：

~~~dotenv
EAR_THRESHOLD=0.20
CLOSED_SECONDS=2.0
MAR_THRESHOLD=0.60
YAWN_SECONDS=1.5
CAMERA_INDEX=0
CAMERA_BIND=tcp://127.0.0.1:5555
YOLO_INTERVAL=1.0
LANDMARK_MODEL=models/lbfmodel.yaml
YOLO_MODEL=models/yolov8n.onnx
DB_PATH=data/events.db
WEB_HOST=127.0.0.1
WEB_PORT=5000
ZMQ_ADDRESS=tcp://127.0.0.1:5556
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
~~~

- EAR_THRESHOLD：閉眼判定閾值。
- CLOSED_SECONDS：持續閉眼警示時間。
- MAR_THRESHOLD：疑似打哈欠判定閾值。
- YAWN_SECONDS：嘴巴持續張開時間。
- YOLO_INTERVAL：手機推論間隔，須大於 0 且小於 4 秒。
- GEMINI_API_KEY：個人 API 金鑰，可由 [Google AI Studio](https://aistudio.google.com/apikey) 取得。
- GEMINI_MODEL：帳號實際可使用的模型名稱；程式預設值為 gemini-2.5-flash，若 API 回傳模型不可用，請更換成帳號可使用的模型。

請勿將 .env 或 API Key 提交至 GitHub。程式需重啟才會讀取更新的環境變數。

## 7. 執行方式

### 7.1 Raspberry Pi

先取得 Raspberry Pi 的 IP：

~~~bash
hostname -I
~~~

在 Raspberry Pi 專案目錄執行完整系統：

~~~bash
source .venv/bin/activate

./.venv/bin/python main.py \
  --remote-camera \
  --dht \
  --enable-agent \
  --host 0.0.0.0 \
  --port 5000 \
  --camera-bind tcp://0.0.0.0:5555
~~~

保持終端機運行。未接 DHT11 可省略 --dht；不需要 Gemini 可省略 --enable-agent，本地影像辨識與事件紀錄仍繼續運作。

### 7.2 Mac

開啟 Mac 本機終端機（非 SSH 到 Pi 的終端機），進入 Mac 的 DriverSafetyAgent 目錄：

~~~bash
source .venv/bin/activate

./.venv/bin/python camera_sender.py \
  --host 172.20.10.12 \
  --port 5555 \
  --camera 0 \
  --fps 15 \
  --preview
~~~

172.20.10.12 為 Pi IP 範例，請依 hostname -I 的結果替換。看到 Camera open. Sending live frames，表示攝影機已開啟並開始嘗試傳送畫面。--preview 可顯示 Mac 端預覽畫面。

### 7.3 即時監控網頁

在 Mac 瀏覽器開啟：

~~~text
http://172.20.10.12:5000
~~~

網頁呈現即時影像、EAR、MAR、持續閉眼時間、FPS、手機狀態、溫濕度、事件統計、風險等級、Gemini 分析及歷史事件。關閉系統時，分別於 Pi 與 Mac 終端機按 Ctrl+C。

### 7.4 其他啟動選項

| 選項 | 功能 |
| --- | --- |
| --remote-camera | 接收電腦透過 ZeroMQ 傳送的攝影機畫面（預設） |
| --local-camera | 使用直接接在 Raspberry Pi 的攝影機 |
| --camera-only | 即時影像預覽，不執行辨識 |
| --dht | 啟用 DHT11 |
| --enable-agent | 啟用 Gemini API 分析 |
| --telemetry | 啟用 ZeroMQ JSON 狀態發布 |
| --check | 檢查模型及依賴套件 |
| --host / --port | Flask 監聽位址及連接埠 |
| --camera-bind | ZeroMQ 攝影機接收位址 |
| --db | SQLite 資料庫路徑 |

例如，只測試即時影像與遠端攝影機連線：

~~~bash
./.venv/bin/python main.py --camera-only --remote-camera --host 0.0.0.0 --camera-bind tcp://0.0.0.0:5555
~~~

區域網路的直接連線範例使用 0.0.0.0，請僅在可信任、隔離網路使用。Flask 與 ZeroMQ 傳輸沒有內建登入或 TLS，不應開放到公共網際網路。也可將 Pi 服務綁定 127.0.0.1，透過 SSH 轉送：

~~~bash
ssh -L 5000:127.0.0.1:5000 -L 5555:127.0.0.1:5555 <Pi帳號>@<Pi_IP>
~~~

使用 SSH 轉送時，Pi 使用預設 loopback 位址，Mac sender 的 --host 設為 127.0.0.1，瀏覽器開啟 http://127.0.0.1:5000。

## 8. 影像辨識與疲勞判定

### EAR 眼睛長寬比（Eye Aspect Ratio）

使用 LBF 人臉 68 點特徵中的左右眼特徵點（索引 36–41、42–47）。以兩眼的 EAR 平均值進行判斷：

~~~text
EAR = (||P2 − P6|| + ||P3 − P5||) / (2 × ||P1 − P4||)
~~~

眼睛閉合時，垂直距離縮短，EAR 隨之下降。當 EAR 低於設定閾值且連續達 2 秒，發出持續閉眼警示並記錄事件。

### MAR 嘴巴長寬比（Mouth Aspect Ratio）

使用嘴巴內唇特徵點（索引 60、61、63、64、65、67），計算垂直距離與水平距離的比例：

~~~text
MAR = (||M2 − M6|| + ||M3 − M5||) / (2 × ||M1 − M4||)
~~~

MAR 高於閾值且持續超過設定時間，記錄疑似哈欠。當 5 分鐘內累計至少 3 次哈欠，判定為頻繁打哈欠。

### YOLO 手機辨識

使用 YOLOv8n COCO ONNX 模型，辨識 cell phone（class 67），信心值至少 0.45，並持續取得有效的手機辨識結果至少 2 秒時記錄事件。手機出現在影像中只表示可能存在分心風險，不能確認駕駛正在使用手機。

### 風險等級

| 等級 | 判定條件 |
| --- | --- |
| Level 0 | 正常監測，未觸發下列條件 |
| Level 1 | 頻繁打哈欠、臉部追蹤中斷或辨識暫無結果 |
| Level 2 | 持續偵測到手機 |
| Level 3 | 持續閉眼達 2 秒 |

單次疑似哈欠會記錄事件，頻繁哈欠才觸發對應的 Level 1 判定。多種條件同時出現時，優先顯示較高風險。觀測中斷會使持續時間重新計算，影像或模型異常時顯示監測狀態。每段連續事件只計算一次。

### 個人化辨識調整

不同臉型、眼鏡、光線及攝影機角度會影響 EAR 與 MAR。請在停車或實驗環境觀察正常睜眼、閉眼、閉嘴與打哈欠時的數值，再調整 .env。

可用下列數值作為校正起點（非通用標準，需依使用者實測）：

~~~dotenv
EAR_THRESHOLD=0.24
CLOSED_SECONDS=2.0
MAR_THRESHOLD=0.30
YAWN_SECONDS=1.0
YOLO_INTERVAL=1.0
~~~

若 Pi 的 YOLO 推論負載過高，可嘗試增加 YOLO_INTERVAL 至 2 秒。降低 MAR 閾值可能把說話判定為哈欠，提高 EAR 閾值則可能把瞇眼判定為閉眼，因此須依實際觀測校正。

## 9. Gemini AI Agent Function Calling

Gemini Agent 使用 google-genai SDK，透過三項唯讀工具取得資訊。

| Function Calling 工具 | 功能 |
| --- | --- |
| driver_status | 取得當前 EAR、MAR、風險等級、手機狀態與事件次數 |
| sensor_data | 取得 DHT11 溫度、濕度及感測器狀態 |
| fatigue_events | 取得最近 15 筆事件資料 |

~~~mermaid
flowchart LR
    A["啟動 / 新事件 / 重新分析"] --> B["Gemini Agent"]
    B --> C["唯讀 Function Calling"]
    C --> D["即時狀態、DHT11、SQLite"]
    D --> B
    B --> E["繁體中文風險分析與休息建議"]
~~~

啟用 --enable-agent 且有有效金鑰時，Agent 會呼叫 Gemini API；首次啟動、新事件或網頁點選重新分析時可要求分析，分析間隔至少約 15 秒。Gemini 不接收攝影機影像。API 不可用時回退本地規則分析，風險判定與事件統計仍正常執行。

使用 Gemini 會將相關數值與事件資料傳至 Google，請取得測試參與者同意並留意帳號配額及費用。

## 10. 多執行緒設計

| 執行工作 | 主要功能 |
| --- | --- |
| camera | 即時影像接收、人臉特徵及 EAR/MAR，事件判定 |
| yolo | 手機模型推論 |
| sensor | DHT11 感測資料 |
| db | SQLite 事件佇列與非同步寫入 |
| agent | Gemini 或本地規則分析 |
| zmq | 選配即時狀態發布 |
| Flask request threads | HTTP 請求、網頁與 MJPEG |

透過共享狀態管理及事件 Queue，避免資料庫寫入或 Gemini API 等作業阻塞即時風險判定。

## 11. SQLite 事件紀錄

資料庫路徑為 data/events.db，首次執行自動建立。主要事件類型如下：

| kind | 說明 |
| --- | --- |
| eyes_closed | 持續閉眼 |
| yawn | 疑似打哈欠 |
| frequent_yawn | 頻繁打哈欠 |
| phone_present | 持續偵測到手機 |

events 資料表包含事件 ID、寫入時間、工作階段 session、事件類型 kind、事件數值 value、EAR、MAR、溫度與濕度等欄位。真實監測事件的 simulation 欄位為 0。網頁事件次數是本次工作階段統計，歷史事件保留於 SQLite；頻繁哈欠屬於衍生事件，不能與哈欠次數直接相加為獨立疲勞次數。

查詢事件次數：

~~~bash
./.venv/bin/python -c "import sqlite3; db=sqlite3.connect('data/events.db'); print(db.execute('SELECT kind, COUNT(*) FROM events WHERE simulation=0 GROUP BY kind').fetchall()); db.close()"
~~~

## 12. Flask API 與 ZeroMQ

| HTTP 方法 | 路徑 | 用途 |
| --- | --- | --- |
| GET | / | 即時監控網頁 |
| GET | /video_feed | MJPEG 即時影像 |
| GET | /api/status | 即時狀態 JSON |
| GET | /api/events | 最近最多 100 筆事件 |
| POST | /api/analyze | 要求 Agent 進行分析 |

~~~bash
curl http://127.0.0.1:5000/api/status
curl http://127.0.0.1:5000/api/events
curl -X POST http://127.0.0.1:5000/api/analyze -H 'Content-Type: application/json' -d '{}'
~~~

| Port | 協定 | 用途 |
| ---: | --- | --- |
| 5000 | HTTP | Flask 網頁與 API |
| 5555 | ZeroMQ PUSH/PULL | JPEG 攝影機畫面傳輸 |
| 5556 | ZeroMQ PUB/SUB | 選配狀態遙測 |

ZeroMQ 狀態發布需於主程式加上 --telemetry，才會每約 0.5 秒發布 driver.status 主題。另開 Pi 終端機訂閱：

~~~bash
./.venv/bin/python main.py --subscribe tcp://127.0.0.1:5556
~~~

狀態遙測與攝影機傳輸是獨立功能。

## 13. 測試與常見問題

| 問題 | 排查方法 |
| --- | --- |
| externally-managed-environment | 使用虛擬環境及 ./.venv/bin/python -m pip 安裝套件 |
| ModuleNotFoundError: zmq | 在目前虛擬環境安裝 requirements-sender.txt 或 requirements.txt |
| Mac 無法開啟攝影機 | 確認攝影機權限、關閉占用程式，嘗試 --camera 1 |
| 網頁無法連線 | 確認 Pi IP、Flask 是否運行及 TCP 5000 |
| 網頁等待攝影機 | 確認 Mac sender、Pi IP 及 TCP 5555 |
| cv2.face 不存在 | 安裝與當前 Python 相容的 OpenCV contrib |
| 模型缺失 | 確認 models 目錄中有正確的 lbfmodel.yaml 及 yolov8n.onnx |
| 閉眼或哈欠無法觸發 | 確認人臉有效、影像流暢及 EAR/MAR 閾值 |
| DHT11 讀取失敗 | 核對 GPIO4、3.3V、GND、感測器套件及權限 |
| Gemini 404 | 確認 GEMINI_MODEL 是該 API Key 可使用的模型 |
| 瀏覽器開啟 5555 顯示錯誤 | 5555 是 ZeroMQ 影像傳輸端口；網頁使用 5000 |

Pi 端診斷：

~~~bash
ss -ltnp | grep -E ':5000|:5555|:5556'
curl http://127.0.0.1:5000/api/status
./.venv/bin/python main.py --check
~~~

### 功能驗證方式

在實驗室或停車環境，使用真實攝影機確認即時畫面、人臉追蹤、持續閉眼、打哈欠、手機辨識、DHT11 數值、SQLite 事件與 Gemini 工具呼叫等功能。若提供 tests/ 測試資料夾，可另外執行：

~~~bash
./.venv/bin/python -m unittest discover -s tests -v
./.venv/bin/python tests/test_project.py --tcp
~~~

## 14. GitHub 提交注意事項

提交專案原始碼、templates、requirements、README、WIRING、.env.example 及 .gitignore。個人 .env、.venv、__pycache__、資料庫及未確認授權的模型權重不要提交。API Key 由各使用者自行設定。

## 15. 使用限制

本專案為 AIoT 課程研究原型。辨識結果可能受光線、角度、眼鏡、模型與網路狀況影響，不能保證避免疲勞或交通事故，亦尚未通過車用安全驗證。請勿在實際駕駛中操作監控網頁或進行刻意閉眼及手機測試。

## 參考資料

- [OpenCV Facemark](https://docs.opencv.org/4.12.0/d7/dec/tutorial_facemark_usage.html)
- [Ultralytics YOLO Model Export](https://docs.ultralytics.com/modes/export/)
- [Gemini Function Calling](https://ai.google.dev/gemini-api/docs/function-calling)
- [PyZMQ](https://pyzmq.readthedocs.io/)

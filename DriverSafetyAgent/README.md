# AI 駕駛疲勞與分心偵測系統（DriverSafetyAgent）

**Raspberry Pi 4｜Computer Vision｜AIoT｜Gemini AI Agent**

Raspberry Pi 4 駕駛疲勞與分心偵測研究原型。攝影機接在 Mac / Windows 電腦，OpenCV 擷取即時畫面，ZeroMQ 傳送 JPEG 影像到 Pi；Pi 執行 EAR/MAR、YOLO、DHT11（選配）、SQLite、Flask、Gemini。**本版沒有任何虛擬情境或自動產生的疲勞事件。**

> 請在實驗室或停車環境測試，不能當作正式車用安全設備。不要在實際駕駛中操作網頁或故意閉眼。


## 目錄

- [專案檔案結構](#專案檔案結構)
- [系統架構](#1-架構)
- [Raspberry Pi 安裝](#2-raspberry-pi-端安裝debian-trixie--raspberry-pi-os-64-bit)
- [首次啟動](#3-第一次啟動只有真實影像不需要模型或感測器)
- [完整辨識與 AI Agent](#4-開啟完整辨識)
- [辨識規則](#5-辨識與警示規則)
- [常見問題](#6-常見問題)
- [測試](#7-測試)
- [設定與校正](#8-環境變數與辨識校正)
- [DHT11 接線](#9-dht11-接線說明)
- [多執行緒、資料庫與 API](#10-多執行緒資料庫與-api)
- [Gemini Function Calling](#11-gemini-ai-agent-function-calling)
- [GitHub 與助教測試](#12-github-與助教測試)
- [測試結果與限制](#13-測試結果與限制)

## 專案檔案結構

~~~text
DriverSafetyAgent/
├── main.py
├── vision.py
├── agent.py
├── camera_sender.py
├── templates/
│   └── index.html
├── models/
│   ├── lbfmodel.yaml       # 自行下載
│   └── yolov8n.onnx        # 自行匯出或複製
├── data/
│   └── events.db           # 執行後自動建立
├── requirements.txt
├── requirements-agent.txt
├── requirements-hardware.txt
├── requirements-sender.txt
├── .env.example            # 可公開設定範本
├── .env                    # 自行建立，不提交 Git
├── .gitignore
├── README.md
├── WIRING.md
├── TEST_REPORT.md          # 選配，測試紀錄
└── tests/                  # 選配，測試程式
    └── test_project.py
~~~

四支主要 Python 程式即可執行；測試資料夾不屬於正常運行所需的模組。若自行刪除測試程式，請略過測試指令。

| 檔案 | 負責功能 |
|---|---|
| main.py | .env 設定、共享狀態、SQLite、DHT11、Flask、ZeroMQ 狀態遙測、執行緒 |
| vision.py | ZeroMQ 攝影機接收、EAR/MAR 計算與事件規則、LBF、YOLO 手機辨識、影像標註 |
| camera_sender.py | 電腦攝影機擷取、JPEG 傳輸、選配 ONNX 匯出 |
| agent.py | Gemini Function Calling 和本地分析 |
| templates/index.html | 整合 HTML、CSS、JavaScript 的即時監控網頁 |
| tests/test_project.py | 測試（不必在正常啟動時執行） |

沒有恢復 LED 或蜂鳴器，也沒有移除 DHT11、辨識功能、事件、網頁或 Gemini Agent。原本 .env 門檻、模型路徑、SQLite schema、Flask API 及啟動指令相容。

### 從舊版更新

備份 .env、.venv、models/、data/；覆蓋新版四支 Python、templates/index.html 和其他新版檔案後，只移除下列已整併的舊檔案：

```text
config.py             → main.py
state.py              → main.py
database.py           → main.py
hardware.py           → main.py
telemetry.py          → main.py
app.py                → main.py
fatigue_detector.py   → vision.py
camera_receiver.py    → vision.py
scripts/check_pi.py   → main.py --check
scripts/subscriber.py → main.py --subscribe
scripts/export_yolo.py→ camera_sender.py --export-yolo
static/style.css      → templates/index.html
static/dashboard.js   → templates/index.html
tests/test_core.py    → tests/test_project.py
tests/integration_smoke.py → tests/test_project.py
```

Git 專案從 DriverSafetyAgent 目錄執行以下命令只清除舊版已追蹤程式（請先提交或備份個人修改）：

```bash
git rm --ignore-unmatch config.py state.py database.py hardware.py telemetry.py app.py fatigue_detector.py camera_receiver.py scripts/check_pi.py scripts/subscriber.py scripts/export_yolo.py static/style.css static/dashboard.js tests/test_core.py tests/integration_smoke.py
```

新版不包含金鑰、模型及個人資料，且不會自動上傳到 GitHub。


## 1. 架構

```mermaid
flowchart LR
PC[電腦 Webcam / OpenCV] -->|ZeroMQ JPEG 5555| PI[Pi 影像接收]
PI --> V[EAR/MAR 與 YOLO]
V --> W[網頁風險警示]
W --> F
S[DHT11 溫濕度] --> F
V --> DB[SQLite 事件]
V --> F[Flask 5000 MJPEG]
DB --> A[Gemini Function Calling]
A --> F
F --> B[電腦瀏覽器]
```

預設遠端攝影機；可指定 --local-camera 使用連在 Pi 的 UVC USB 攝影機。--camera-only 仍是**實際攝影機畫面**，只是關閉辨識，用於先測網路與影像。所有模式皆不產生虛擬影像或事件。

## 2. Raspberry Pi 端安裝（Debian trixie / Raspberry Pi OS 64-bit）

解壓縮到新目錄，不要覆蓋舊專案的 .env、模型或資料庫。保留原本模型，可從舊 models/ 複製兩個檔案；原來 data/events.db 也可複製，這版僅顯示實際事件。

```bash
cd DriverSafetyAgent
sudo apt update
sudo apt install -y python3-full python3-venv python3-pip python3-opencv python3-numpy opencv-data
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
hostname -I
```

如已有啟用的相容 venv 與套件，可沿用；不要使用 --break-system-packages。Pi 需具備 cv2.face 的 OpenCV contrib（若原本的 venv 已安裝相容的 opencv-contrib-python-headless，可直接保留）。避免同時安裝多個 pip OpenCV 套件。

確認目前 venv 的 OpenCV 功能：

~~~bash
./.venv/bin/python -c "import cv2; print(cv2.__version__); print(cv2.__file__); print(hasattr(cv2, 'face'))"
~~~

若最後顯示 False，先確認沒有多個 pip OpenCV 套件互相覆蓋，再在 Pi 的 venv 安裝 contrib 版本：

~~~bash
./.venv/bin/python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
./.venv/bin/python -m pip install --only-binary=:all: "opencv-contrib-python-headless>=4.10,<5"
./.venv/bin/python -c "import cv2; print(cv2.face.createFacemarkLBF)"
~~~

若 wheel 不支援目前 Python/CPU，需改用有相容 contrib 套件的 Python 環境，或自行編譯 OpenCV contrib；單靠安裝一般 opencv-python 不會提供 LBF。上述指令不修改 Debian 系統 Python。

## 3. 第一次啟動：只有真實影像，不需要模型或感測器

### Raspberry Pi 端（先執行）

```bash
source .venv/bin/activate
python main.py --camera-only --remote-camera --host 0.0.0.0 --camera-bind tcp://0.0.0.0:5555
```

網頁服務 5000、影像接收 5555。保持終端機執行。

### 電腦端（另開終端機，在 Mac / Windows 而不是 SSH 到 Pi）

把此專案解壓到電腦。Mac/Linux：

```bash
cd DriverSafetyAgent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sender.txt
python camera_sender.py --host 172.20.10.12 --camera 0 --fps 15 --preview
```

Windows PowerShell：

```powershell
cd DriverSafetyAgent
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-sender.txt
python camera_sender.py --host 172.20.10.12 --camera 0 --fps 15 --preview
```

把 172.20.10.12 換成你執行 hostname -I 所查到的 Pi IP。Mac 如詢問終端機/IDE 攝影機存取權限，需允許；若無畫面，關閉其他攝影機應用、檢查系統設定→隱私權與安全性→攝影機，或改 --camera 1。--preview 可選，它會開啟電腦端本機畫面，按 Q 或 Ctrl+C 停止；不指定就只傳影像。

最後瀏覽器開啟 http://172.20.10.12:5000 。網頁會顯示接收到的**真實攝影機畫面**。若未收到影像，顯示等待狀態而非虛擬人臉；中斷時隱藏舊畫面，停止以舊數值判定。

**網路安全**：以上 0.0.0.0 命令只適合受信任的隔離 LAN／個人熱點。ZeroMQ JPEG 與 Flask 皆無內建登入或 TLS，影像未加密，請勿對外網公開或開放路由器 Port forwarding。推薦改用 SSH 轉送（在電腦端執行）：

```bash
ssh -L 5000:127.0.0.1:5000 -L 5555:127.0.0.1:5555 <Pi帳號>@172.20.10.12
```

Pi 端改用預設 loopback：python main.py --camera-only；電腦 sender 改 --host 127.0.0.1；瀏覽器開 http://127.0.0.1:5000。保持 SSH 連線。

## 4. 開啟完整辨識

### 模型準備（Pi）

```bash
mkdir -p models
curl -fL 'https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml' -o models/lbfmodel.yaml
```

YOLOv8n 在桌機獨立 venv 匯出，不需在 Pi 安裝 PyTorch。桌機在此專案目錄執行：

```bash
python -m pip install ultralytics onnx
python camera_sender.py --export-yolo
scp yolov8n.onnx n97141093@172.20.10.12:~/lab/MCAS-2026-IOT/DriverSafetyAgent/models/
```

須為 YOLOv8n COCO 320×320 ONNX，opset 12、固定輸入、不內建 NMS，COCO 手機 class 67；非其他模型任意改名。模型權重未附在 ZIP，請確認各自授權與用途。LBF 使用 OpenCV 68 點特徵。若模型載入失敗，仍顯示真實畫面，但缺失的辨識功能會顯示故障，不會用虛擬數值取代。

### 啟動完整辨識（不需警示硬體）

停止 Pi 上的 camera-only 程式，再執行：

```bash
python main.py --remote-camera --host 0.0.0.0 --camera-bind tcp://0.0.0.0:5555
```

電腦端 sender 不需要改變，可保持執行。

### 日常完整執行指令（Mac + Pi + DHT11 + Gemini）

以下假設已完成套件、兩個模型、DHT11 接線及 .env 設定。先在 Raspberry Pi 的終端機執行：

~~~bash
cd ~/lab/MCAS-2026-IOT/DriverSafetyAgent
source .venv/bin/activate
./.venv/bin/python main.py \
  --remote-camera \
  --dht \
  --enable-agent \
  --host 0.0.0.0 \
  --port 5000 \
  --camera-bind tcp://0.0.0.0:5555
~~~

接著在 Mac 本機（不能是 Remote SSH 的 Pi 終端機）開另一個終端機，進入 Mac 上實際存放的 DriverSafetyAgent 資料夾，再執行：

~~~bash
source .venv/bin/activate
./.venv/bin/python camera_sender.py \
  --host 172.20.10.12 \
  --port 5555 \
  --camera 0 \
  --fps 15 \
  --preview
~~~

Mac 顯示 Camera open. Sending live frames 表示相機已開啟並開始嘗試傳輸；還需透過 Pi 網頁確認收到新畫面。瀏覽器開啟 **http://172.20.10.12:5000**。若 IP 已改變，以 Pi 的 hostname -I 結果替換。停止時分別按 Ctrl+C。沒有接 DHT11 就移除 --dht；不要使用 Gemini 就移除 --enable-agent。

本版已移除 LED 與蜂鳴器所有程式與腳位，無須安裝 gpiozero 或配置警示輸出；風險等級透過 Flask 網頁顯示。舊版的 --no-gpio 參數為相容舊指令保留，已無作用。DHT11 仍可透過 --dht 啟用。

### 啟用 DHT11 溫濕度監測（選配）

先斷電，依 WIRING.md 接好 DHT11，確認 BCM4（實體 Pin 7）及電源接線。

```bash
source .venv/bin/activate
python -m pip install -r requirements-hardware.txt
python main.py --remote-camera --dht --host 0.0.0.0 --camera-bind tcp://0.0.0.0:5555
```

若 DHT11 未接或讀取失敗，溫濕度欄位顯示未知，影像/辨識系統仍繼續運作。未指定 --dht 不會初始化感測器。

### Gemini LLM

```bash
python -m pip install -r requirements-agent.txt
nano .env
```

填入 GEMINI_API_KEY 與帳號可使用的 GEMINI_MODEL（預設 gemini-2.5-flash）。啟動：

```bash
python main.py --remote-camera --enable-agent --host 0.0.0.0 --camera-bind tcp://0.0.0.0:5555
```

Gemini 使用唯讀 Function Calling 取得即時狀態、DHT11 數值及歷史事件，不傳送攝影機影像；只有明確啟用且有金鑰才呼叫 API。網路錯誤或無工具呼叫會回退本地分析，警示規則不依賴 LLM。金鑰不應提交 GitHub。API 可用性及費用取決於帳號和模型。

選配 DHT11：安裝 requirements-hardware.txt，加 --dht；ZeroMQ 數值遙測：加 --telemetry（5556 port，與 5555 攝影機不同）。不啟用時沒有假造溫濕度或事件。詳見 WIRING.md。

## 5. 辨識與警示規則

| 條件 | 初始閾值 | 行為 |
|---|---|---|
| EAR | < 0.20 | 開始閉眼計時，以單調時鐘計算 |
| 持續閉眼 | ≥ 2 秒 | Level 3 網頁紅色高風險，每段只計一次 |
| MAR | > 0.60 且 ≥ 1.5 秒 | 疑似打哈欠紀錄 |
| 頻繁打哈欠 | 5 分鐘 3 次 | Level 1 網頁黃色警示 |
| YOLO COCO 手機 | confidence ≥ 0.45 持續有效結果 ≥ 2 秒 | Level 2 網頁橘色警示 |
| 臉部追蹤中斷或影像停更新 | 未知 | 顯示異常而非安全狀態 |

EAR = (距離(P2,P6)+距離(P3,P5))/(2×距離(P1,P4))；左右眼平均。閉眼觀測間隔超過 0.75 秒重置計時，影像監控超過 1.5 秒未更新顯示異常；手機結果超過 4 秒作廢。ZeroMQ 單張 JPEG 消息、CONFLATE 丟棄排隊舊幀；電腦 640×480、15 FPS、JPEG 75，實際 Pi 處理 FPS 依設備而異。無全域時鐘同步，不能測保證端對端延遲或車用可靠性。影像傳輸中斷時舊畫面隱藏；原高風險警示保留直到新影像可判斷。手機存在不代表使用手機；眼鏡、側臉、光線等可能造成誤判。

## 6. 常見問題

| 問題 | 排查 |
|---|---|
| Pi 沒有 /dev/video0 | 攝影機在電腦端，不需要 Pi 的 /dev/video0 |
| 網頁拒絕連線 | Pi 終端機維持程式、ss -ltnp、Port 5000、查 hostname -I |
| 網頁等待攝影機 | 電腦端 sender 是否運作、IP/5555、Pi 是否使用 --camera-bind tcp://0.0.0.0:5555 |
| 攝影機無法開啟 | Mac/Windows 設定攝影機權限、關閉占用、換 --camera 1 |
| 影片有畫面但無 EAR | 目前可能為 --camera-only，或 LBF 模型 / cv2.face 缺失 |
| DHT11 讀取失敗 | 核對 GPIO4 接線、感測器依賴與權限；不帶 --dht 可單獨測影像 |
| Port 占用 | 以 Ctrl+C 停止舊版程式，ss -ltnp 確認 |
| venv externally-managed | 使用 venv，不能 sudo pip |
| 仍看見舊的情境按鈕 | 停止舊 Flask，確認新目錄中的 main.py、重新整理瀏覽器 |

**5555 不是網頁連接埠**：VS Code 顯示 5555 可轉送不代表可以用瀏覽器開啟。localhost:5555 的 ERR_EMPTY_RESPONSE / ERR_INVALID_HTTP_RESPONSE 是因為它使用 ZeroMQ，而非 HTTP。網頁使用 5000；若未使用 SSH 轉送，Mac 不可用 localhost:5000 直接連到 Pi。

**Mac 出現 ModuleNotFoundError: zmq 或 externally-managed-environment**：若整個專案曾被移動、從垃圾桶取回或複製其他電腦的 .venv，虛擬環境可能已失效。先確認目前目錄不是垃圾桶，並在 Mac 本機重建 venv（保留舊環境備份）：

~~~bash
pwd
deactivate 2>/dev/null || true
if [ -d .venv ]; then mv .venv ".venv-backup-$(date +%Y%m%d-%H%M%S)"; fi
python3 -m venv .venv
source .venv/bin/activate
./.venv/bin/python -m pip install -r requirements-sender.txt
./.venv/bin/python -c "import zmq, cv2; print('OK')"
~~~

**Gemini 404**：模型名稱可能不在此 API Key 可用的模型清單中。請登入 [Google AI Studio](https://aistudio.google.com/) 確認可用模型，修改 .env 的 GEMINI_MODEL 並重啟。不要把 API Key 貼到公開 GitHub。網頁若顯示本地規則，不代表 Gemini 呼叫成功。

**Socket.IO 404**：本版使用 HTTP 輪詢及 MJPEG，不使用 Socket.IO；若仍出現舊版 /socket.io/ 請重新載入網頁並確認使用新版 templates/index.html。

Pi 端可執行：

```bash
ss -ltnp | grep -E ':5000|:5555'
curl http://127.0.0.1:5000/api/status
python main.py --check
```

## 7. 測試

```bash
python -m unittest discover -s tests -v
python tests/test_project.py --tcp
```

整合測試使用測試專用 JPEG 驗證傳輸、MJPEG 與中斷狀態，不是產品中的虛擬情境。詳見 TEST_REPORT.md。

參考：OpenCV Facemark https://docs.opencv.org/4.12.0/d7/dec/tutorial_facemark_usage.html ；Ultralytics export https://docs.ultralytics.com/modes/export/ ；Gemini Function Calling https://ai.google.dev/gemini-api/docs/function-calling 。


## 8. 環境變數與辨識校正

在 Raspberry Pi 的專案根目錄建立 .env（若已存在直接編輯，不要覆蓋金鑰）。

~~~bash
test -f .env || touch .env
nano .env
~~~

原始程式預設值如下，可複製到 .env；API Key 請在自己的 Pi 上填入。範例模型是程式的預設值，不保證所有帳號當下都能使用。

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

如果只在信任的區域網路測試，可將 WEB_HOST 設為 0.0.0.0、CAMERA_BIND 設為 tcp://0.0.0.0:5555，之後 Pi 的啟動指令可簡化為：

~~~bash
./.venv/bin/python main.py --remote-camera --dht --enable-agent
~~~

一般建議保留 loopback 預設值，必要時用前述命令列參數或 SSH tunnel。修改環境變數後須重啟程式。

### 閉眼與打哈欠偵測調整

EAR 使用 68 點人臉特徵中的左右眼（索引 36–41 及 42–47）；MAR 使用內唇特徵點（60、61、63、64、65、67）。兩者均採用垂直距離與水平距離比值。

~~~text
EAR = (||P2-P6|| + ||P3-P5||) / (2 × ||P1-P4||)
雙眼 EAR = (左眼 EAR + 右眼 EAR) / 2
MAR = (||M2-M6|| + ||M3-M5||) / (2 × ||M1-M4||)
~~~

在停車或實驗環境，以正常光源、正面單一人臉，觀察網頁的 EAR、MAR 與 closed_seconds：

1. 記錄正常睜眼及閉眼 EAR，選擇能區分兩者的閾值。
2. 若閉眼 EAR 仍高於 0.20，可小幅提高 EAR_THRESHOLD。
3. 記錄閉嘴、正常說話、打哈欠時的 MAR；若實際打哈欠未超過 0.60，可降低 MAR_THRESHOLD。
4. 確認 face_valid 為 true；若臉部中斷或觀測間隔超過 0.75 秒，持續計時會重置。
5. CLOSED_SECONDS 保持 2.0；避免把正常眨眼誤判為疲勞。

可以先嘗試以下校正值，再依本人數據調整。這是調校起點，不是已驗證的通用最佳值：

~~~dotenv
EAR_THRESHOLD=0.24
CLOSED_SECONDS=2.0
MAR_THRESHOLD=0.30
YAWN_SECONDS=1.0
YOLO_INTERVAL=1.0
~~~

如果 Pi 推論負荷過高，可試 YOLO_INTERVAL=2.0；此值必須大於 0 且小於 4 秒。降低 MAR 閾值可能讓說話也被算成哈欠，提高 EAR 閾值可能讓瞇眼也被算成閉眼。

在 Pi 另開終端機，讀取即時資料（每半秒）：

~~~bash
while true; do
  curl -fsS http://127.0.0.1:5000/api/status | ./.venv/bin/python -c 'import json,sys; d=json.load(sys.stdin); print({k:d.get(k) for k in ("ear","mar","closed_seconds","face_valid","fps","level","reason","phone")})'
  sleep 0.5
done
~~~

手機模型 class 67 為 cell phone，顯示手機只表示畫面內有手機，不能確認駕駛是否正在操作。YOLO 與閉眼、哈欠為不同偵測途徑。

## 9. DHT11 接線說明

本版已移除所有 LED 及蜂鳴器輸出控制，警示僅顯示在 Flask 網頁。若已有舊版硬體接線，請先斷電再拔除。現在僅剩選配 DHT11 使用 GPIO。

| DHT11 | BCM | 實體 Pin | 接線 |
|---|---:|---:|---|
| VCC | — | 1 | 3.3V，先核對模組規格 |
| DATA / OUT | GPIO4 | 7 | 裸感測器 DATA 與 3.3V 間約 4.7–10kΩ 上拉 |
| GND | — | 9 | GND |
| NC（若有） | — | — | 不接 |

實體腳位與 BCM 數字不同。確認模組上的標示，不要按照線色猜測接線，勿將 5V 訊號接入 GPIO。若模組需要其他供電規格，請依其資料表選擇相容電路，不可將 5V 回灌 GPIO。

```text
Pin 1  (3.3V) ───── VCC
Pin 7  (GPIO4) ──── DATA ─── 10kΩ ─── 3.3V（裸感測器）
Pin 9  (GND)  ───── GND
```

在 Pi 專案環境中安裝：

```bash
python -m pip install -r requirements-hardware.txt
python main.py --remote-camera --dht --enable-agent --host 0.0.0.0 --camera-bind tcp://0.0.0.0:5555
```

若不加 --dht，完全不需要任何實體 GPIO 接線。此專案為課程研究原型，不應當作正式車用安全裝置。


感測器使用 BCM GPIO4（實體腳位 7），每約 3 秒讀取一次攝氏溫度及相對濕度。未啟用或讀取失敗時，網頁顯示無資料，程式不製造虛擬數值。

## 10. 多執行緒、資料庫與 API

### 多執行緒

| 執行工作 | 程式 | 用途 |
|---|---|---|
| 主執行緒與 Flask request threads | main.py | 啟動服務、處理 HTTP 請求、資源關閉 |
| camera | vision.py | 擷取或接收影像、人臉特徵與 EAR/MAR、規則判斷 |
| yolo | vision.py | 獨立手機模型推論 |
| db | main.py | 從事件佇列非同步寫入 SQLite |
| sensor（選配） | main.py | DHT11 感測器讀取 |
| agent | agent.py | Gemini 或本地建議分析 |
| zmq（選配） | main.py | 發布 JSON 即時狀態 |

共享狀態由 State 管理；事件透過 Queue 寫入資料庫。即時風險判定先於資料庫寫入及 LLM 呼叫，避免網路或 API 回應時間阻塞警示。

### SQLite

預設路徑 data/events.db，首次啟動自動建立，使用 WAL 模式。events 資料表包含：

| 欄位 | 用途 |
|---|---|
| id | 事件流水號 |
| timestamp | UTC 事件寫入時間 |
| session | 每次啟動產生的工作階段 ID |
| simulation | 舊版資料相容欄位，新紀錄為 0 |
| kind | 事件類型 |
| value | 持續秒數，或頻繁哈欠次數 |
| ear / mar | 當時眼睛與嘴巴長寬比 |
| temperature / humidity | 當時 DHT11 溫度與濕度，可為空值 |

事件類型：eyes_closed（持續閉眼）、yawn（疑似哈欠）、frequent_yawn（頻繁哈欠）、phone_present（持續偵測到手機）。同一連續事件僅記錄一次。網頁即時次數為當次工作階段，歷史事件可跨重啟保存。頻繁哈欠是由多次哈欠衍生的事件，不應把兩種計數直接相加當成獨立疲勞次數。

查詢資料庫：

~~~bash
./.venv/bin/python -c "import sqlite3; db=sqlite3.connect('data/events.db'); print(db.execute('SELECT kind, COUNT(*) FROM events WHERE simulation=0 GROUP BY kind').fetchall()); db.close()"
~~~

### Flask API 與連接埠

| 方法 | 路徑 | 功能 |
|---|---|---|
| GET | / | 即時監控網頁 |
| GET | /video_feed | MJPEG 即時影像 |
| GET | /api/status | JSON 即時監控狀態 |
| GET | /api/events | 最近最多 100 筆真實事件 |
| POST | /api/analyze | 要求 Agent 進行分析 |

~~~bash
curl http://127.0.0.1:5000/api/events
curl -X POST http://127.0.0.1:5000/api/analyze -H 'Content-Type: application/json' -d '{}'
~~~

| Port | 通訊協定 | 用途 |
|---|---|---|
| 5000 | HTTP | Flask 網頁及 API |
| 5555 | ZeroMQ PUSH/PULL | 遠端攝影機 JPEG 傳輸 |
| 5556 | ZeroMQ PUB/SUB | 選配 JSON 狀態發布 |

如需示範 PUB/SUB，在 Pi 主程式啟動指令額外加上 --telemetry，另開 Pi 終端機執行：

~~~bash
./.venv/bin/python main.py --subscribe tcp://127.0.0.1:5556
~~~

發布 topic 為 driver.status，每約 0.5 秒發布一次。此功能與影像傳輸互相獨立。

## 11. Gemini AI Agent Function Calling

LLM 位於 agent.py，使用 google-genai SDK 與 Gemini API。請至 [Google AI Studio](https://aistudio.google.com/apikey) 自行取得 API Key，在 Pi 的 .env 填寫；API Key 不寫入 Python 程式。

~~~bash
./.venv/bin/python -m pip install -r requirements-agent.txt
nano .env
~~~

~~~dotenv
GEMINI_API_KEY=填入自己的金鑰
GEMINI_MODEL=gemini-2.5-flash
~~~

若指定模型不可用，請改成帳號可以用的模型，不需修改 Python。必須加 --enable-agent 才允許 API 呼叫。初次啟動、新事件或點選網頁分析按鈕時會要求分析，分析間隔至少約 15 秒。

| Function Calling 工具 | 讀取資料 |
|---|---|
| driver_status | 即時 EAR、MAR、風險等級、疲勞事件次數 |
| sensor_data | 溫濕度與感測器狀態 |
| fatigue_events | 最近 15 筆歷史事件 |

Gemini 根據工具取得的監測資料，輸出繁體中文分析與休息建議。工具僅能讀取資料，不控制 GPIO、不改動判定閾值，也不傳送攝影機影像。若缺少金鑰、API 故障、模型 404 或未完成工具呼叫，系統回退本地規則分析。即時警示完全由 EAR、MAR、YOLO 與程式規則決定。

注意：Gemini 啟用時會把相關數值及事件資料傳輸至 Google；請取得測試參與者同意並注意帳號配額及費用。

## 12. GitHub 與助教測試

### 下載專案

首次取得：

~~~bash
git clone https://github.com/n97141093-maker/MCAS-2026-IOT.git
cd MCAS-2026-IOT/DriverSafetyAgent
~~~

若已下載：

~~~bash
cd ~/lab/MCAS-2026-IOT
git status
git pull --ff-only
cd DriverSafetyAgent
~~~

若 git pull 顯示版本分歧或有尚未提交的修改，請先備份或提交個人變更，再決定合併方式，不要直接強制覆蓋。Mac 與 Pi 各自建立自己的 .venv；不可互相複製。

### 助教如何測試

1. 下載專案並依本文件建立虛擬環境。
2. 下載 LBF 權重及匯出 YOLO ONNX 模型。
3. 若需要 Gemini，使用助教自己的 API Key 建立 .env；不要使用作者的私人金鑰。
4. 若無 API Key，可不加 --enable-agent，所有本地辨識、網頁與 SQLite 功能仍可測試。
5. 若無 DHT11，可不加 --dht，溫濕度顯示未知。
6. 使用實際攝影機做閉眼、哈欠及手機測試。

建議提交四支 Python 程式、templates、requirements、README、WIRING、.env.example 及 .gitignore。保留 models/ 與 data/ 的 .gitkeep；權重及資料庫自行準備。

以下不應上傳：.env（私人金鑰）、.venv、__pycache__、個人事件資料庫，以及未確認授權的模型權重。若 .env 曾被提交，除了停止追蹤，也應立即撤銷並更新已暴露的 API Key。

## 13. 測試結果與限制

測試環境：Linux x86_64 Python 3.12、OpenCV 4.14 headless、pyzmq。不是實際 Raspberry Pi 或 Mac webcam。

| 項目 | 結果 |
|---|---|
| Python compileall | PASS |
| 9 項單元/整合測試（EAR/MAR、閉眼時間/去重、哈欠、手機、SQLite、Flask、Gemini mock、DHT11 mock、ZeroMQ JPEG） | PASS |
| Flask HTML 內嵌 CSS/JS、風險/歷史 API 和 MJPEG | PASS |
| 影像斷線/恢復、無模擬情境或假造事件 | PASS |
| 新版 CLI --check、--subscribe、--export-yolo 定義 | PASS（命令參數測試，另需環境驗證） |

命令：python -m unittest discover -s tests -v。

未實機驗證：Raspberry Pi 上的 DHT11、Mac 到 Pi TCP、YOLO/LBF 權重與真實辨識效能、Gemini 真實 API、完整瀏覽器視覺驗收。前版測試環境限制 ZeroMQ IPC/TCP；新版使用 inproc 整合測試，請在自己的 Pi 執行 python tests/test_project.py --tcp 驗證 TCP。模型及 API 金鑰未附。本版僅網頁警示，不可視為已通過車用安全驗證。


### 實際展示檢查清單

- [ ] Mac 開啟真實攝影機並傳送影像。
- [ ] Pi 網頁顯示持續更新的畫面、FPS 與人臉辨識狀態。
- [ ] 持續閉眼兩秒後，網頁出現 Level 3 並新增一筆事件。
- [ ] 疑似打哈欠超過設定時間，增加哈欠次數。
- [ ] 五分鐘內累計三次哈欠後，產生頻繁哈欠事件。
- [ ] 手機持續出現在鏡頭，產生手機事件。
- [ ] DHT11（若啟用）顯示實際溫濕度。
- [ ] Gemini（若啟用）成功執行唯讀工具呼叫並回傳分析。
- [ ] 停止攝影機傳輸，確認網頁顯示中斷而非正常安全狀態。
- [ ] 重新啟動，確認 SQLite 歷史紀錄仍存在。

**注意：** 本專案沒有 LED、蜂鳴器、PERCLOS、頭部姿態或車輛控制功能，也沒有虛擬駕駛情境。現有模型及閾值受光線、鏡頭角度、配戴眼鏡、不同使用者及運算效能影響。此系統為學習與研究原型，尚未通過正式道路或車用安全驗證，請勿在行駛中進行閉眼或手機測試。

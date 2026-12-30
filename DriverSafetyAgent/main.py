"""Raspberry Pi service: configuration, state, SQLite, DHT11, telemetry and Flask."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import importlib
import json
import logging
import os
from pathlib import Path
import platform
import queue
import signal
import sqlite3
import sys
import threading
import time
import uuid

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, Response
from werkzeug.serving import make_server
import zmq

from vision import FatigueDetector, camera_loop, yolo_loop
from agent import agent_loop

# ========================================================
# 設定與 .env
# ========================================================
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

def env(name, default, cast=str):
    return cast(os.getenv(name, str(default)))

@dataclass(frozen=True)
class Config:
    ear: float = env("EAR_THRESHOLD", .20, float)
    closed_seconds: float = env("CLOSED_SECONDS", 2.0, float)
    mar: float = env("MAR_THRESHOLD", .60, float)
    yawn_seconds: float = env("YAWN_SECONDS", 1.5, float)
    yawn_window: float = 300.
    yawn_count: int = 3
    phone_seconds: float = 2.
    face_gap: float = 0.75
    phone_gap: float = 4.
    camera: int = env("CAMERA_INDEX", 0, int)
    camera_bind: str = env("CAMERA_BIND", "tcp://127.0.0.1:5555")
    width: int = 640
    height: int = 480
    yolo_interval: float = env("YOLO_INTERVAL", 1., float)
    phone_conf: float = .45
    landmark_model: Path = ROOT / env("LANDMARK_MODEL", "models/lbfmodel.yaml")
    yolo_model: Path = ROOT / env("YOLO_MODEL", "models/yolov8n.onnx")
    db: Path = ROOT / env("DB_PATH", "data/events.db")
    host: str = env("WEB_HOST", "127.0.0.1")
    port: int = env("WEB_PORT", 5000, int)
    zmq_address: str = env("ZMQ_ADDRESS", "tcp://127.0.0.1:5556")
    gemini_key: str = env("GEMINI_API_KEY", "")
    gemini_model: str = env("GEMINI_MODEL", "gemini-2.5-flash")
    dht: int = 4

    def validate(self):
        if not (0 < self.ear < 1 and 0 < self.mar < 2):
            raise ValueError("EAR/MAR threshold invalid")
        if min(self.closed_seconds,self.yawn_seconds,self.yolo_interval) <= 0:
            raise ValueError("Duration must be positive")
        if self.yolo_interval >= self.phone_gap:
            raise ValueError("YOLO_INTERVAL must be below phone_gap (4s)")
        if not 1 <= self.port <= 65535:
            raise ValueError("Invalid web port")


# ========================================================
# 共享即時狀態
# ========================================================
class State:
    def __init__(self, source="remote"):
        self.lock = threading.RLock()
        self.start = time.monotonic()
        self.frame = None
        self.frame_id = 0
        self.raw = None
        self.phone = (None, None, [])
        self.counts = Counter()
        self.values = dict(simulation=False, camera_source=source, ear=None, mar=None, face_valid=False,
            phone=None, level=1, reason="初始化", closed_seconds=0, phone_seconds=0,
            yawns_window=0, temperature=None, humidity=None, sensor_status="等待資料",
            camera_status="等待資料", landmark_status="等待初始化", yolo_status="等待資料",
            agent_status="等待分析", agent_text="", db_status="正常", zmq_status="初始化",
            fps=0, last_vision=None)

    def update(self, **kwargs):
        with self.lock: self.values.update(kwargs)

    def snapshot(self):
        with self.lock:
            s = dict(self.values)
            s["counts"] = dict(self.counts)
        s["duration"] = round(time.monotonic()-self.start,1)
        age = None if s["last_vision"] is None else time.monotonic()-s["last_vision"]
        s["vision_age"] = None if age is None else round(age,2)
        if age is None or age > 1.5:
            s["level"] = max(1,s["level"])
            s["reason"] = "影像監測未更新"
            s["face_valid"] = False
            s["ear"] = s["mar"] = s["phone"] = None
            s["closed_seconds"] = s["phone_seconds"] = s["fps"] = 0
        s.pop("last_vision",None)
        return s

    def event(self, kind):
        with self.lock: self.counts[kind] += 1

    def image(self, raw=None, jpeg=None, stamp=None):
        with self.lock:
            if raw is not None: self.raw = (time.monotonic() if stamp is None else stamp,raw)
            if jpeg is not None:
                self.frame = jpeg
                self.frame_id += 1

    def clear_raw(self):
        with self.lock:
            self.raw = None
            self.phone = (None,None,[])

    def get_raw(self):
        with self.lock: return self.raw

    def get_frame(self):
        with self.lock: return self.frame_id, self.frame

    def set_phone(self, detected, stamp, boxes):
        with self.lock: self.phone = (detected, stamp, boxes)

    def get_phone(self):
        with self.lock: return self.phone


# ========================================================
# SQLite 事件紀錄
# ========================================================
class Database:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, timestamp TEXT NOT NULL, session TEXT NOT NULL,
                simulation INTEGER NOT NULL, kind TEXT NOT NULL, value REAL NOT NULL,
                ear REAL, mar REAL, temperature REAL, humidity REAL)""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=3)

    def append(self, session, kind, value, snapshot):
        with self.connect() as db:
            db.execute("""INSERT INTO events(timestamp,session,simulation,kind,value,ear,mar,temperature,humidity)
                VALUES(?,?,?,?,?,?,?,?,?)""", (datetime.now(timezone.utc).isoformat(),session,
                int(snapshot["simulation"]),kind,value,snapshot["ear"],snapshot["mar"],
                snapshot["temperature"],snapshot["humidity"]))

    def recent(self, limit=50, simulation=None):
        limit = max(1,min(int(limit),200))
        with self.connect() as db:
            db.row_factory = sqlite3.Row
            if simulation is None:
                rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?",(limit,))
            else:
                rows = db.execute("SELECT * FROM events WHERE simulation=? ORDER BY id DESC LIMIT ?",(int(simulation),limit))
            return [dict(r) for r in rows]


# ========================================================
# DHT11 選配輸入
# ========================================================
def sensor_loop(state,cfg,stop):
    sensor = None
    try:
        import board
        import adafruit_dht
        sensor = adafruit_dht.DHT11(getattr(board,f"D{cfg.dht}"),use_pulseio=False)
        while not stop.is_set():
            try:
                t,h = (sensor.temperature,sensor.humidity)
                if t is None or h is None or not 0 <= h <= 100:
                    raise ValueError("Invalid sensor data")
                state.update(temperature=round(t,1),humidity=round(h,1),sensor_status="正常")
            except (RuntimeError,ValueError) as e:
                state.update(temperature=None,humidity=None,sensor_status=f"讀取失敗: {e}")
            stop.wait(3)
    except Exception as e:
        logging.exception("DHT11 initialization/read")
        state.update(temperature=None,humidity=None,sensor_status=f"感測器故障: {e}")
    finally:
        if sensor is not None:
            sensor.exit()


# ========================================================
# ZeroMQ 狀態遙測
# ========================================================
def publish_loop(state,cfg,stop):
    context=zmq.Context()
    sock=context.socket(zmq.PUB)
    sock.setsockopt(zmq.LINGER,0)
    sock.setsockopt(zmq.SNDHWM,10)
    try:
        sock.bind(cfg.zmq_address)
        state.update(zmq_status="正常")
        import json
        while not stop.is_set():
            sock.send_multipart([b"driver.status",json.dumps(state.snapshot(),ensure_ascii=False).encode()],flags=zmq.DONTWAIT)
            stop.wait(.5)
    except Exception as e:
        logging.exception("ZeroMQ"); state.update(zmq_status=f"傳輸失敗: {e}")
    finally:
        sock.close();context.term()


# ========================================================
# Flask 網頁及 API
# ========================================================
def create_app(state,db,requests,stop):
    app=Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"]=1024

    @app.after_request
    def privacy(response):
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["X-Frame-Options"]="DENY"
        return response

    @app.get("/")
    def index(): return render_template("index.html")

    @app.get("/api/status")
    def status(): return jsonify(state.snapshot())

    @app.get("/api/events")
    def events(): return jsonify(db.recent(100,state.snapshot()["simulation"]))

    @app.post("/api/analyze")
    def analyze():
        if not request.is_json: return jsonify(error="JSON required"),415
        requests.set()
        return jsonify(queued=True),202

    @app.get("/video_feed")
    def video():
        def frames():
            last=-1
            while not stop.is_set():
                i,frame=state.get_frame()
                if frame is not None and i!=last:
                    last=i
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+frame+b"\r\n"
                else: time.sleep(.05)
        return Response(frames(),mimetype="multipart/x-mixed-replace; boundary=frame")
    return app


# ========================================================
# 環境自檢 / 遙測訂閱（取代原 scripts/ 下工具）
# ========================================================
def check_environment(cfg):
    print(platform.platform(),platform.machine(),sys.version)
    for name in ("cv2","numpy","board","adafruit_dht","flask","zmq","google.genai"):
        try:
            m=importlib.import_module(name)
            print(name,"OK",getattr(m,"__version__",""))
            if name=="cv2":
                print("  cv2.face:",hasattr(m,"face"),"haarcascades:",getattr(getattr(m,"data",None),"haarcascades","/usr/share/opencv4/haarcascades"))
        except Exception as e:
            print(name,"FAIL/OPTIONAL",type(e).__name__,e)
    for path in (cfg.landmark_model,cfg.yolo_model):
        print(path,"OK" if path.is_file() else "MISSING")

def subscribe_status(address):
    ctx=zmq.Context()
    sock=ctx.socket(zmq.SUB)
    try:
        sock.setsockopt(zmq.LINGER,0)
        sock.setsockopt(zmq.SUBSCRIBE,b"driver.status")
        sock.connect(address)
        while True:
            topic,payload=sock.recv_multipart()
            data=json.loads(payload)
            print(json.dumps({k:data[k] for k in ("simulation","level","reason","ear","mar","counts")},ensure_ascii=False),flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        ctx.term()

# ========================================================
# 啟動服務與各執行緒
# ========================================================
def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--remote-camera",action="store_true",help="Computer webcam over ZeroMQ (default)")
    modes.add_argument("--local-camera",action="store_true",help="USB webcam attached to Pi")
    parser.add_argument("--real",action="store_true",help="Compatibility flag: all camera input is live")
    parser.add_argument("--camera-only",action="store_true",help="Real video preview without detection")
    parser.add_argument("--no-gpio",action="store_true",help=argparse.SUPPRESS)  # legacy compatibility; no physical output remains
    parser.add_argument("--camera-bind",help="ZeroMQ receiver endpoint, e.g. tcp://0.0.0.0:5555")
    parser.add_argument("--enable-agent",action="store_true",help="Allow outbound Gemini calls (numeric telemetry only)")
    parser.add_argument("--dht",action="store_true",help="Optional actual DHT11 sensor")
    parser.add_argument("--telemetry",action="store_true",help="Optional ZeroMQ PUB status stream")
    parser.add_argument("--check",action="store_true",help="Check dependencies and models without starting camera")
    parser.add_argument("--subscribe",nargs="?",const="",metavar="ADDRESS",help="Listen to the optional status stream without starting the server")
    parser.add_argument("--host")
    parser.add_argument("--port",type=int)
    parser.add_argument("--db",type=Path)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(threadName)s %(levelname)s %(message)s")
    cfg=Config()
    cfg=replace(cfg,**{k:v for k,v in dict(host=args.host,port=args.port,db=args.db,camera_bind=args.camera_bind).items() if v is not None})
    cfg.validate()
    if args.check:
        check_environment(cfg)
        return 0
    if args.subscribe is not None:
        subscribe_status(args.subscribe or cfg.zmq_address)
        return 0
    source="local" if args.local_camera else "remote"
    state=State(source); stop=threading.Event(); agent_requests=threading.Event()
    detector=FatigueDetector(cfg); db=Database(cfg.db); session=uuid.uuid4().hex
    state.update(session=session)
    events=queue.Queue(maxsize=500)

    def on_sample(ear,mar,phone,phone_at,now):
        result,new_events=detector.update(now,ear,mar,phone,phone_at)
        if args.camera_only: result.update(level=1,reason="僅即時影像預覽（辨識未啟用）")
        state.update(**result,last_vision=now)
        # Web risk status is available before DB or Agent processing.
        for kind,value in new_events:
            state.event(kind)
            try: events.put_nowait((kind,value,state.snapshot()))
            except queue.Full: state.update(db_status="事件佇列已滿，部分紀錄遺失")
            agent_requests.set()
        return result

    def db_loop():
        while not stop.is_set() or not events.empty():
            try: kind,value,s=events.get(timeout=.2)
            except queue.Empty: continue
            try: db.append(session,kind,value,s)
            except Exception:
                logging.exception("Event DB insert");state.update(db_status="資料庫寫入失敗")
            finally: events.task_done()

    threads=[]
    def start(target,*args,name=None):
        def guarded():
            try: target(*args)
            except Exception:
                logging.exception("Worker crashed: %s",target.__name__)
                state.update(**{name+"_status":"執行緒故障"} if name in ("camera","yolo","sensor","agent","zmq","db") else {"camera_status":"執行緒故障"})
        th=threading.Thread(target=guarded,daemon=True,name=name or target.__name__)
        th.start();threads.append(th)

    app=create_app(state,db,agent_requests,stop)
    server=make_server(cfg.host,cfg.port,app,threaded=True)
    server.timeout=.5
    def shutdown(sig,frame): stop.set()
    signal.signal(signal.SIGINT,shutdown);signal.signal(signal.SIGTERM,shutdown)
    # DB stays off the camera and vision critical path.
    start(db_loop,name="db")
    if args.dht: start(sensor_loop,state,cfg,stop,name="sensor")
    else: state.update(sensor_status="未啟用（選配）")
    if args.telemetry: start(publish_loop,state,cfg,stop,name="zmq")
    else: state.update(zmq_status="未啟用（選配）")
    start(agent_loop,state,cfg,db,stop,agent_requests,args.enable_agent,name="agent")
    if not args.camera_only: start(yolo_loop,state,cfg,stop,name="yolo")
    else: state.update(yolo_status="僅預覽，未啟用辨識")
    start(camera_loop,state,cfg,stop,on_sample,source,args.camera_only,name="camera")
    logging.info("Live camera: %s | http://%s:%s | camera receiver %s",source,cfg.host,cfg.port,cfg.camera_bind)
    agent_requests.set()
    try:
        while not stop.is_set():server.handle_request()
    finally:
        stop.set();server.server_close()
        for th in threads: th.join(timeout=2)
        logging.info("Stopped")
    return 0

if __name__=="__main__":
    raise SystemExit(main())

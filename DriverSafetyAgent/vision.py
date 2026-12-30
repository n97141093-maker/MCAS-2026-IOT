"""Pi computer vision: EAR/MAR, event rules, YOLO and remote JPEG camera."""
from collections import deque
from math import dist, isfinite
import logging
import time
import zmq

# EAR/MAR and event rules
def aspect_ratio(points):
    """Six landmarks clockwise: corners at 0 and 3; two opposing pairs."""
    p = points
    horizontal = dist(p[0], p[3])
    if horizontal < 1e-6:
        raise ValueError("Degenerate landmarks")
    return (dist(p[1],p[5]) + dist(p[2],p[4])) / (2 * horizontal)

def ear_mar(points):
    """68-point landmark convention; inner mouth points 60,61,63,64,65,67."""
    ear = (aspect_ratio(points[36:42]) + aspect_ratio(points[42:48])) / 2
    mar = aspect_ratio([points[i] for i in (60,61,63,64,65,67)])
    return ear, mar

class Episode:
    def __init__(self, duration, max_gap):
        self.duration, self.max_gap = duration, max_gap
        self.start = self.last = None
        self.fired = False

    def update(self, value, now):
        if self.last is not None and (now - self.last > self.max_gap or now < self.last):
            self.start, self.fired = None, False
        self.last = now
        if not value:
            self.start, self.fired = None, False
            return 0., False
        if self.start is None:
            self.start = now
        elapsed = now - self.start
        new = elapsed >= self.duration and not self.fired
        if new:
            self.fired = True
        return elapsed, new

class FatigueDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.eye = Episode(cfg.closed_seconds, cfg.face_gap)
        self.mouth = Episode(cfg.yawn_seconds, cfg.face_gap)
        self.phone = Episode(cfg.phone_seconds, cfg.phone_gap)
        self.yawns = deque()
        self.frequent = False
        self.phone_at = None
        self.phone_elapsed = 0.
        self.phone_active = False

    def update(self, now, ear, mar, phone=None, phone_at=None):
        valid = all(x is not None and isfinite(x) and x >= 0 for x in (ear,mar))
        closed = valid and ear < self.cfg.ear
        open_mouth = valid and mar > self.cfg.mar
        eye_time, eye_event = self.eye.update(closed,now)
        mouth_time, yawn_event = self.mouth.update(open_mouth,now)
        events = []
        if eye_event: events.append(("eyes_closed", eye_time))
        if yawn_event:
            events.append(("yawn",mouth_time))
            self.yawns.append(now)
        while self.yawns and now - self.yawns[0] > self.cfg.yawn_window:
            self.yawns.popleft()
        frequent = len(self.yawns) >= self.cfg.yawn_count
        if frequent and not self.frequent:
            events.append(("frequent_yawn",float(len(self.yawns))))
        self.frequent = frequent
        fresh = phone_at is not None and 0 <= now-phone_at <= self.cfg.phone_gap
        if fresh and phone_at != self.phone_at:
            self.phone_at = phone_at
            self.phone_elapsed, phone_event = self.phone.update(bool(phone),phone_at)
            self.phone_active = bool(phone) and self.phone_elapsed >= self.cfg.phone_seconds
            if phone_event: events.append(("phone_present", self.phone_elapsed))
        if not fresh:
            self.phone.update(False, now)
            self.phone_active = False
            self.phone_elapsed = 0.
        if eye_time >= self.cfg.closed_seconds:
            level, reason = 3, "持續閉眼"
        elif self.phone_active:
            level, reason = 2, "持續偵測到手機"
        elif frequent:
            level, reason = 1, "頻繁打哈欠"
        elif not valid:
            level, reason = 1, "臉部追蹤中斷"
        elif not fresh:
            level, reason = 1, "手機辨識暫無結果"
        else:
            level, reason = 0, "正常監測"
        return dict(ear=ear if valid else None, mar=mar if valid else None,
                    face_valid=valid, closed_seconds=round(eye_time,2),
                    yawns_window=len(self.yawns), phone=bool(phone) if fresh else None,
                    phone_seconds=round(self.phone_elapsed,2), level=level, reason=reason), events

# ZeroMQ live camera receiver
class RemoteCamera:
    def __init__(self,address,context=None):
        self.owns_context=context is None
        self.context=context or zmq.Context()
        self.socket=self.context.socket(zmq.PULL)
        try:
            self.socket.setsockopt(zmq.LINGER,0)
            self.socket.setsockopt(zmq.CONFLATE,1)
            self.socket.setsockopt(zmq.RCVHWM,1)
            self.socket.setsockopt(zmq.MAXMSGSIZE,2_000_000)
            self.socket.bind(address)
        except Exception:
            self.close()
            raise

    def read(self,timeout_ms=100):
        if not self.socket.poll(timeout_ms,zmq.POLLIN):
            return None
        payload=self.socket.recv()
        if not 4<=len(payload)<=2_000_000 or payload[:2]!=b'\xff\xd8':
            return None
        import cv2 as cv
        import numpy as np
        try:
            frame=cv.imdecode(np.frombuffer(payload,dtype=np.uint8),cv.IMREAD_COLOR)
        except cv.error:
            return None
        if frame is None or frame.size==0 or frame.shape[0]>2160 or frame.shape[1]>3840:
            return None
        return frame

    def close(self):
        self.socket.close(linger=0)
        if self.owns_context: self.context.term()

# OpenCV models and inference loops
class Landmarks:
    def __init__(self,cfg):
        import cv2
        self.cv = cv2
        if not hasattr(cv2,"face"):
            raise RuntimeError("OpenCV contrib cv2.face is required")
        if not cfg.landmark_model.is_file():
            raise FileNotFoundError(cfg.landmark_model)
        from pathlib import Path
        haar_name="haarcascade_frontalface_default.xml"
        candidates=[Path(getattr(getattr(cv2,"data",None),"haarcascades","/usr/share/opencv4/haarcascades"))/haar_name,
                    Path("/usr/share/opencv4/haarcascades")/haar_name]
        haar=next((p for p in candidates if p.is_file()),None)
        if haar is None: raise FileNotFoundError("Install opencv-data (Haar cascade)")
        self.cascade = cv2.CascadeClassifier(str(haar))
        if self.cascade.empty(): raise RuntimeError("Haar cascade missing")
        self.model = cv2.face.createFacemarkLBF()
        self.model.loadModel(str(cfg.landmark_model))

    def detect(self,frame):
        import numpy as np
        cv = self.cv
        gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray,1.2,4,minSize=(75,75))
        # A single driver in the camera ROI; reject multiple faces instead of guessing.
        if len(faces) != 1: return None,None,None
        ok, pts = self.model.fit(gray,np.asarray(faces,dtype=np.int32).reshape(-1,4))
        if not ok or len(pts) != 1: return None,None,None
        p = pts[0].reshape(68,2)
        try: ear,mar = ear_mar(p)
        except ValueError: return None,None,None
        return ear,mar,p

class PhoneYOLO:
    """COCO YOLOv8 detection ONNX export, imgsz=320, nms=False, no objectness."""
    def __init__(self,cfg):
        import cv2
        if not cfg.yolo_model.is_file(): raise FileNotFoundError(cfg.yolo_model)
        self.cv, self.cfg = cv2,cfg
        self.net = cv2.dnn.readNetFromONNX(str(cfg.yolo_model))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self,frame):
        import numpy as np
        cv = self.cv
        h,w = frame.shape[:2]
        size=320
        scale=min(size/w,size/h)
        nw,nh=round(w*scale),round(h*scale)
        left,top=(size-nw)//2,(size-nh)//2
        canvas=np.full((size,size,3),114,dtype=np.uint8)
        canvas[top:top+nh,left:left+nw]=cv.resize(frame,(nw,nh))
        self.net.setInput(cv.dnn.blobFromImage(canvas,1/255.,(size,size),swapRB=True))
        rows=np.asarray(self.net.forward())
        if rows.ndim != 3 or rows.shape[0]!=1: raise ValueError(f"Unexpected YOLO output {rows.shape}")
        rows=rows[0]
        if rows.shape[0]==84: rows=rows.T
        if rows.shape[1]!=84: raise ValueError("Expected COCO YOLOv8n raw output (84 channels)")
        boxes,scores=[],[]
        for r in rows:
            # COCO cell phone class ID 67; reject if another class is the best match.
            if int(np.argmax(r[4:]))!=67 or r[71]<self.cfg.phone_conf: continue
            cx,cy,bw,bh=map(float,r[:4])
            x1=max(0,min(w-1,round((cx-bw/2-left)/scale)))
            y1=max(0,min(h-1,round((cy-bh/2-top)/scale)))
            x2=max(0,min(w,round((cx+bw/2-left)/scale)))
            y2=max(0,min(h,round((cy+bh/2-top)/scale)))
            if x2>x1 and y2>y1:
                boxes.append([x1,y1,x2-x1,y2-y1]);scores.append(float(r[71]))
        if not boxes: return []
        ids=cv.dnn.NMSBoxes(boxes,scores,self.cfg.phone_conf,.45)
        return [(*boxes[i],scores[i]) for i in np.asarray(ids).reshape(-1)]

def yolo_loop(state,cfg,stop):
    try: model=PhoneYOLO(cfg)
    except Exception as e:
        logging.exception("YOLO init"); state.update(yolo_status=f"模型載入失敗: {e}"); return
    last=None
    while not stop.is_set():
        pair=state.get_raw()
        if pair is not None and pair[0]!=last and time.monotonic()-pair[0]<cfg.phone_gap:
            last,frame=pair
            try:
                boxes=model.detect(frame)
                state.set_phone(bool(boxes),last,boxes)
                state.update(yolo_status="正常" if time.monotonic()-last<cfg.phone_gap else "推論結果過期")
            except Exception as e:
                logging.exception("YOLO inference")
                state.set_phone(None,None,[])
                state.update(yolo_status=f"推論失敗: {e}")
        stop.wait(cfg.yolo_interval)

def camera_loop(state,cfg,stop,on_sample,source="remote",preview=False,context=None):
    import cv2 as cv
    cv.setNumThreads(2)
    landmarks=None
    if not preview:
        try:
            landmarks=Landmarks(cfg)
            state.update(landmark_status="模型就緒")
        except Exception as e:
            logging.exception("Landmarks init; continuing live video without EAR")
            state.update(landmark_status=f"模型載入失敗: {e}")
    else: state.update(landmark_status="僅預覽，未啟用辨識")
    cap=None
    remote=None
    try:
        if source=="remote":
            remote=RemoteCamera(cfg.camera_bind,context=context)
            state.update(camera_status="等待電腦傳送影像")
        else:
            cap=cv.VideoCapture(cfg.camera,cv.CAP_V4L2)
            cap.set(cv.CAP_PROP_FRAME_WIDTH,cfg.width)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT,cfg.height)
            cap.set(cv.CAP_PROP_BUFFERSIZE,1)
            if not cap.isOpened():
                state.update(camera_status="無法開啟 Pi 攝影機");return
        last=None
        stream_since=time.monotonic()
        while not stop.is_set():
            if remote:
                frame=remote.read()
            else:
                ok,frame=cap.read()
                if not ok: frame=None
            now=time.monotonic()
            if frame is None:
                if last is None or now-last>1.0:
                    state.update(camera_status="等待即時攝影機影像（未連線或中斷）",fps=0)
                    state.clear_raw()
                    stream_since=now
                if not remote: stop.wait(.1)
                continue
            if last is None or now-last>cfg.face_gap:
                stream_since=now
            frame=cv.resize(frame,(cfg.width,cfg.height))
            state.image(raw=frame.copy(),stamp=now)
            ear=mar=p=None
            if landmarks is not None:
                try: ear,mar,p=landmarks.detect(frame)
                except Exception:
                    logging.exception("Landmark inference")
            phone,phone_at,boxes=state.get_phone()
            if phone_at is not None and (phone_at<stream_since or now-phone_at>cfg.phone_gap):
                phone=phone_at=None;boxes=[]
            result=on_sample(ear,mar,phone,phone_at,now)
            state.update(camera_status="即時影像接收中" if source=="remote" else "本機即時攝影機",
                         fps=round(1/max(now-last,.001),1) if last else 0.)
            last=now
            if p is not None:
                for x,y in p.astype(int):cv.circle(frame,(x,y),2,(40,230,180),-1)
            for x,y,w,h,score in boxes:
                cv.rectangle(frame,(x,y),(x+w,y+h),(0,170,255),2)
                cv.putText(frame,f"Phone {score:.2f}",(x,max(20,y-5)),cv.FONT_HERSHEY_SIMPLEX,.6,(0,170,255),2)
            if preview:label="LIVE PREVIEW - DETECTION OFF"
            else:label=f"EAR {ear:.2f}  MAR {mar:.2f}" if ear is not None else "FACE UNAVAILABLE"
            cv.rectangle(frame,(0,0),(cfg.width,35),(25,25,25),-1)
            cv.putText(frame,f"{label} | LEVEL {result['level']}",(10,25),cv.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
            ok,jpeg=cv.imencode(".jpg",frame,[cv.IMWRITE_JPEG_QUALITY,75])
            if ok:state.image(jpeg=jpeg.tobytes())
    finally:
        if remote:remote.close()
        if cap is not None:cap.release()

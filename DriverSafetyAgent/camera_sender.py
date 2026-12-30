"""Run on the Mac/Windows/Linux computer attached to the webcam."""
import argparse
import ipaddress
import time
import zmq
import cv2 as cv

def make_sender(context,address):
    sock=context.socket(zmq.PUSH)
    sock.setsockopt(zmq.LINGER,0)
    sock.setsockopt(zmq.IMMEDIATE,1)
    sock.setsockopt(zmq.SNDHWM,1)
    sock.setsockopt(zmq.CONFLATE,1)
    sock.connect(address)
    return sock

def send_frame(sock,frame,quality=75):
    ok,jpeg=cv.imencode(".jpg",frame,[cv.IMWRITE_JPEG_QUALITY,quality])
    if not ok: return False
    try: sock.send(jpeg.tobytes(),flags=zmq.DONTWAIT)
    except zmq.Again: return False
    return True

def main():
    p=argparse.ArgumentParser(description="Send live webcam JPEG frames to Raspberry Pi")
    p.add_argument("--host",help="Pi IP (or 127.0.0.1 via SSH tunnel)")
    p.add_argument("--export-yolo",action="store_true",help="Export COCO YOLOv8n to ONNX on this computer and exit")
    p.add_argument("--port",type=int,default=5555)
    p.add_argument("--camera",type=int,default=0)
    p.add_argument("--fps",type=float,default=15)
    p.add_argument("--preview",action="store_true",help="Show local preview; press Q to quit")
    args=p.parse_args()
    if args.export_yolo:
        from ultralytics import YOLO
        print(YOLO("yolov8n.pt").export(format="onnx",imgsz=320,opset=12,simplify=False,dynamic=False,nms=False))
        return
    if not args.host: p.error("--host is required for live camera sending")
    if not 1<=args.port<=65535 or not 1<=args.fps<=30: p.error("Invalid port/FPS")
    # Require a literal destination IP to avoid sending to an unintended hostname.
    try: host=ipaddress.IPv4Address(args.host)
    except ValueError:p.error("Provide Pi IPv4 address")
    cap=cv.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise SystemExit("Cannot open camera. Check camera index, OS permission, and other camera apps.")
        cap.set(cv.CAP_PROP_FRAME_WIDTH,640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv.CAP_PROP_FPS,args.fps)
        ctx=zmq.Context()
        sock=make_sender(ctx,f"tcp://{host}:{args.port}")
        print(f"Camera open. Sending live frames to {host}:{args.port}. Ctrl+C to stop.",flush=True)
        sent=0; dropped=0; last=time.monotonic()
        try:
            while True:
                start=time.monotonic()
                ok,frame=cap.read()
                if not ok:
                    print("Camera read failed; stopping.",flush=True);break
                frame=cv.resize(frame,(640,480))
                if send_frame(sock,frame): sent+=1
                else: dropped+=1
                if args.preview:
                    cv.imshow("Live Camera Sender",frame)
                    if cv.waitKey(1)&0xff==ord("q"): break
                if time.monotonic()-last>=3:
                    print(f"Queued {sent} frames; skipped {dropped} (receiver unavailable/busy).",flush=True)
                    sent=dropped=0;last=time.monotonic()
                time.sleep(max(0,1/args.fps-(time.monotonic()-start)))
        except KeyboardInterrupt: pass
        finally: sock.close(linger=0);ctx.term()
    finally:
        cap.release()
        if args.preview:cv.destroyAllWindows()
if __name__=="__main__": main()

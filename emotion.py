"""
emotion.py — Advanced ensemble detector with RetinaFace (optional), MTCNN primary,
FPS-adaptive fallbacks, and bbox stabilization (EMA) + tracker-based stability.

Features:
- Primary detector: MTCNN (facenet-pytorch)
- Optional detectors: RetinaFace (if installed) + OpenCV DNN (if model files present)
- IoU-based fusion of detections
- CSRT trackers + per-track EMA-smoothed bounding box for stability
- EMA smoothing of emotion probability vectors per face
- FPS monitoring and adaptive 'low-power' mode to preserve responsiveness on weak devices
- Threaded emotion analysis ensemble (DeepFace + optional FER)
- Non-blocking HTTP (or WebSocket) payload emitter with heartbeat & change detection
"""

import time
import threading
import json
from datetime import datetime, timezone
from collections import deque
import numpy as np
import cv2
import requests
import math

# Emotion tools
from deepface import DeepFace
try:
    from fer import FER
    FER_AVAILABLE = True
    fer_detector = FER(mtcnn=True)
except Exception:
    FER_AVAILABLE = False
    fer_detector = None

# ------------------ Detector imports & availability ------------------
import torch
from facenet_pytorch import MTCNN

# Optional RetinaFace (guarded): there are various retinaface packages; this tries a common API.
RETINAFACE_AVAILABLE = False
retinaface = None
try:
    # Try a common python-retina-face package
    import retinaface
    RETINAFACE_AVAILABLE = True
    retinaface = retinaface
except Exception:
    # Try another popular package import name
    try:
        from retinaface import RetinaFace
        RETINAFACE_AVAILABLE = True
        retinaface = RetinaFace
    except Exception:
        RETINAFACE_AVAILABLE = False
        retinaface = None

# OpenCV DNN optional (loads if model files present in OpenCV model path)
DNN_AVAILABLE = False
dnn_net = None
try:
    proto = cv2.data.haarcascades.replace('haarcascade_frontalface_default.xml','') + "deploy.prototxt"
    model = cv2.data.haarcascades.replace('haarcascade_frontalface_default.xml','') + "res10_300x300_ssd_iter_140000.caffemodel"
    dnn_net = cv2.dnn.readNetFromCaffe(proto, model)
    DNN_AVAILABLE = True
except Exception:
    DNN_AVAILABLE = False
    dnn_net = None

# ---------------- Configuration (tune these) ----------------
FRAME_WIDTH = 640
ANALYZE_EVERY_N_FRAMES = 3         # default analysis cadence (frames)
LOW_POWER_ANALYZE_N_FRAMES = 8     # analysis cadence in low-power mode
EMA_ALPHA = 0.35                   # emotion EMA
BBOX_EMA_ALPHA = 0.45              # bbox EMA smoothing (0..1, larger -> faster react, smaller -> smoother)
HEARTBEAT_SECONDS = 8
CONFIDENCE_THRESHOLD = 0.45
MIXED_THRESHOLD = 0.12
SEND_METHOD = "http"               # "http" or "websocket"
SEND_URL = "http://localhost:5000/emotion"
ANALYSIS_TIMEOUT = 2.0
VERBOSE = True

# FPS adaptive thresholds
FPS_WINDOW = 20                    # measure FPS over last N frames
FPS_LOW_THRESHOLD = 8.0            # if below -> enter low-power mode
LOW_POWER_DURATION = 4.0           # seconds to remain in low-power mode before re-evaluating

# Track expiry
TRACK_MAX_INACTIVE = 3.0           # seconds before a track is removed

# ---------------- Utilities ----------------
def now_iso():
    return datetime.now(timezone.utc).isoformat()

def log(*args):
    if VERBOSE:
        print(*args)

# ---------------- MTCNN init ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log("[INFO] MTCNN device:", DEVICE)
try:
    mtcnn = MTCNN(keep_all=True, device=DEVICE)
    MTCNN_AVAILABLE = True
except Exception as e:
    log("[ERROR] MTCNN init failed:", e)
    mtcnn = None
    MTCNN_AVAILABLE = False

# ---------------- Detection helpers ----------------
def detect_with_mtcnn(frame):
    """Return list of (x, y, w, h, conf) from MTCNN."""
    if not MTCNN_AVAILABLE:
        return []
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, probs = mtcnn.detect(rgb)
        results = []
        if boxes is not None:
            for b, p in zip(boxes, probs):
                if b is None:
                    continue
                x1,y1,x2,y2 = [int(v) for v in b]
                w = max(1, x2-x1); h = max(1, y2-y1)
                results.append((x1, y1, w, h, float(p if p is not None else 0.0)))
        return results
    except Exception as e:
        log("[WARN] MTCNN detect failed:", e)
        return []

def detect_with_retinaface(frame):
    """Return list of (x, y, w, h, conf) using common retinaface APIs. Guarded."""
    if not RETINAFACE_AVAILABLE:
        return []
    try:
        if hasattr(retinaface, "detect_faces"):
            # retinaface (pip install retina-face) -> retinaface.detect_faces(image_path_or_array)
            out = retinaface.detect_faces(frame)
            if not out:
                return []
            boxes = []
            # out typically maps face_key -> dict with 'facial_area' etc.
            for k, v in out.items():
                if 'facial_area' in v:
                    x1,y1,x2,y2 = v['facial_area']
                    w = max(1, x2 - x1); h = max(1, y2 - y1)
                    prob = float(v.get('score', 0.0))
                    boxes.append((int(x1), int(y1), int(w), int(h), prob))
            return boxes
        elif hasattr(retinaface, "RetinaFace") and hasattr(retinaface, "detect_faces"):
            # alternative import
            out = retinaface.detect_faces(frame)
            boxes = []
            for k, v in out.items():
                if 'facial_area' in v:
                    x1,y1,x2,y2 = v['facial_area']
                    w = max(1, x2 - x1); h = max(1, y2 - y1)
                    prob = float(v.get('score', 0.0))
                    boxes.append((int(x1), int(y1), int(w), int(h), prob))
            return boxes
    except Exception as e:
        log("[WARN] RetinaFace detect failed:", e)
    return []

def detect_with_dnn(frame):
    if not DNN_AVAILABLE:
        return []
    try:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300,300)), 1.0, (300,300), (104.0,177.0,123.0))
        dnn_net.setInput(blob)
        dets = dnn_net.forward()
        boxes = []
        for i in range(dets.shape[2]):
            conf = float(dets[0,0,i,2])
            if conf > 0.5:
                box = dets[0,0,i,3:7] * np.array([w,h,w,h])
                x1,y1,x2,y2 = box.astype(int)
                boxes.append((int(x1), int(y1), int(x2-x1), int(y2-y1), conf))
        return boxes
    except Exception as e:
        log("[WARN] DNN detect failed:", e)
        return []

# IoU and fusion
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    iw = max(0, xB - xA); ih = max(0, yB - yA)
    inter = iw * ih
    union = boxA[2]*boxA[3] + boxB[2]*boxB[3] - inter
    return inter / union if union > 0 else 0

def fuse_detections(dets, iou_thresh=0.33):
    if not dets:
        return []
    dets = sorted(dets, key=lambda x: x[4], reverse=True)
    used = [False]*len(dets)
    fused = []
    for i, d in enumerate(dets):
        if used[i]:
            continue
        group = [d]; used[i] = True
        for j in range(i+1, len(dets)):
            if used[j]:
                continue
            if iou(d, dets[j]) > iou_thresh:
                group.append(dets[j]); used[j] = True
        ws = np.array([g[4] for g in group], dtype=float)
        xs = np.array([g[0] for g in group], dtype=float)
        ys = np.array([g[1] for g in group], dtype=float)
        wsizes = np.array([g[2] for g in group], dtype=float)
        hs = np.array([g[3] for g in group], dtype=float)
        wsum = ws.sum() if ws.sum() > 0 else 1.0
        xf = int((xs * ws).sum() / wsum)
        yf = int((ys * ws).sum() / wsum)
        wf = int((wsizes * ws).sum() / wsum)
        hf = int((hs * ws).sum() / wsum)
        cf = float(ws.max())
        fused.append((xf, yf, wf, hf, cf))
    return fused

# ---------------- Emotion ensemble ----------------
EMOTION_KEYS = ["angry","disgust","fear","happy","sad","surprise","neutral"]

def analyze_emotion(face_bgr):
    probs = {k:0.0 for k in EMOTION_KEYS}
    count = 0
    try:
        res = DeepFace.analyze(face_bgr, actions=['emotion'], enforce_detection=False)
        if isinstance(res, list) and res:
            res = res[0]
        em = res.get("emotion") or res.get("emotions") or {}
        for k in EMOTION_KEYS:
            probs[k] += float(em.get(k, 0.0))
        count += 1
    except Exception as e:
        log("[WARN] DeepFace analyze failed:", e)
    if FER_AVAILABLE:
        try:
            rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            fer_out = fer_detector.detect_emotions(rgb)
            if fer_out:
                fer_em = fer_out[0].get("emotions", {})
                for k in EMOTION_KEYS:
                    probs[k] += float(fer_em.get(k, 0.0)) * 100.0
                count += 1
        except Exception as e:
            log("[WARN] FER analyze failed:", e)
    if count == 0:
        return {k: (1.0 if k == "neutral" else 0.0) for k in EMOTION_KEYS}
    for k in probs:
        probs[k] /= count
    s = sum(probs.values()) or 1.0
    for k in probs:
        probs[k] /= s
    return probs

def derive_mood(probs):
    sorted_items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = sorted_items[0]
    second_score = sorted_items[1][1]
    if top_score < CONFIDENCE_THRESHOLD:
        return "ambiguous", float(top_score), sorted_items
    if (top_score - second_score) < MIXED_THRESHOLD:
        return "mixed", float(top_score), sorted_items
    return top_label, float(top_score), sorted_items

# ---------------- Tracking & stabilization ----------------
tracks = {}  # face_id -> {bbox, bbox_ema, tracker, ema (emotion), last_sent, last_mood, last_seen, frame_since}
tracks_lock = threading.Lock()
next_id = 0
def new_face_id():
    global next_id
    next_id += 1
    return f"face_{next_id}"

# create trackers: prefer CSRT for accuracy, but if not available fallback to KCF
def create_tracker():
    try:
        if hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
    except Exception:
        pass
    try:
        return cv2.TrackerKCF_create()
    except Exception:
        return None

# ---------------- Networking ----------------
def send_payload(payload):
    if SEND_METHOD == "http":
        def _post():
            try:
                requests.post(SEND_URL, json=payload, timeout=ANALYSIS_TIMEOUT)
            except Exception as e:
                log("[WARN] send failed:", e)
        threading.Thread(target=_post, daemon=True).start()
    else:
        try:
            import websocket
        except Exception:
            log("[WARN] websocket-client missing")
            return
        def _ws():
            try:
                ws = websocket.create_connection(SEND_URL, timeout=ANALYSIS_TIMEOUT)
                ws.send(json.dumps(payload))
                ws.close()
            except Exception as e:
                log("[WARN] ws send failed:", e)
        threading.Thread(target=_ws, daemon=True).start()

# ---------------- FPS monitoring ----------------
fps_times = deque(maxlen=FPS_WINDOW)
low_power_until = 0.0

def update_fps():
    now = time.time()
    fps_times.append(now)
    if len(fps_times) < 2:
        return 0.0
    dt = fps_times[-1] - fps_times[0]
    if dt <= 0:
        return 0.0
    return (len(fps_times)-1) / dt

# ---------------- Main loop ----------------
def main():
    global tracks, low_power_until
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    log("[INFO] Starting advanced emotion detector (MTCNN + optional RetinaFace + FPS adapt + stabilization).")

    while True:
        t_start = time.time()
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        # update fps
        fps = update_fps()

        # decide mode
        nowt = time.time()
        low_power_mode = False
        if fps > 0 and fps < FPS_LOW_THRESHOLD:
            # enter low power mode for a period
            low_power_until = nowt + LOW_POWER_DURATION
            log("[INFO] Low FPS detected (%.2f). Entering low-power mode for %.1fs." % (fps, LOW_POWER_DURATION))
        if nowt < low_power_until:
            low_power_mode = True

        # choose detection cadence
        analyze_every = LOW_POWER_ANALYZE_N_FRAMES if low_power_mode else ANALYZE_EVERY_N_FRAMES

        display = frame.copy()

        # Run detectors (ensemble) only every N frames or when low_power_mode==False (we run detections each loop but heavy analysis controlled)
        dets = []
        # Primary: MTCNN
        dets += detect_with_mtcnn(frame)

        # If RetinaFace present, run it (adds extra detections for fusion)
        if RETINAFACE_AVAILABLE:
            dets += detect_with_retinaface(frame)

        # Optionally add DNN (fast-ish) too
        if DNN_AVAILABLE:
            dets += detect_with_dnn(frame)

        fused = fuse_detections(dets, iou_thresh=0.33)

        # Update tracks: match fused detections to existing tracks (iou), else create new
        nowt = time.time()
        with tracks_lock:
            # remove expired tracks
            to_remove = []
            for fid, t in list(tracks.items()):
                if nowt - t["last_seen"] > TRACK_MAX_INACTIVE:
                    to_remove.append(fid)
            for fid in to_remove:
                log("[INFO] Removing expired track", fid)
                tracks.pop(fid, None)

            # match fused detections
            for (x,y,w,h,conf) in fused:
                matched = False
                for fid, t in tracks.items():
                    tx,ty,tw,th = t["bbox"]
                    if iou((x,y,w,h), (tx,ty,tw,th)) > 0.35:
                        # update bbox with EMA for stability
                        bx,by,bw,bh = t.get("bbox_ema", t["bbox"])
                        bx = int(BBOX_EMA_ALPHA * x + (1-BBOX_EMA_ALPHA) * bx)
                        by = int(BBOX_EMA_ALPHA * y + (1-BBOX_EMA_ALPHA) * by)
                        bw = int(BBOX_EMA_ALPHA * w + (1-BBOX_EMA_ALPHA) * bw)
                        bh = int(BBOX_EMA_ALPHA * h + (1-BBOX_EMA_ALPHA) * bh)
                        t["bbox"] = (x,y,w,h)
                        t["bbox_ema"] = (bx,by,bw,bh)
                        t["last_seen"] = nowt
                        matched = True
                        break
                if not matched:
                    # create new track with tracker
                    tracker = create_tracker()
                    fid = new_face_id()
                    tracks[fid] = {
                        "bbox": (x,y,w,h),
                        "bbox_ema": (x,y,w,h),
                        "tracker": tracker,
                        "ema": None,
                        "last_sent": 0,
                        "last_mood": None,
                        "last_seen": nowt,
                        "frame_since": 999
                    }
                    if tracker is not None:
                        try:
                            tracker.init(frame, (x,y,w,h))
                        except Exception:
                            # some trackers require different init; ignore if fails
                            tracks[fid]["tracker"] = None

            # update trackers for tracks that have tracker instances
            for fid, t in tracks.items():
                tr = t.get("tracker")
                if tr is not None:
                    try:
                        ok, bbox = tr.update(frame)
                        if ok:
                            x,y,w,h = [int(v) for v in bbox]
                            # update bbox and ema
                            bx,by,bw,bh = t.get("bbox_ema", (x,y,w,h))
                            bx = int(BBOX_EMA_ALPHA * x + (1-BBOX_EMA_ALPHA) * bx)
                            by = int(BBOX_EMA_ALPHA * y + (1-BBOX_EMA_ALPHA) * by)
                            bw = int(BBOX_EMA_ALPHA * w + (1-BBOX_EMA_ALPHA) * bw)
                            bh = int(BBOX_EMA_ALPHA * h + (1-BBOX_EMA_ALPHA) * bh)
                            t["bbox"] = (x,y,w,h)
                            t["bbox_ema"] = (bx,by,bw,bh)
                            t["last_seen"] = nowt
                        # if tracker failed, we keep track until MAX_INACTIVE removes it
                    except Exception as e:
                        # fail silently and let next detection reassign
                        t["tracker"] = None

        # Emotion analysis scheduling & sending
        with tracks_lock:
            for fid, t in list(tracks.items()):
                # schedule analysis cadence
                t["frame_since"] = t.get("frame_since", 0) + 1
                if t["frame_since"] < analyze_every:
                    # draw stable bbox and label if available
                    bx,by,bw,bh = t.get("bbox_ema", t["bbox"])
                    cv2.rectangle(display, (bx,by), (bx+bw, by+bh), (0,255,0), 2)
                    if t["ema"] is not None:
                        mood, intensity, _ = derive_mood(t["ema"])
                        cv2.putText(display, f"{mood} {intensity:.2f}", (bx, by-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    continue
                t["frame_since"] = 0

                bx,by,bw,bh = t.get("bbox_ema", t["bbox"])
                # clip ROI to frame bounds
                h_img, w_img = frame.shape[:2]
                x1 = max(0, bx); y1 = max(0, by)
                x2 = min(w_img, bx + bw); y2 = min(h_img, by + bh)
                if x2 <= x1 or y2 <= y1:
                    continue
                face_crop = frame[y1:y2, x1:x2].copy()

                def worker(face_img, fid_local):
                    probs = analyze_emotion(face_img)
                    with tracks_lock:
                        cur = tracks.get(fid_local)
                        if cur is None:
                            return
                        # initialize or EMA emotion vector
                        if cur["ema"] is None:
                            cur["ema"] = probs
                        else:
                            for k in probs:
                                cur["ema"][k] = EMA_ALPHA * probs[k] + (1 - EMA_ALPHA) * cur["ema"].get(k, 0.0)
                        mood, intensity, sorted_items = derive_mood(cur["ema"])
                        nowt2 = time.time()
                        changed = (mood != cur.get("last_mood"))
                        heartbeat = (nowt2 - cur.get("last_sent", 0)) > HEARTBEAT_SECONDS
                        if changed or heartbeat:
                            payload = {
                                "timestamp": now_iso(),
                                "face_id": fid_local,
                                "bbox": cur.get("bbox", cur.get("bbox_ema")),
                                "mood": mood,
                                "intensity": intensity,
                                "probs": cur["ema"],
                                "raw_sorted": sorted_items
                            }
                            send_payload(payload)
                            cur["last_sent"] = nowt2
                            cur["last_mood"] = mood
                            log("[SEND]", payload)

                threading.Thread(target=worker, args=(face_crop, fid), daemon=True).start()

                # draw results
                bx,by,bw,bh = t.get("bbox_ema", t["bbox"])
                cv2.rectangle(display, (bx,by), (bx+bw,by+bh), (0,255,0), 2)
                if t["ema"] is not None:
                    mood, intensity, _ = derive_mood(t["ema"])
                    cv2.putText(display, f"{mood} {intensity:.2f}", (bx, by-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # overlay debug FPS and mode
        fps_now = update_fps()
        mode = "LOW-POWER" if low_power_mode else "NORMAL"
        cv2.putText(display, f"FPS:{fps_now:.1f} MODE:{mode}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        cv2.imshow("Emotion Detector (advanced)", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # small sleep to avoid pegging CPU when camera is faster than loop
        t_elapsed = time.time() - t_start
        if t_elapsed < 0.01:
            time.sleep(0.01 - t_elapsed)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

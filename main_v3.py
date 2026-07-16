from ultralytics import YOLO, YOLOWorld
import cv2
import torch
import time
import os
import numpy as np
import threading
from collections import Counter

import tkinter as tk
from tkinter import messagebox
from tkinterdnd2 import TkinterDnD, DND_FILES

# ==========================================
# CONFIG
# ==========================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "camera_fast": "models/yolov8s-worldv2.pt",   # 快线程：s模型，实时
    "camera_slow": "models/yolov8m-worldv2.pt",   # 慢线程：m模型，抓小物体
    "image":       "models/yolov8x-worldv2.pt",   # 图片：x模型，精度最高
    "video":       "models/yolov8l-worldv2.pt",   # 视频：l模型，精度提升
}

# ==========================================
# 摄像头检测类别（覆盖日常生活大多数物体）
# ==========================================
CAMERA_CLASSES = [
    # 人物
    "person", "child", "baby",
    # 交通工具
    "car", "truck", "bus", "motorcycle", "bicycle", "scooter",
    "ambulance", "police car", "fire truck", "taxi","ferris wheel",
    "train", "subway", "airplane", "helicopter", "boat", "ship",
    # 交通设施
    "traffic light", "stop sign", "traffic sign", "road", "crosswalk",
    "zebra crossing", "parking meter", "fire hydrant",
    # 动物
    "dog", "cat", "bird", "rabbit", "hamster", "fish",
    "horse", "cow", "sheep", "pig", "chicken", "duck",
    "bear", "deer", "fox", "wolf", "monkey", "panda",
    "lion", "tiger", "elephant", "giraffe", "zebra",
    "snake", "lizard", "turtle", "frog",
    # 家具
    "chair", "sofa", "couch", "bed", "desk", "table",
    "bookshelf", "cabinet", "wardrobe", "drawer", "bench",
    # 电子设备
    "laptop", "computer", "monitor", "keyboard", "mouse",
    "phone", "smartphone", "tablet", "camera", "television",
    "remote control", "headphones", "speaker", "printer",
    # 厨房 & 餐具
    "bottle", "cup", "mug", "bowl", "plate", "fork",
    "knife", "spoon", "chopsticks", "pot", "pan", "microwave",
    "refrigerator", "oven", "toaster", "coffee machine",
    # 食物
    "apple", "banana", "orange", "pizza", "sandwich", "burger",
    "hot dog", "cake", "bread", "sushi", "noodles", "rice",
    # 运动 & 户外
    "sports ball", "basketball", "football", "tennis racket",
    "baseball bat", "skateboard", "surfboard", "bicycle helmet",
    "backpack", "handbag", "suitcase", "umbrella",
    # 办公 & 文具
    "book", "notebook", "pen", "pencil", "scissors",
    "clock", "vase", "flower pot",
    # 建筑 & 结构
    "building", "house", "bridge", "fence", "wall", "door", "window",
    # 自然
    "tree", "plant", "flower", "grass",
]

# 视频检测类别
VIDEO_CLASSES = [
    # 人
    "person", "child", "baby",
    # 车辆
    "car", "truck", "bus", "motorcycle", "bicycle", "scooter",
    "ambulance", "police car", "fire truck", "taxi",
    "train", "airplane", "helicopter", "boat", "ship",
    # 交通设施（去掉"traffic sign"，太宽泛会误识商标）
    "traffic light", "stop sign",
    "crosswalk", "zebra crossing", "fire hydrant", "parking meter",
    # 动物
    "dog", "cat", "bird", "horse", "cow", "sheep", "pig",
    "bear", "deer", "rabbit", "elephant", "giraffe", "zebra",
    "chicken", "duck", "monkey",
    # 街道 & 建筑（加摩天轮，细化高楼描述）
    "bridge", "building", "skyscraper", "high-rise building",
    "apartment building", "office building",
    "ferris wheel", "roller coaster", "tower", "crane",
    "house", "fence", "tree", "pole", "bench", "wall", "door", "window",
    # 随身物品
    "backpack", "handbag", "suitcase", "umbrella",
    "bottle", "cup", "phone", "laptop", "book",
    # 运动 & 户外
    "sports ball", "basketball", "football", "skateboard",
    "bicycle helmet", "surfboard", "tennis racket",
    # 家具 & 室内
    "chair", "sofa", "table", "bed", "television",
    "refrigerator", "microwave",
]

# 图片检测类别
IMAGE_CLASSES = [
    # 人
    "person", "child", "baby",
    # 车辆
    "car", "truck", "bus", "motorcycle", "bicycle", "scooter",
    "ambulance", "police car", "fire truck", "taxi",
    "train", "airplane", "helicopter", "boat", "ship",
    # 交通设施（去掉"traffic sign"，太宽泛会误识商标）
    "traffic light", "stop sign",
    "zebra crossing", "crosswalk", "road", "sidewalk",
    "lane marking", "fire hydrant", "parking meter",
    # 建筑 & 结构（细化高楼，加摩天轮）
    "building", "skyscraper", "high-rise building",
    "apartment building", "office building",
    "ferris wheel", "roller coaster", "tower", "crane",
    "house", "bridge", "overpass", "flyover",
    "fence", "wall", "door", "window", "pole", "bench",
    # 动物
    "dog", "cat", "bird", "horse", "cow", "sheep", "pig",
    "bear", "deer", "rabbit", "elephant", "giraffe", "zebra",
    "chicken", "duck", "monkey", "fish", "snake", "turtle",
    # 自然
    "tree", "plant", "flower", "grass",
    # 随身物品
    "backpack", "handbag", "suitcase", "umbrella",
    "bottle", "cup", "mug", "bowl", "plate",
    "phone", "laptop", "book", "scissors", "clock",
    # 家具 & 电器
    "chair", "sofa", "table", "bed", "desk",
    "television", "refrigerator", "microwave", "oven",
    "monitor", "keyboard", "mouse",
    # 食物
    "apple", "banana", "orange", "pizza", "sandwich",
    "burger", "hot dog", "cake", "bread",
    # 运动
    "sports ball", "basketball", "football",
    "tennis racket", "skateboard", "bicycle helmet",
]

os.makedirs("results", exist_ok=True)
os.makedirs("images", exist_ok=True)
os.makedirs("videos", exist_ok=True)

# ==========================================
# NMS 工具函数（摄像头、图片均用到）
# ==========================================

def nms_boxes(boxes, scores, iou_threshold=0.55):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]; y1 = boxes[:, 1]
    x2 = boxes[:, 2]; y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou < iou_threshold]
    return keep

# ==========================================
# CAMERA（YOLO-World 双模型异步，不卡顿）
# ==========================================

def camera_detection():
    print("Loading YOLO-World Camera Models...")
    model_fast = YOLOWorld(MODELS["camera_fast"])
    model_slow = YOLOWorld(MODELS["camera_slow"])

    model_fast.set_classes(CAMERA_CLASSES)
    model_slow.set_classes(CAMERA_CLASSES)
    print(f"检测类别数: {len(CAMERA_CLASSES)}")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    latest_frame = [None]
    boxes_fast   = []
    boxes_slow   = []
    lock         = threading.Lock()
    stop_flag    = [False]
    prev_time    = [time.time()]

    # ---- 快线程：yolov8s-world，imgsz=640，每2帧，抓大物体 ----
    def fast_loop():
        idx = 0
        while not stop_flag[0]:
            with lock:
                f = latest_frame[0]
            if f is None:
                time.sleep(0.005); continue
            idx += 1
            if idx % 2 != 0:
                time.sleep(0.005); continue
            results = model_fast.predict(f, imgsz=640, conf=0.30, verbose=False)
            boxes = []
            for r in results:
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    boxes.append((x1, y1, x2, y2,
                                  r.names[int(b.cls[0])],
                                  float(b.conf[0]), "fast"))
            with lock:
                boxes_fast.clear()
                boxes_fast.extend(boxes)

    # ---- 慢线程：yolov8m-world，imgsz=960，每8帧，抓小物体 ----
    def slow_loop():
        idx = 0
        while not stop_flag[0]:
            with lock:
                f = latest_frame[0]
            if f is None:
                time.sleep(0.01); continue
            idx += 1
            if idx % 8 != 0:
                time.sleep(0.01); continue
            results = model_slow.predict(f, imgsz=960, conf=0.25, verbose=False)
            boxes = []
            for r in results:
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    boxes.append((x1, y1, x2, y2,
                                  r.names[int(b.cls[0])],
                                  float(b.conf[0]), "slow"))
            with lock:
                boxes_slow.clear()
                boxes_slow.extend(boxes)

    threading.Thread(target=fast_loop, daemon=True).start()
    threading.Thread(target=slow_loop, daemon=True).start()

    # ---- 控制窗口（含关闭和截图按钮） ----
    ctrl = tk.Toplevel()
    ctrl.title("摄像头控制")
    ctrl.geometry("260x110")
    ctrl.resizable(False, False)
    ctrl.configure(bg="#1a1a2e")
    ctrl.attributes("-topmost", True)   # 始终置顶

    tk.Label(ctrl, text="摄像头运行中", font=("Consolas", 11),
             bg="#1a1a2e", fg="#00d4ff").pack(pady=(14, 8))

    btn_row = tk.Frame(ctrl, bg="#1a1a2e")
    btn_row.pack()

    def on_snapshot():
        with lock:
            f = latest_frame[0]
        if f is not None:
            name = f"results/camera_{int(time.time())}.jpg"
            cv2.imwrite(name, f)
            print("Saved:", name)

    def on_close():
        stop_flag[0] = True

    tk.Button(btn_row, text="📷  截图", font=("Consolas", 10, "bold"),
              width=10, height=1, bg="#0f3460", fg="#fff",
              relief="flat", cursor="hand2",
              command=on_snapshot).pack(side="left", padx=8)

    tk.Button(btn_row, text="⏹  关闭摄像头", font=("Consolas", 10, "bold"),
              width=14, height=1, bg="#c0392b", fg="#fff",
              relief="flat", cursor="hand2",
              command=on_close).pack(side="left", padx=8)

    # ---- 主循环：读帧+显示，永远不等检测 ----
    while not stop_flag[0]:
        ret, frame = cap.read()
        if not ret:
            break

        with lock:
            latest_frame[0] = frame.copy()
            all_boxes = list(boxes_fast) + list(boxes_slow)

        # ---- NMS 去重：合并两个线程的结果，消除重复框 ----
        if all_boxes:
            _bx = np.array([[b[0],b[1],b[2],b[3]] for b in all_boxes], dtype=np.float32)
            _sc = np.array([b[5] for b in all_boxes], dtype=np.float32)
            keep_idx = nms_boxes(_bx, _sc, iou_threshold=0.55)
            all_boxes = [all_boxes[i] for i in keep_idx]

        labels = []
        for x1, y1, x2, y2, label, conf_val, src in all_boxes:
            color = (0, 255, 0) if src == "fast" else (0, 220, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf_val:.2f}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, color, 2)
            labels.append(label)

        now = time.time()
        fps = 1 / max(now - prev_time[0], 0.0001)
        prev_time[0] = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(frame, f"Classes: {len(CAMERA_CLASSES)}", (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 255), 2)

        counts = Counter(labels)
        y = 85
        for k, v in counts.items():
            cv2.putText(frame, f"{k}: {v}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
            y += 24

        cv2.imshow("Camera Detection", frame)
        cv2.waitKey(1)

        # 让tkinter控制窗口保持响应
        try:
            ctrl.update()
        except Exception:
            break

    stop_flag[0] = True
    cap.release()
    cv2.destroyAllWindows()
    try:
        ctrl.destroy()
    except Exception:
        pass

# ==========================================
# IMAGE
# ==========================================


def detect_with_tiling(model, image, tile_size=1280, overlap=0.25,
                        conf=0.12, iou=0.70, on_progress=None):
    """
    on_progress(current, total, status) 是进度回调，
    每完成一个步骤就调用一次，让外部更新进度条。
    """
    h, w = image.shape[:2]
    stride = int(tile_size * (1 - overlap))
    all_boxes, all_scores, all_labels = [], [], []

    # 先算出总步骤数，让进度条知道分母
    ys = xs = []
    if h > tile_size or w > tile_size:
        ys = sorted(set(max(0, y) for y in list(range(0, h-tile_size+1, stride)) + ([h-tile_size] if h > tile_size else [])))
        xs = sorted(set(max(0, x) for x in list(range(0, w-tile_size+1, stride)) + ([w-tile_size] if w > tile_size else [])))
    total_steps = 1 + len(ys) * len(xs)   # 1 次全图 + N 块分块
    done = 0

    # 第1步：全图检测
    if on_progress:
        on_progress(done, total_steps, "全图扫描中...")
    for r in model.predict(image, imgsz=1280, conf=conf, iou=iou, verbose=False):
        for b in r.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            all_boxes.append([x1, y1, x2, y2])
            all_scores.append(float(b.conf[0]))
            all_labels.append(r.names[int(b.cls[0])])
    done += 1

    # 第2步起：分块检测
    for y0 in ys:
        for x0 in xs:
            if on_progress:
                on_progress(done, total_steps, f"分块检测中... ({done}/{total_steps})")
            tile = image[y0:min(y0+tile_size,h), x0:min(x0+tile_size,w)]
            for r in model.predict(tile, imgsz=tile_size, conf=conf, iou=iou, verbose=False):
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    all_boxes.append([x1+x0, y1+y0, x2+x0, y2+y0])
                    all_scores.append(float(b.conf[0]))
                    all_labels.append(r.names[int(b.cls[0])])
            done += 1

    if on_progress:
        on_progress(total_steps, total_steps, "合并结果中...")

    if not all_boxes:
        return []
    keep = nms_boxes(np.array(all_boxes, dtype=np.float32),
                     np.array(all_scores, dtype=np.float32))
    return [(all_boxes[i][0], all_boxes[i][1], all_boxes[i][2], all_boxes[i][3],
             all_labels[i], all_scores[i]) for i in keep]


def image_detection(image_path):
    # ---- 进度条窗口 ----
    prog_win = tk.Toplevel()
    prog_win.title("识别中...")
    prog_win.geometry("380x130")
    prog_win.resizable(False, False)
    prog_win.configure(bg="#1a1a2e")
    prog_win.attributes("-topmost", True)

    tk.Label(prog_win, text=f"📂 {os.path.basename(image_path)}",
             font=("Consolas", 9), bg="#1a1a2e", fg="#888").pack(pady=(12, 4))

    status_var = tk.StringVar(value="加载模型中...")
    tk.Label(prog_win, textvariable=status_var,
             font=("Consolas", 10), bg="#1a1a2e", fg="#00d4ff").pack()

    import tkinter.ttk as ttk
    bar = ttk.Progressbar(prog_win, length=320, mode="determinate")
    bar.pack(pady=8)

    pct_var = tk.StringVar(value="0%")
    tk.Label(prog_win, textvariable=pct_var,
             font=("Consolas", 9), bg="#1a1a2e", fg="#555").pack()

    def update_progress(current, total, status):
        pct = int(current / total * 100) if total > 0 else 0
        bar["value"]   = pct
        status_var.set(status)
        pct_var.set(f"{pct}%")
        try:
            prog_win.update()
        except Exception:
            pass

    # ---- 开始检测 ----
    try:
        status_var.set("加载模型中...")
        prog_win.update()

        model = YOLOWorld(MODELS["image"])
        model.set_classes(IMAGE_CLASSES)

        image = cv2.imread(image_path)
        if image is None:
            prog_win.destroy()
            messagebox.showerror("错误", f"无法读取图片:\n{image_path}")
            return
        h, w = image.shape[:2]

        detections = detect_with_tiling(
            model, image,
            overlap=0.35,    # 加大重叠率，减少边缘漏检
            conf=0.10,       # 更低阈值，捕捉更多目标
            iou=0.70,
            on_progress=update_progress
        )

        update_progress(1, 1, "绘制结果中...")
        labels = []
        for x1, y1, x2, y2, label, conf_val in detections:
            labels.append(label)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(image, f"{label} {conf_val:.2f}", (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        save_path = os.path.join("results", os.path.basename(image_path))
        cv2.imwrite(save_path, image)
        print("Detected:", Counter(labels))
        print("Saved:", save_path)

    except Exception as e:
        try:
            prog_win.destroy()
        except Exception:
            pass
        messagebox.showerror("检测出错", str(e))
        return

    try:
        prog_win.destroy()
    except Exception:
        pass

    # ---- 显示结果 ----
    display = image
    if w > 1280 or h > 1280:
        scale = 1280 / max(w, h)
        display = cv2.resize(image, (int(w*scale), int(h*scale)))
    cv2.imshow("Image Detection", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ==========================================
# VIDEO
# ==========================================

def video_detection(video_path):
    print("Loading YOLO-World s (video mode)...")
    model = YOLOWorld(MODELS["video"])
    model.set_classes(VIDEO_CLASSES)

    if not os.path.exists(video_path):
        print("Video not found."); return

    cap    = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    delay  = max(1, int(1000 / fps) if fps > 0 else 33)

    writer = cv2.VideoWriter(
        "results/video_output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 25,
        (width, height)
    )

    latest_frame = [None]
    latest_boxes = []
    lock         = threading.Lock()
    stop_flag    = [False]

    def detect_loop():
        skip = 0
        while not stop_flag[0]:
            with lock:
                f = latest_frame[0]
            if f is None:
                time.sleep(0.005); continue
            skip += 1
            if skip % 6 != 0:       # 每6帧检测一次，给l模型留出时间
                time.sleep(0.005); continue
            results = model.predict(f, imgsz=640, conf=0.20, verbose=False)
            boxes = []
            for r in results:
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    boxes.append((x1, y1, x2, y2, r.names[int(b.cls[0])], float(b.conf[0])))
            with lock:
                latest_boxes.clear()
                latest_boxes.extend(boxes)

    threading.Thread(target=detect_loop, daemon=True).start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        with lock:
            latest_frame[0] = frame.copy()
            boxes_now = list(latest_boxes)

        for x1, y1, x2, y2, label, conf_val in boxes_now:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf_val:.2f}", (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        writer.write(frame)
        cv2.imshow("Video Detection", frame)
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    stop_flag[0] = True
    cap.release(); writer.release()
    cv2.destroyAllWindows()
    print("Saved: results/video_output.mp4")


# ==========================================
# GUI
# ==========================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv"}


class App(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Detection System")
        self.geometry("600x420")
        self.resizable(False, False)
        self.configure(bg="#1a1a2e")
        self.mode = tk.StringVar(value="image")
        self._build_ui()

    def _build_ui(self):
        tk.Label(self, text="AI DETECTION SYSTEM", font=("Consolas", 18, "bold"),
                 bg="#1a1a2e", fg="#00d4ff").pack(pady=(24, 4))
        tk.Label(self, text="选择模式，然后拖入文件或点击启动摄像头",
                 font=("Consolas", 10), bg="#1a1a2e", fg="#888").pack(pady=(0, 16))

        btn_frame = tk.Frame(self, bg="#1a1a2e")
        btn_frame.pack()
        self.mode_btns = {}
        for text, val in [("🖼  图片识别", "image"), ("🎬  视频检测", "video"), ("📷  摄像头", "camera")]:
            b = tk.Button(btn_frame, text=text, font=("Consolas", 11, "bold"),
                          width=14, height=2, bg="#16213e", fg="#aaa",
                          activebackground="#0f3460", activeforeground="#fff",
                          relief="flat", cursor="hand2",
                          command=lambda v=val: self._set_mode(v))
            b.pack(side="left", padx=8)
            self.mode_btns[val] = b

        self.drop_frame = tk.Frame(self, width=520, height=140, bg="#16213e",
                                   highlightbackground="#00d4ff", highlightthickness=2)
        self.drop_frame.pack(pady=20)
        self.drop_frame.pack_propagate(False)

        self.drop_label = tk.Label(self.drop_frame, text="将图片拖入此处",
                                   font=("Consolas", 13), bg="#16213e", fg="#555")
        self.drop_label.place(relx=0.5, rely=0.5, anchor="center")

        for w in (self.drop_frame, self.drop_label):
            w.drop_target_register(DND_FILES)
            w.dnd_bind("<<Drop>>", self._on_drop)

        self.cam_btn = tk.Button(self, text="▶  启动摄像头",
                                 font=("Consolas", 12, "bold"), bg="#0f3460", fg="#00d4ff",
                                 activebackground="#00d4ff", activeforeground="#000",
                                 relief="flat", cursor="hand2", height=2, width=20,
                                 command=self._start_camera)

        self.status = tk.Label(self, text="就绪", font=("Consolas", 9),
                               bg="#1a1a2e", fg="#555")
        self.status.pack(side="bottom", pady=8)
        self._set_mode("image")

    def _set_mode(self, mode):
        self.mode.set(mode)
        for val, btn in self.mode_btns.items():
            btn.configure(bg="#0f3460" if val == mode else "#16213e",
                          fg="#00d4ff" if val == mode else "#aaa")
        if mode == "camera":
            self.drop_frame.pack_forget()
            self.cam_btn.pack(pady=20)
        else:
            self.cam_btn.pack_forget()
            self.drop_frame.pack(pady=20)
            self.drop_label.configure(text="将图片拖入此处" if mode == "image" else "将视频拖入此处")

    def _on_drop(self, event):
        path = event.data.strip().strip("{}").split("} {")[0]
        ext  = os.path.splitext(path)[1].lower()
        mode = self.mode.get()
        if mode == "image":
            if ext not in IMAGE_EXTS:
                messagebox.showwarning("格式错误", f"支持格式: {', '.join(IMAGE_EXTS)}"); return
            self._set_status(f"识别中: {os.path.basename(path)}")
            threading.Thread(target=self._run_image, args=(path,), daemon=True).start()
        elif mode == "video":
            if ext not in VIDEO_EXTS:
                messagebox.showwarning("格式错误", f"支持格式: {', '.join(VIDEO_EXTS)}"); return
            self._set_status(f"检测中: {os.path.basename(path)}")
            threading.Thread(target=self._run_video, args=(path,), daemon=True).start()

    def _run_image(self, path):
        try:
            image_detection(path)
            self._set_status("完成！结果已保存到 results/")
        except Exception as e:
            self._set_status(f"错误: {e}"); messagebox.showerror("错误", str(e))

    def _run_video(self, path):
        try:
            video_detection(path)
            self._set_status("完成！已保存到 results/video_output.mp4")
        except Exception as e:
            self._set_status(f"错误: {e}"); messagebox.showerror("错误", str(e))

    def _start_camera(self):
        self._set_status("摄像头运行中，按 Q 退出...")
        threading.Thread(target=self._run_camera, daemon=True).start()

    def _run_camera(self):
        try:
            camera_detection()
            self._set_status("摄像头已关闭")
        except Exception as e:
            self._set_status(f"错误: {e}")

    def _set_status(self, msg):
        self.status.configure(text=msg)


if __name__ == "__main__":
    app = App()
    app.mainloop()
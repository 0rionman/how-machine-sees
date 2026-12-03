"""Image validation, model inference and portable exports."""
from pathlib import Path
from io import BytesIO, StringIO
import csv
import hashlib
import json
import logging
import os
from logging.handlers import RotatingFileHandler
import threading
import time
import warnings

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000
CLASSES = {0: "plane", 1: "car", 2: "ship"}
LABELS = {"plane": "Самолёт", "car": "Автомобиль", "ship": "Корабль"}
COLORS = {"plane": "#2563eb", "car": "#059669", "ship": "#d97706"}


def decode_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Выберите изображение размером до 20 МБ.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Поддерживаются JPEG, PNG и WebP.")
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Изображение слишком большое: максимум 40 миллионов пикселей.")
                source.load()
                oriented = ImageOps.exif_transpose(source).convert("RGBA")
                background = Image.new("RGBA", oriented.size, "white")
                return Image.alpha_composite(background, oriented).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Файл повреждён или не является поддерживаемым изображением.") from exc


def manifest():
    return json.loads((ROOT / "models/manifest.json").read_text())


class Detector:
    def __init__(self, model_id):
        config_dir = ROOT / ".ultralytics"
        config_dir.mkdir(exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
        import torch
        from ultralytics import YOLO, RTDETR
        self.info = manifest()[model_id]
        path = ROOT / "models" / self.info["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.info["sha256"]:
            raise ValueError("Контрольная сумма весов не совпала. Восстановите файл модели.")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = (YOLO if self.info["kind"] == "YOLO" else RTDETR)(str(path))
        if self.model.names != CLASSES:
            raise ValueError("Классы модели не соответствуют проекту.")
        self.lock = threading.Lock()

    def predict(self, image, confidence):
        if not 0.01 <= confidence <= 0.95:
            raise ValueError("Порог должен быть от 0.01 до 0.95.")
        with self.lock:
            result = self.model.predict(image, imgsz=640, conf=confidence,
                                        max_det=300, device=self.device, verbose=False)[0]
            rows = []
            for box in result.boxes.cpu():
                cls = int(box.cls.item())
                coords = [float(x) for x in box.xyxy[0].tolist()]
                coords = [max(0.0, min(value, float(limit)))
                          for value, limit in zip(coords, (image.width, image.height,
                                                          image.width, image.height))]
                if coords[2] <= coords[0] or coords[3] <= coords[1]:
                    continue
                rows.append(dict(class_id=cls, label=CLASSES[cls],
                                 confidence=float(box.conf.item()),
                                 x_min=coords[0], y_min=coords[1],
                                 x_max=coords[2], y_max=coords[3]))
            return rows


def render(image, rows):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    size = max(12, min(26, image.width // 70))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    for r in rows:
        xy = [r[k] for k in ("x_min", "y_min", "x_max", "y_max")]
        color = COLORS[r["label"]]
        draw.rectangle(xy, outline=color, width=max(2, image.width // 500))
        title = f'{r["label"]} {r["confidence"]:.2f}'
        origin = (max(0, xy[0]), max(0, xy[1] - size - 5))
        rect = draw.textbbox(origin, title, font=font)
        draw.rectangle(rect, fill=color)
        draw.text(origin, title, fill="white", font=font)
    output = BytesIO()
    result.save(output, format="PNG")
    return output.getvalue()


def exports(rows, model_id, confidence, dimensions, seconds):
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=["class_id", "label", "confidence",
        "x_min", "y_min", "x_max", "y_max"])
    writer.writeheader()
    writer.writerows(rows)
    meta = dict(model=model_id, weights_sha256=manifest()[model_id]["sha256"],
                confidence_threshold=confidence, width=dimensions[0], height=dimensions[1],
                coordinate_system="pixels_xyxy_after_exif_orientation", imgsz=640,
                elapsed_seconds=seconds, detections=rows)
    return text.getvalue().encode("utf-8-sig"), json.dumps(meta, indent=2).encode("utf-8")


def log_event(model_id, width, height, seconds, count, status):
    logger = logging.getLogger("cv_app")
    if not logger.handlers:
        (ROOT / "logs").mkdir(exist_ok=True)
        handler = RotatingFileHandler(ROOT / "logs/events.jsonl", maxBytes=1_000_000,
                                      backupCount=2, encoding="utf-8")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    logger.info(json.dumps(dict(timestamp=time.time(), model=model_id, width=width,
        height=height, elapsed_seconds=seconds, detections=count, status=status)))

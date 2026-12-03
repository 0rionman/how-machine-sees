import json
import time
from pathlib import Path
from core import Detector, decode_image, render, exports, ROOT

if __name__ == "__main__":
    examples = sorted((ROOT / "examples").glob("*.jpg"))
    if not examples:
        raise SystemExit('Add your JPEG example images to app/examples before the smoke test.')
    report = []
    for model_id in ["yolo11s", "rtdetr_l"]:
        confidence = {"yolo11s": 0.30, "rtdetr_l": 0.50}[model_id]
        started = time.perf_counter()
        detector = Detector(model_id)
        load_seconds = time.perf_counter() - started
        for path in examples:
            image = decode_image(path.read_bytes())
            start = time.perf_counter()
            rows = detector.predict(image, confidence)
            seconds = time.perf_counter() - start
            assert all(0 <= r["confidence"] <= 1
                       and 0 <= r["x_min"] < r["x_max"] <= image.width
                       and 0 <= r["y_min"] < r["y_max"] <= image.height for r in rows)
            png = render(image, rows)
            csv, metadata = exports(rows, model_id, confidence, image.size, seconds)
            assert json.loads(metadata)["confidence_threshold"] == confidence
            item = dict(model=model_id, confidence=confidence, example=path.name, device=detector.device,
                        load_seconds=load_seconds, inference_seconds=seconds,
                        detections=len(rows), export_png_bytes=len(png))
            report.append(item)
            print(json.dumps(item), flush=True)
        del detector
    (ROOT / "verification.json").write_text(json.dumps(report, indent=2))

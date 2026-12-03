from io import BytesIO
import json
import pytest
from PIL import Image
import core


def encoded(mode="RGB", fmt="PNG"):
    b = BytesIO()
    Image.new(mode, (40, 30)).save(b, fmt)
    return b.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_supported_images(fmt):
    assert core.decode_image(encoded(fmt=fmt)).size == (40, 30)


def test_invalid_and_oversize(monkeypatch):
    for data in [b"", b"not an image"]:
        with pytest.raises(ValueError):
            core.decode_image(data)
    monkeypatch.setattr(core, "MAX_BYTES", 10)
    with pytest.raises(ValueError):
        core.decode_image(encoded())


def test_pixel_limit(monkeypatch):
    monkeypatch.setattr(core, "MAX_PIXELS", 100)
    with pytest.raises(ValueError):
        core.decode_image(encoded())


def test_transparent_background():
    im = core.decode_image(encoded("RGBA"))
    assert im.getpixel((0, 0)) == (255, 255, 255)


def test_empty_and_nonempty_exports():
    row = dict(class_id=2, label="ship", confidence=.7, x_min=1, y_min=2, x_max=20, y_max=25)
    for rows in [[], [row]]:
        png = core.render(Image.new("RGB", (40, 30)), rows)
        assert Image.open(BytesIO(png)).size == (40, 30)
        csv, metadata = core.exports(rows, "yolo11s", .25, (40, 30), .4)
        assert "x_min" in csv.decode("utf-8-sig")
        assert json.loads(metadata)["detections"] == rows


def test_ui_workflow(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    # A synthetic fixture keeps UI tests independent of competition photographs.
    example = tmp_path / 'fixture.jpg'
    Image.new('RGB', (40, 40), 'white').save(example)
    original_glob = core.Path.glob
    def example_glob(path, pattern):
        if path == core.ROOT / 'examples' and pattern == '*.jpg':
            return iter([example])
        return original_glob(path, pattern)
    monkeypatch.setattr(core.Path, 'glob', example_glob)
    class FakeDetector:
        device = "cpu"
        def __init__(self, model_id):
            self.model_id = model_id
        def predict(self, image, confidence):
            return [] if confidence > .8 else [dict(class_id=2, label="ship", confidence=.8,
                  x_min=2, y_min=2, x_max=30, y_max=30)]
    monkeypatch.setattr(core, "Detector", FakeDetector)
    at = AppTest.from_file(str(core.ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    # Source radio is in main; settings radio is in sidebar.
    next(r for r in at.radio if r.label == "Источник изображения").set_value("Посмотреть пример").run()
    next(b for b in at.button if b.label == "Найти объекты").click().run()
    assert not at.exception
    assert len(at.metric) == 4
    assert len(at.get("download_button")) == 3
    at.slider[0].set_value(.95).run()
    assert len(at.metric) == 0  # stale predictions cleared
    next(b for b in at.button if b.label == "Найти объекты").click().run()
    assert any("не найдены" in i.value for i in at.info)
    next(r for r in at.radio if r.label == "Модель").set_value("YOLO11s · скорость").run()
    assert len(at.metric) == 0
    assert not at.exception

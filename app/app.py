import hashlib
import time
from pathlib import Path
import streamlit as st
from core import Detector, decode_image, exports, render, log_event

st.set_page_config(page_title="Как машина видит", page_icon="✈", layout="wide")


@st.cache_resource(max_entries=2)
def load_detector(model_id):
    return Detector(model_id)


st.title("Как машина видит")
st.write("Самолёты, автомобили и корабли на снимках сверху")
with st.sidebar:
    st.header("Настройки")
    selected = st.radio("Модель", ["RT-DETR-L · качество", "YOLO11s · скорость"])
    model_id = "rtdetr_l" if selected.startswith("RT") else "yolo11s"
    default_confidence = {
        "rtdetr_l": 0.50,
        "yolo11s": 0.30,
    }[model_id]

    confidence = st.slider(
        "Порог уверенности",
        min_value=0.01,
        max_value=0.95,
        value=default_confidence,
        step=0.01,
        key=f"confidence_{model_id}",
    )

    st.caption(
        f"Рабочий порог {default_confidence:.2f} проверен по macro-F1 "
        "на 715 изображениях validation с обновлённой разметкой. "
        "Повышение порога уменьшает число обнаружений, "
        "но может убрать настоящие объекты."
    )
    st.divider()
    st.caption("Модель работает локально. Фотографии не сохраняются на диск. В журнал попадают только время обработки, размер изображения и количество обнаружений.")

source = st.radio("Источник изображения", ["Загрузить файл", "Посмотреть пример"], horizontal=True)
data = None
if source == "Загрузить файл":
    uploaded = st.file_uploader("Изображение JPEG, PNG или WebP · до 20 МБ",
                                type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        data = uploaded.getvalue()
else:
    examples = sorted((Path(__file__).parent / "examples").glob("*.jpg"))
    if examples:
        example = st.selectbox("Пример", examples, format_func=lambda p: "Море и корабли" if p.name.startswith("a053") else "Снимок из набора данных")
        data = example.read_bytes()
    else:
        st.info("Примеры не найдены. Загрузите своё изображение.")

if data is None:
    st.info("Загрузите снимок или выберите пример. Приложение покажет найденные объекты и позволит скачать результат.")
    st.session_state.pop("prediction", None)
else:
    try:
        picture = decode_image(data)
    except ValueError as exc:
        st.error(str(exc))
        st.session_state.pop("prediction", None)
        st.stop()
    signature = (hashlib.sha256(data).hexdigest(), model_id, confidence)
    stored = st.session_state.get("prediction")
    if stored and stored["signature"] != signature:
        st.session_state.pop("prediction", None)
        stored = None
    st.caption(f"Размер: {picture.width} × {picture.height} пикселей")
    if st.button("Найти объекты", type="primary"):
        start = time.perf_counter()
        try:
            with st.spinner("Модель анализирует изображение. Первый запуск включает загрузку весов…"):
                detector = load_detector(model_id)
                rows = detector.predict(picture, confidence)
                elapsed = time.perf_counter() - start
                png = render(picture, rows)
                csv_data, json_data = exports(rows, model_id, confidence, picture.size, elapsed)
                stored = dict(signature=signature, rows=rows, elapsed=elapsed, png=png,
                    csv=csv_data, json=json_data, device=str(detector.device))
                st.session_state["prediction"] = stored
                log_event(model_id, picture.width, picture.height, elapsed, len(rows), "ok")
        except Exception as exc:
            log_event(model_id, picture.width, picture.height, time.perf_counter()-start, 0, type(exc).__name__)
            st.error("Не удалось выполнить обработку. Проверьте наличие весов и доступную память. Попробуйте YOLO11s или перезапустите приложение.")
            with st.expander("Сведения об ошибке"):
                st.code(f"{type(exc).__name__}: {exc}")
    left, right = st.columns(2)
    left.image(picture, caption="Исходное изображение", width="stretch")
    if stored:
        right.image(stored["png"], caption="Обнаруженные объекты", width="stretch")
        counts = {name: sum(r["label"] == name for r in stored["rows"]) for name in ["plane", "car", "ship"]}
        cols = st.columns(4)
        for col, title, value in zip(cols, ["Самолёты", "Автомобили", "Корабли", "Время, с"], [counts["plane"], counts["car"], counts["ship"], f'{stored["elapsed"]:.2f}']):
            col.metric(title, value)
        st.caption("Время включает загрузку модели при первом запуске и подготовку предсказаний. Это измерение приложения, не только нейросети.")
        if not stored["rows"]:
            st.info("При выбранном пороге объекты не найдены. Это не доказывает, что на снимке их нет.")
        else:
            st.dataframe(stored["rows"], hide_index=True, width="stretch")
        downloads = st.columns(3)
        downloads[0].download_button("Скачать изображение", stored["png"], "detections.png", "image/png")
        downloads[1].download_button("Скачать CSV", stored["csv"], "detections.csv", "text/csv")
        downloads[2].download_button("Скачать JSON", stored["json"], "detections.json", "application/json")
    else:
        right.info("Нажмите «Найти объекты», чтобы получить результат с выбранными настройками.")

with st.expander("О моделях и ограничениях"):
    st.write("Основная модель RT-DETR-L обучена на 2873 изображениях с исходной разметкой. YOLO11s обновлена: 2862 изображения с обновлённой обучающей разметкой. Обе модели оценены на одних и тех же 715 изображениях с обновлённой разметкой.")
    st.write("Рабочие пороги: YOLO11s — 0,30; RT-DETR-L — 0,50. Macro-F1 при этих порогах: 0,8675 и 0,8785 соответственно. Для YOLO11s точный максимум сетки получен при 0,29 (0,8694); сохранён близкий рабочий порог 0,30. RT-DETR-L остаётся основной моделью по macro-F1. Пороги и веса выбирались с использованием validation; это не независимая тестовая оценка. В разметке обнаружены пропуски объектов. Результаты групповых фолдов относятся к отдельным обучениям; их веса здесь не используются.")
    st.write("Маленькие корабли, размытые объекты и необычные ракурсы могут быть пропущены. Возможны ложные обнаружения. Проверка похожих сцен была автоматической с выборочным визуальным контролем. Приложение предназначено для учебной демонстрации; его результаты требуют проверки человеком.")

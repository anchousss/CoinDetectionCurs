"""Streamlit-клиент для Coin Detector API."""
from __future__ import annotations

import base64

import requests
import streamlit as st
from PIL import Image, ImageDraw

import os
import streamlit as st

API_URL = (
    st.secrets.get("API_URL")
    or os.getenv("API_URL")
    or "http://localhost:8000"
).rstrip("/")

TIMEOUT = 30

st.set_page_config(page_title="Coin Detector", layout="wide")
st.title("Детектирование монет и оценка диаметра")


@st.cache_data(ttl=10)
def api_health() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def draw_boxes(
    image: Image.Image,
    coins: list[dict],
    reference_bbox: list[float] | None = None,
) -> Image.Image:
    img = image.copy()
    draw = ImageDraw.Draw(img)
    ref_tuple = tuple(reference_bbox) if reference_bbox else None

    for c in coins:
        x1, y1, x2, y2 = c["bbox"]
        is_ref = ref_tuple is not None and tuple(c["bbox"]) == ref_tuple
        color = (0, 128, 255) if is_ref else (255, 0, 0)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        if c.get("diameter_mm") is not None:
            label = f"{c['diameter_mm']:.1f} mm"
        else:
            label = f"{c['diameter_px']:.0f} px"
        if is_ref:
            label = f"REF: {label}"
        draw.text((x1, max(y1 - 14, 0)), label, fill=color)
    return img


def show_results(
    payload: dict,
    image: Image.Image,
    reference_bbox: list[float] | None = None,
) -> None:
    coins = payload.get("coins", [])
    st.success(f"Обнаружено монет: {payload.get('count', len(coins))}")

    if not coins:
        st.info("На изображении монеты не найдены. Попробуйте другое фото.")
        return

    col_img, col_table = st.columns([2, 1])
    with col_img:
        st.image(
            draw_boxes(image, coins, reference_bbox=reference_bbox),
            caption="Результат детекции",
            use_container_width=True,
        )
    with col_table:
        table = [
            {
                "№": i + 1,
                "confidence": round(c["confidence"], 3),
                "d, px": round(c["diameter_px"], 1),
                "d, мм": (
                    round(c["diameter_mm"], 2)
                    if c.get("diameter_mm") is not None
                    else "—"
                ),
            }
            for i, c in enumerate(coins)
        ]
        st.dataframe(table, use_container_width=True)

    if payload.get("annotated_image_b64"):
        raw = base64.b64decode(payload["annotated_image_b64"])
        st.download_button(
            "Скачать размеченное изображение",
            data=raw,
            file_name="annotated.png",
            mime="image/png",
        )


# ---------------------------------------------------------- статус API
health = api_health()
if health is None:
    st.error(
        f"API недоступен по адресу {API_URL}. Запустите сервер: "
        f"`uvicorn src.api.main:app --reload`."
    )
    st.stop()
if not health.get("model_loaded"):
    st.warning(
        "Модель не загружена на сервере. Проверьте файл весов "
        "`models/yolo26n_coins.pt`."
    )


# ------------------------------------------------------------- UI
if "px_per_mm" not in st.session_state:
    st.session_state["px_per_mm"] = 0.0

mode = st.sidebar.radio(
    "Режим работы",
    ["Предсказание", "Калибровка по эталону"],
)

if mode == "Предсказание":
    st.sidebar.subheader("Параметры")
    px_per_mm = st.sidebar.number_input(
        "Масштаб, px/мм (опционально)",
        min_value=0.0,
        value=float(st.session_state["px_per_mm"]),
        step=0.01,
        help="Если известно — диаметр будет пересчитан в миллиметры.",
    )
    if px_per_mm > 0:
        st.session_state["px_per_mm"] = px_per_mm

    annotate = st.sidebar.checkbox("Запросить размеченное изображение", value=True)

    uploaded = st.file_uploader(
        "Загрузите фото монет", type=["jpg", "jpeg", "png"]
    )
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Исходное изображение", use_container_width=True)

        with st.spinner("Выполняется детекция…"):
            try:
                files = {
                    "file": (uploaded.name, uploaded.getvalue(), uploaded.type)
                }
                data: dict = {}
                if px_per_mm > 0:
                    data["px_per_mm"] = px_per_mm
                r = requests.post(
                    f"{API_URL}/predict",
                    files=files,
                    data=data,
                    params={"annotate": str(annotate).lower()},
                    timeout=TIMEOUT,
                )
            except requests.RequestException as exc:
                st.error(f"Ошибка соединения с API: {exc}")
                st.stop()

        if not r.ok:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            st.error(f"Ошибка API ({r.status_code}): {detail}")
        else:
            show_results(r.json(), image)

else:
    st.sidebar.subheader("Калибровка")
    ref_mm = st.sidebar.number_input(
        "Диаметр эталонной монеты, мм",
        min_value=1.0,
        value=20.5,  # 1 рубль
        step=0.1,
    )
    uploaded = st.file_uploader(
        "Фото с эталонной монетой", type=["jpg", "jpeg", "png"], key="calib"
    )
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Эталонное изображение", use_container_width=True)

        with st.spinner("Выполняется калибровка…"):
            try:
                files = {
                    "file": (uploaded.name, uploaded.getvalue(), uploaded.type)
                }
                r = requests.post(
                    f"{API_URL}/calibrate",
                    files=files,
                    data={"reference_diameter_mm": ref_mm},
                    timeout=TIMEOUT,
                )
            except requests.RequestException as exc:
                st.error(f"Ошибка соединения с API: {exc}")
                st.stop()

        if not r.ok:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            st.error(f"Ошибка API ({r.status_code}): {detail}")
        else:
            payload = r.json()
            scale = payload["px_per_mm"]
            st.session_state["px_per_mm"] = scale
            st.success(f"Масштаб: **{scale:.3f} px/мм**")

            ref = payload["reference_coin"]
            st.info(
                f"Эталон: d_px = **{ref['diameter_px']:.1f}**, "
                f"confidence = **{ref['confidence']:.3f}**, "
                f"d_мм = **{ref['diameter_mm']:.2f}**"
            )
            if len(payload["coins"]) > 1:
                st.warning(
                    f"На фото найдено {len(payload['coins'])} монет. "
                    "Эталон выбран автоматически по максимальной уверенности. "
                    "Для точной калибровки используйте фото с одной монетой."
                )

            show_results(
                {"coins": payload["coins"], "count": len(payload["coins"])},
                image,
                reference_bbox=ref["bbox"],
            )

"""Streamlit-интерфейс. Запуск: streamlit run web/app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd, streamlit as st
from inference import Forecaster

st.set_page_config(page_title="Прогноз спроса Rossmann", layout="wide")


@st.cache_resource
def load():
    return Forecaster()

fc = load()
st.title("Прогноз продаж магазина (ONNX Runtime)")
st.caption(f"Модель: {fc.version} · горизонт: {fc.H} дн. · история: {fc.last.date()} — последняя известная дата")
c1, c2, c3 = st.columns(3)
store = c1.selectbox("Магазин", sorted(fc.stores))
start = c2.date_input("Дата начала прогноза", value=(fc.last - pd.Timedelta(days=13)).date(),
                      min_value=(fc.first + pd.Timedelta(days=fc.need_days + 1)).date(), max_value=(fc.last + pd.Timedelta(days=fc.H)).date())
days = c3.slider("Сколько дней показать", 1, 14, 7)
rows = []
for i in range(days):
    d = pd.Timestamp(start) + pd.Timedelta(days=i)
    try:
        r = fc.predict(store, d)
        a = fc.actual(store, d)
        rows.append({"Дата": str(d.date()), "Статус": "закрыт" if r["closed"] else "открыт", "Прогноз": None if r["closed"] else round(r["forecast"]), "Факт": a, "мс": r["inference_ms"]})
    except ValueError as e:
        st.warning(str(e)); break
if rows:
    t = pd.DataFrame(rows)
    st.line_chart(t.set_index("Дата")[["Прогноз", "Факт"]])
    st.dataframe(t, use_container_width=True)
    ok = t.dropna()
    if len(ok): st.metric("WAPE на показанных днях", f"{abs(ok['Факт'] - ok['Прогноз']).sum() / ok['Факт'].sum() * 100:.1f}%")
st.info("Демо-приложение. Модель учебная: не использовать для реальных закупок без дополнительной проверки.")

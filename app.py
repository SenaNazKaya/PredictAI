import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
V12 = BASE / "models/v12"
V12_NAME = "PredictAI V12 GRU Ensemble"

st.set_page_config(
    page_title="PredictAI | Intelligence",
    page_icon="✈️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1424;
    color: #e2e8f0;
}
[data-testid="stMetric"] {
    background: #172438;
    border: 1px solid #263b55;
    padding: 18px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

MODELS = {
    "LSTM V1": ("lstm_model.keras", "", 1),
    "GRU V1": ("gru_model.keras", "", 1),
    "CNN-BiGRU-Attention V2": (
        "v2/hybrid_model.keras", "v2", 125
    ),
    "NO_CAP V3": (
        "v3/NO_CAP.keras", "v2", 150
    ),
    "Optuna V4": (
        "v4/trial_17.keras", "v2", 150
    )
}

@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(
        BASE / path, compile=False
    )

@st.cache_resource
def load_preprocessing(folder):
    directory = BASE / folder

    with open(directory / "config.json") as f:
        config = json.load(f)

    scaler = joblib.load(
        directory / "scaler.pkl"
    )

    return config, scaler

@st.cache_data
def load_data():
    columns = (
        ["engine_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    data = pd.read_csv(
        BASE / "data/test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=columns
    )

    rul = pd.read_csv(
        BASE / "data/RUL_FD001.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    results = pd.read_csv(BASE / "v5/final_results.csv") if (BASE / "v5/final_results.csv").exists() else pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])

    predictions = pd.read_csv(BASE / "v5/final_predictions.csv") if (BASE / "v5/final_predictions.csv").exists() else pd.DataFrame({"engine_id": sorted(data.engine_id.unique()), "Actual_RUL": rul.RUL.to_numpy()})

    if (V12 / "ensemble_results.csv").exists():
        v12 = pd.read_csv(V12 / "ensemble_results.csv")
        raw = v12.loc[v12.Protocol == "Raw", ["Model", "MAE", "RMSE", "R2"]].copy()
        raw["Model"] = V12_NAME
        historical = pd.DataFrame([
            {"Model":"V6 Hybrid", "MAE":13.1668, "RMSE":17.6022, "R2":0.8206},
            {"Model":"V8 Weighted Ensemble", "MAE":12.9694, "RMSE":16.9951, "R2":0.8327},
            {"Model":"V10 Seed Ensemble", "MAE":13.1234, "RMSE":17.6977, "R2":0.8186},
        ])
        results = pd.concat([results, historical, raw], ignore_index=True)
        vp = pd.read_csv(V12 / "predictions.csv")
        predictions = predictions.merge(vp[["Engine", "Predicted"]].rename(columns={"Engine":"engine_id", "Predicted":V12_NAME}), on="engine_id", how="left", validate="one_to_one")
    return data, rul, results, predictions


def infer(path, folder, scale, engine):
    model = load_model(path)
    config, scaler = load_preprocessing(folder)

    features = config["features"]
    window = int(model.input_shape[1])

    values = scaler.transform(engine[features])

    if len(values) < window:
        values = np.pad(
            values,
            ((window-len(values), 0), (0, 0)),
            mode="edge"
        )

    x = values[-window:].astype(np.float32)
    x = x.reshape(1, window, len(features))

    prediction = model(
        x, training=False
    ).numpy().item()

    return max(0.0, prediction * scale)


@st.cache_resource
def load_v12():
    config = json.loads((V12 / "config.json").read_text())
    scaler = joblib.load(V12 / "scaler.pkl")
    models = [tf.keras.models.load_model(V12 / f"model_seed_{seed}.keras", compile=False) for seed in config["seeds"]]
    return config, scaler, models


def predict_v12(engine):
    config, scaler, models = load_v12()
    df = engine.sort_values(["engine_id", "cycle"]).copy()
    for sensor in config["sensors"]:
        g = df.groupby("engine_id")[sensor]
        df[sensor + "_ema"] = g.transform(lambda x: x.ewm(span=10, adjust=False).mean())
        df[sensor + "_trend"] = g.diff(5).fillna(0) / 5
        df[sensor + "_std"] = g.transform(lambda x: x.rolling(10, min_periods=2).std()).fillna(0)
    df["age"] = df.cycle.astype(float)
    values = scaler.transform(df[config["features"]])
    window = int(config["window"])
    if len(values) < window:
        values = np.pad(values, ((window-len(values), 0), (0, 0)), mode="edge")
    x = values[-window:].astype(np.float32)[None, :, :]
    preds = np.array([m(x, training=False).numpy().item() * config["target_scale"] for m in models])
    if not np.isfinite(preds).all():
        raise ValueError("V12 tahminleri sonlu değil.")
    return float(preds.mean()), float(preds.std(ddof=1))


def predict(model_name, engine):
    if model_name == V12_NAME:
        return predict_v12(engine)[0]


    if model_name != "Ensemble V5":
        path, folder, scale = MODELS[model_name]
        return infer(path, folder, scale, engine)

    with open(BASE / "v5/ensemble_config.json") as f:
        config = json.load(f)

    values = np.array([
        infer(
            f"v4/trial_{trial}.keras",
            "v2", 150, engine
        )
        for trial in config["trials"]
    ])

    if config["method"] == "weighted":
        return float(
            values @ np.array(config["weights"])
        )

    if config["method"] == "median":
        return float(np.median(values))

    return float(np.mean(values))


if not (V12 / "config.json").exists():
    st.error("V12 dosyaları bulunamadı. ZIP arşivini models/v12 klasörüne açın.")
    st.stop()
data, rul, results, predictions = load_data()

st.sidebar.title("✈ PredictAI")
st.sidebar.caption("INTELLIGENT MAINTENANCE")

page = st.sidebar.radio(
    "Navigasyon",
    [
        "Kontrol Merkezi",
        "Motor Diagnostiği",
        "AI Laboratuvarı",
        "Proje Hakkında"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "NASA C-MAPSS FD001\n\n"
    "Akademik araştırma prototipi."
)

st.sidebar.caption(
    "Gerçek havacılık bakım kararları "
    "için doğrulanmamıştır."
)

if page == "Kontrol Merkezi":

    st.title("✈ PredictAI Control Center")

    st.caption(
        "Deep Learning Powered Predictive Maintenance"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test motorları", "100")
    c2.metric("V12 CV deneyleri", "27")
    c3.metric("Ensemble seed", "5")
    c4.metric("En iyi test RMSE", "15.03")

    st.subheader("Model performans karşılaştırması")
    st.caption("V6, V8 ve V10 değerleri önceki deney kayıtlarından aktarılmıştır; diğer değerler CSV dosyalarından okunur.")

    chart = px.bar(
        results.sort_values("RMSE"),
        x="RMSE",
        y="Model",
        orientation="h",
        color="RMSE",
        color_continuous_scale=[
            "#2dd4bf", "#2563eb"
        ],
        template="plotly_dark"
    )

    chart.update_layout(
        height=420,
        yaxis={"autorange": "reversed"},
        paper_bgcolor="#0b1424",
        plot_bgcolor="#0b1424"
    )

    st.plotly_chart(
        chart, width="stretch"
    )

    st.subheader("Öne çıkan model")

    st.success(V12_NAME)

    c1, c2, c3, c4 = st.columns(4)
    c4.metric("NASA Score", "364.75")

    c1.metric("MAE", "11.18")
    c2.metric("RMSE", "15.03")
    c3.metric("R²", "0.8692")

    st.caption(
        "V12, incelenen FD001 test sonuçlarında "
        "en düşük hatayı elde etmiştir."
    )


elif page == "Motor Diagnostiği":

    st.title("Motor Diagnostiği")

    c1, c2 = st.columns(2)

    with c1:
        engine_id = st.selectbox(
            "Motor seç",
            sorted(data.engine_id.unique())
        )

    with c2:
        model_name = st.selectbox(
            "Yapay zekâ modeli",
            [V12_NAME] + list(MODELS) + ["Ensemble V5"],
            index=0
        )

    engine = data[
        data.engine_id == engine_id
    ].sort_values("cycle")

    max_cycle = int(engine.cycle.max())

    cycle = st.slider(
        "Çalışma döngüsü",
        1, max_cycle, max_cycle
    )

    selected = engine[engine.cycle <= cycle]

    with st.spinner("Sensör verileri analiz ediliyor..."):
        try:
            if model_name == V12_NAME:
                prediction, spread = predict_v12(selected)
            else:
                prediction = predict(model_name, selected)
        except Exception as exc:
            st.error(f"Tahmin çalıştırılamadı: {exc}")
            st.stop()
    if model_name == V12_NAME:
        st.caption(f"Seed tahminlerinin standart sapması: {spread:.2f} döngü (kalibre edilmiş güven aralığı değildir).")
        if cycle == max_cycle:
            reference = pd.read_csv(V12 / "predictions.csv")
            expected = float(reference.loc[reference.Engine == engine_id, "Predicted"].iloc[0])
            difference = abs(prediction - expected)
            if difference <= 0.05:
                st.caption(f"Colab kayıtlı tahminiyle uyumlu (fark: {difference:.4f}).")
            else:
                st.warning(f"Colab tahminiyle fark: {difference:.4f}; ortam ve ön işleme kontrol edilmeli.")

    actual = (
        float(rul.iloc[int(engine_id)-1]["RUL"])
        + max_cycle - cycle
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Motor", f"ENG-{engine_id:03d}")
    c2.metric("Tahmini RUL", f"{prediction:.1f}")
    c3.metric("Gerçek RUL", f"{actual:.0f}")
    c4.metric(
        "Mutlak hata",
        f"{abs(actual-prediction):.1f}"
    )

    if prediction < 30:
        st.error("KRİTİK — Düşük tahmini RUL")
    elif prediction < 60:
        st.warning("UYARI — Orta düzey tahmini RUL")
    else:
        st.success("NORMAL — Yüksek tahmini RUL")

    st.caption(
        "Durum eşikleri yalnızca demo amaçlıdır. "
        "Gerçek RUL, veri setindeki etiketlerden "
        "hesaplanmaktadır."
    )

    if cycle < 60:
        st.caption(
            "Modelin gerektirdiği pencere uzunluğundan "
            "az veri varsa ilk ölçümle doldurma yapılır."
        )

    left, right = st.columns([1, 2])

    with left:

        limit = max(150, prediction, actual)

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            title={"text": "Remaining Useful Life"},
            gauge={
                "axis": {"range": [0, limit]},
                "bar": {"color": "#38bdf8"},
                "steps": [
                    {"range": [0, 30],
                     "color": "#991b1b"},
                    {"range": [30, 60],
                     "color": "#a16207"},
                    {"range": [60, limit],
                     "color": "#065f46"}
                ]
            }
        ))

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1424",
            height=350
        )

        st.plotly_chart(
            fig, width="stretch"
        )

    with right:

        sensors = [
            c for c in data.columns
            if c.startswith("sensor_")
        ]

        sensor = st.selectbox(
            "Sensör seç", sensors, index=1
        )

        fig = px.line(
            selected,
            x="cycle",
            y=sensor,
            template="plotly_dark",
            title="Sensör zaman serisi"
        )

        fig.update_traces(
            line_color="#38bdf8"
        )

        st.plotly_chart(
            fig, width="stretch"
        )


elif page == "AI Laboratuvarı":

    st.title("AI Research Laboratory")

    st.caption(
        "Model deneyleri ve performans analizi"
    )

    st.dataframe(
        results.round(4),
        width="stretch",
        hide_index=True
    )

    metric = st.selectbox(
        "Performans metriği",
        ["RMSE", "MAE", "R2"]
    )

    fig = px.bar(
        results,
        x="Model",
        y=metric,
        color="Model",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig, width="stretch"
    )

    st.subheader("Gerçek ve tahmin edilen RUL")

    selected_model = st.selectbox(
        "Karşılaştırılacak model",
        [
            c for c in predictions.columns
            if c not in ["engine_id", "Actual_RUL"]
        ],
        index=0
    )

    fig = px.scatter(
        predictions,
        x="Actual_RUL",
        y=selected_model,
        hover_data=["engine_id"],
        template="plotly_dark"
    )

    limit = max(
        predictions["Actual_RUL"].max(),
        predictions[selected_model].max()
    )

    fig.add_shape(
        type="line",
        x0=0, y0=0,
        x1=limit, y1=limit,
        line={"dash": "dash", "color": "#2dd4bf"}
    )

    st.plotly_chart(
        fig, width="stretch"
    )

    st.subheader("V12 kontrollü çapraz doğrulama")
    cv = pd.read_csv(V12 / "cv_summary.csv")
    st.dataframe(cv.round(4), width="stretch", hide_index=True)
    st.plotly_chart(px.bar(cv.sort_values("RMSE"), x="Candidate", y="RMSE", error_y="RMSE_STD", template="plotly_dark"), width="stretch")
    st.subheader("V12 test protokolleri ve bootstrap")
    for name in ["ensemble_results.csv", "seed_results.csv", "bootstrap.csv"]:
        st.dataframe(pd.read_csv(V12 / name).round(4), width="stretch", hide_index=True)
    st.subheader("En yüksek mutlak hatalı 10 motor")
    vp = pd.read_csv(V12 / "predictions.csv")
    st.dataframe(vp.nlargest(10, "Absolute_Error").round(4), width="stretch", hide_index=True)
    st.subheader("Optuna optimizasyon geçmişi")

    if (BASE / "v4/optimization_results.csv").exists():
        trials = pd.read_csv(
            BASE / "v4/optimization_results.csv"
        )

        trials = trials.sort_values("number")
        trials["Best_RMSE"] = trials["value"].cummin()

        fig = px.line(
            trials,
            x="number",
            y=["value", "Best_RMSE"],
            markers=True,
            template="plotly_dark"
        )

        st.plotly_chart(
            fig, width="stretch"
        )

    else:
        st.caption("Eski Optuna kayıt dosyası mevcut değil.")

    st.download_button(
        "Deney sonuçlarını indir",
        results.to_csv(index=False),
        file_name="PredictAI_Results.csv",
        mime="text/csv"
    )


else:

    st.title("PredictAI Hakkında")

    st.markdown("""
    ### Deep Learning Based Predictive Maintenance

    PredictAI, uçak motorlarının kalan kullanım
    ömrünü tahmin etmek amacıyla geliştirilmiş
    akademik bir derin öğrenme projesidir.

    **Veri seti:** NASA C-MAPSS FD001

    **Kullanılan yöntemler:**

    - Long Short-Term Memory
    - Gated Recurrent Unit
    - Convolutional Neural Network
    - Bidirectional GRU
    - Multi-Head Attention
    - Optuna Hyperparameter Optimization
    - Ensemble Learning

    **Nihai test performansı:**

    MAE: 11.1846

    RMSE: 15.0286

    R²: 0.8692

    NASA Score: 364.7499

    ### Araştırma bulgusu

    Doğrulama performansındaki iyileşmeler,
    test performansına her zaman yansımamıştır.

    V12 GRU, çapraz doğrulamada en düşük RMSE değerini elde etti.
    Beş seed ile eğitildi; tahminler ortalandı. GRU aday seçimine CV sonuçları görüldükten sonra dahil edildi.
    Test kümesi önceki deneylerde de kullanılmıştır.
    Bu nedenle test değerlendirmesi tamamen
    bağımsız bir model seçim değerlendirmesi değildir.

    ### Sınırlılıklar

    Sistem simülasyon verileriyle geliştirilmiştir.
    Gerçek uçak motorları üzerinde doğrulanmamıştır.
    """)

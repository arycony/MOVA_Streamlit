import io
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.signal import welch


# =========================
# Page config
# =========================

st.set_page_config(
    page_title="MOVA Dashboard",
    page_icon="🩺",
    layout="wide"
)


# =========================
# Minimal style
# =========================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F7F8F6;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# Load model
# =========================

@st.cache_resource
def load_model():
    model_path = Path("models/mova_random_forest_model.pkl")
    encoder_path = Path("models/mova_label_encoder.pkl")
    features_path = Path("models/mova_feature_columns.pkl")

    if not model_path.exists():
        return None, None, None

    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)
    feature_cols = joblib.load(features_path)

    return model, label_encoder, feature_cols


model, label_encoder, feature_cols = load_model()


# =========================
# Functions
# =========================

def extract_features(signal, fs):
    signal = np.asarray(signal, dtype=float)

    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    signal = signal - np.mean(signal)

    max_abs = np.max(np.abs(signal))
    signal_norm = signal / max_abs if max_abs > 0 else signal

    rms = np.sqrt(np.mean(signal_norm ** 2))
    zcr = np.mean(librosa.feature.zero_crossing_rate(signal_norm)[0])

    nperseg = min(1024, len(signal_norm))
    noverlap = min(512, nperseg // 2)

    freqs, psd = welch(
        signal_norm,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    low_band = (freqs >= 20) & (freqs <= 80)
    high_band = (freqs >= 100) & (freqs <= 200)

    e_low = np.trapezoid(psd[low_band], freqs[low_band]) if np.any(low_band) else 0
    e_high = np.trapezoid(psd[high_band], freqs[high_band]) if np.any(high_band) else 0

    hlpr = e_high / e_low if e_low > 0 else 0

    centroide = librosa.feature.spectral_centroid(y=signal_norm, sr=fs)[0].mean()
    rolloff = librosa.feature.spectral_rolloff(y=signal_norm, sr=fs, roll_percent=0.85)[0].mean()

    try:
        bandwidth = librosa.feature.spectral_bandwidth(y=signal_norm, sr=fs)[0].mean()
    except Exception:
        bandwidth = 0

    mfccs = librosa.feature.mfcc(y=signal_norm, sr=fs, n_mfcc=13)

    features = {
        "hlpr": float(hlpr),
        "centroide": float(centroide),
        "zcr": float(zcr),
        "rms": float(rms),
        "rolloff": float(rolloff),
        "bandwidth": float(bandwidth),
        "e_low": float(e_low),
        "e_high": float(e_high),
    }

    for i in range(13):
        features[f"mfcc_{i+1}"] = float(np.mean(mfccs[i]))
        features[f"mfcc_mean_{i}"] = float(np.mean(mfccs[i]))
        features[f"mfcc_std_{i}"] = float(np.std(mfccs[i]))

    feature_df = pd.DataFrame([features])

    return feature_df, signal_norm, freqs, psd


def predict_features(feature_df):
    missing = [col for col in feature_cols if col not in feature_df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = feature_df[feature_cols]

    pred = model.predict(X)
    proba = model.predict_proba(X)

    label = label_encoder.inverse_transform(pred)[0]
    confidence = float(np.max(proba[0]))

    return label, confidence, proba[0]


def status_from_prediction(label, confidence):
    text = str(label).lower()

    if confidence < 0.60:
        return "gray", "Medición no concluyente", "Repetir medición y revisar calidad de señal."

    if "0" in text or "control" in text or "sin" in text:
        return "green", "Flujo acústico estable", "Continuar monitoreo preventivo."

    if "50" in text:
        return "yellow", "Vigilar", "Repetir medición. Si persiste, avisar al personal de diálisis."

    if "80" in text:
        return "red", "Atención clínica", "Contactar al personal clínico o de diálisis."

    return "gray", "Medición no concluyente", "Repetir medición."


def acquire_from_arduino(ip):
    ip = ip.replace("http://", "").replace("https://", "").strip("/")
    url = f"http://{ip}/data"

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    lines = response.text.strip().splitlines()

    fs = None
    samples = []

    for line in lines:
        line = line.strip()

        if line.startswith("fs,"):
            fs = int(line.split(",")[1])
        else:
            try:
                samples.append(float(line))
            except ValueError:
                pass

    if fs is None:
        raise ValueError("No se encontró fs en la respuesta del Arduino.")

    if len(samples) < 100:
        raise ValueError("Se recibieron muy pocas muestras.")

    return np.array(samples), fs


def show_patient_view(label, confidence, feature_df):
    status, title, action = status_from_prediction(label, confidence)

    hlpr = feature_df["hlpr"].iloc[0]

    st.subheader("Zona del paciente")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("## Hola, Jane.")
        st.caption("Tu última medición fue procesada correctamente.")

        st.metric("HLPR · índice acústico del flujo", f"{hlpr:.2f}")
        st.metric("Resultado MOVA", title)
        st.metric("Confianza del modelo", f"{confidence:.1%}")

        st.info(
            "El HLPR indica la relación entre energía acústica de alta frecuencia "
            "y baja frecuencia en la señal de la fístula. Es un indicador experimental, no un diagnóstico."
        )

    with col2:
        st.markdown("### ¿Cómo está hoy?")

        if status == "green":
            st.success("Flujo acústico estable")
        elif status == "yellow":
            st.warning("Vigilar")
        elif status == "red":
            st.error("Atención clínica")
        else:
            st.info("Medición no concluyente")

        st.write("**Acción recomendada:**")
        st.write(action)

    st.warning(
        "MOVA no diagnostica estenosis. Si hay dolor, hinchazón, sangrado, fiebre "
        "o pérdida de vibración, contacta al equipo de diálisis."
    )


def show_clinical_view(label, confidence, proba, feature_df, signal_norm=None, fs=None, freqs=None, psd=None):
    st.subheader("Vista clínica / técnica")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Predicción", label)
    col2.metric("Confianza", f"{confidence:.1%}")
    col3.metric("HLPR", f"{feature_df['hlpr'].iloc[0]:.4f}")
    col4.metric("RMS", f"{feature_df['rms'].iloc[0]:.4f}")

    col5, col6, col7 = st.columns(3)

    col5.metric("Centroide", f"{feature_df['centroide'].iloc[0]:.1f} Hz")
    col6.metric("ZCR", f"{feature_df['zcr'].iloc[0]:.4f}")
    col7.metric("Rolloff", f"{feature_df['rolloff'].iloc[0]:.1f} Hz")

    st.markdown("### Probabilidades por clase")

    prob_df = pd.DataFrame({
        "Condition": label_encoder.classes_,
        "Probability": proba
    })

    st.bar_chart(prob_df.set_index("Condition"))
    st.dataframe(prob_df, use_container_width=True)

    if signal_norm is not None and fs is not None:
        st.markdown("### Señal en tiempo")

        time_axis = np.arange(len(signal_norm)) / fs

        signal_df = pd.DataFrame({
            "Time (s)": time_axis,
            "Amplitude": signal_norm
        })

        st.line_chart(signal_df.set_index("Time (s)"))

    if freqs is not None and psd is not None:
        st.markdown("### Welch PSD")

        psd_df = pd.DataFrame({
            "Frequency (Hz)": freqs,
            "PSD": psd
        })

        st.line_chart(psd_df.set_index("Frequency (Hz)"))

    st.markdown("### Features extraídas")
    st.dataframe(feature_df, use_container_width=True)


# =========================
# App header
# =========================

st.title("MOVA Acoustic Dashboard")
st.caption("Monitoreo acústico preventivo de fístula arteriovenosa.")

if model is None:
    st.error("No se encontró la carpeta `models`. Corre primero `train_model.py`.")
    st.stop()


# =========================
# Sidebar
# =========================

logo_path = Path("assets/mova_logo.png")

if logo_path.exists():
    st.sidebar.image(str(logo_path), use_container_width=True)
else:
    st.sidebar.title("MOVA")

st.sidebar.markdown("### Modo de uso")

view_mode = st.sidebar.radio(
    "Vista",
    ["Paciente", "Clínico"]
)

st.sidebar.markdown("### Entrada")

input_mode = st.sidebar.radio(
    "Entrada",
    ["Subir WAV", "Subir CSV", "Arduino IP"]
)

with st.sidebar.expander("Clases del modelo"):
    st.write(list(label_encoder.classes_))

with st.sidebar.expander("Features requeridas"):
    st.write(feature_cols)


# =========================
# WAV input
# =========================

if input_mode == "Subir WAV":
    st.header("Subir grabación WAV")

    duration_seconds = st.slider(
        "Duración a procesar",
        min_value=2.0,
        max_value=15.0,
        value=4.0,
        step=1.0
    )

    st.caption("Para que la app sea rápida, se procesa solo una ventana corta del audio.")

    wav_file = st.file_uploader("Sube un archivo .wav", type=["wav"])

    if wav_file:
        st.audio(wav_file)

        try:
            signal, fs = librosa.load(
                io.BytesIO(wav_file.getvalue()),
                sr=22050,
                mono=True,
                duration=duration_seconds
            )

            feature_df, signal_norm, freqs, psd = extract_features(signal, fs)
            label, confidence, proba = predict_features(feature_df)

            if view_mode == "Paciente":
                show_patient_view(label, confidence, feature_df)
            else:
                show_clinical_view(label, confidence, proba, feature_df, signal_norm, fs, freqs, psd)

            output = feature_df.copy()
            output["predicted_condition"] = label
            output["confidence"] = confidence
            output["fs"] = fs
            output["duration_s"] = len(signal) / fs

            st.download_button(
                "Descargar features de medición",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="mova_wav_measurement.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"No se pudo procesar el WAV: {e}")


# =========================
# CSV input
# =========================

elif input_mode == "Subir CSV":
    st.header("Subir CSV de features")

    csv_file = st.file_uploader("Sube un CSV", type=["csv"])

    if csv_file:
        df = pd.read_csv(csv_file)
        df.columns = df.columns.str.strip()

        st.dataframe(df.head(), use_container_width=True)

        missing = [col for col in feature_cols if col not in df.columns]

        if missing:
            st.error(f"Faltan columnas requeridas: {missing}")
            st.stop()

        X = df[feature_cols]
        preds = model.predict(X)
        probs = model.predict_proba(X)

        labels = label_encoder.inverse_transform(preds)
        confidence = np.max(probs, axis=1)

        results = df.copy()
        results["predicted_condition"] = labels
        results["confidence"] = confidence

        st.subheader("Resumen")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total samples", len(results))
        c2.metric("Classes", len(label_encoder.classes_))
        c3.metric("Average confidence", f"{confidence.mean():.1%}")

        st.bar_chart(results["predicted_condition"].value_counts())

        st.subheader("Resultados")
        st.dataframe(results, use_container_width=True)

        st.download_button(
            "Descargar predicciones",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="mova_predictions.csv",
            mime="text/csv"
        )


# =========================
# Arduino IP input
# =========================

elif input_mode == "Arduino IP":
    st.header("Adquisición desde Arduino UNO R4 WiFi")

    st.info(
        "Esta sección no requiere Arduino para que la app cargue. "
        "Solo se usa cuando presionas el botón de adquisición."
    )

    arduino_ip = st.text_input("Arduino IP", value="192.168.1.85")

    st.code(
        """
Formato esperado:
fs,2000
512
514
518
520
...
        """
    )

    if st.button("Adquirir señal"):
        try:
            signal, fs = acquire_from_arduino(arduino_ip)

            feature_df, signal_norm, freqs, psd = extract_features(signal, fs)
            label, confidence, proba = predict_features(feature_df)

            if view_mode == "Paciente":
                show_patient_view(label, confidence, feature_df)
            else:
                show_clinical_view(label, confidence, proba, feature_df, signal_norm, fs, freqs, psd)

        except Exception as e:
            st.error(f"No se pudo adquirir o procesar la señal: {e}")


st.caption(
    "MOVA is an investigational preventive monitoring support tool. "
    "It does not diagnose stenosis or replace clinical evaluation."
)
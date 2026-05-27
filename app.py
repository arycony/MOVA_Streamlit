import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import librosa
import requests

from scipy.signal import welch


# ============================================================
# Page config
# ============================================================

st.set_page_config(
    page_title="MOVA Acoustic Dashboard",
    page_icon="🩺",
    layout="wide"
)


# ============================================================
# Custom CSS
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #F7FAFC;
    }

    .title-card {
        background: linear-gradient(90deg, #0F766E, #2563EB);
        padding: 28px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .title-card h1 {
        margin-bottom: 0px;
        font-size: 38px;
    }

    .title-card p {
        font-size: 17px;
        margin-top: 8px;
    }

    .metric-card {
        background-color: white;
        padding: 18px;
        border-radius: 16px;
        box-shadow: 0px 3px 12px rgba(0,0,0,0.08);
        border-left: 6px solid #0F766E;
    }

    .warning-card {
        background-color: #FFF7ED;
        padding: 16px;
        border-radius: 14px;
        border-left: 6px solid #F97316;
        margin-bottom: 20px;
    }

    .success-card {
        background-color: #ECFDF5;
        padding: 16px;
        border-radius: 14px;
        border-left: 6px solid #10B981;
        margin-bottom: 20px;
    }

    .info-card {
        background-color: #EFF6FF;
        padding: 16px;
        border-radius: 14px;
        border-left: 6px solid #2563EB;
        margin-bottom: 20px;
    }

    .section-title {
        font-size: 24px;
        font-weight: 700;
        color: #1F2937;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 26px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Load model
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load("models/mova_random_forest_model.pkl")
    label_encoder = joblib.load("models/mova_label_encoder.pkl")
    feature_cols = joblib.load("models/mova_feature_columns.pkl")
    return model, label_encoder, feature_cols


try:
    model, label_encoder, feature_cols = load_model()
except FileNotFoundError:
    st.error(
        "Model files were not found. Run `python train_model.py` first."
    )
    st.stop()


# ============================================================
# Helper functions
# ============================================================

def extract_features_from_signal(signal, fs):
    signal = np.asarray(signal, dtype=float)

    # Convert stereo to mono if needed
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    # Remove DC
    signal = signal - np.mean(signal)

    # Normalize
    max_abs = np.max(np.abs(signal))
    if max_abs > 0:
        signal_norm = signal / max_abs
    else:
        signal_norm = signal

    # RMS
    rms = np.sqrt(np.mean(signal_norm ** 2))

    # ZCR
    zcr = np.mean(librosa.feature.zero_crossing_rate(signal_norm)[0])

    # Welch PSD
    nperseg = min(1024, len(signal_norm))
    noverlap = min(512, nperseg // 2)

    freqs, psd = welch(
        signal_norm,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    # Frequency bands
    low_band = (freqs >= 20) & (freqs <= 80)
    high_band = (freqs >= 100) & (freqs <= 200)

    e_low = np.trapezoid(psd[low_band], freqs[low_band]) if np.any(low_band) else 0
    e_high = np.trapezoid(psd[high_band], freqs[high_band]) if np.any(high_band) else 0

    hlpr = e_high / e_low if e_low > 0 else 0

    # Spectral centroid
    centroide = librosa.feature.spectral_centroid(
        y=signal_norm,
        sr=fs
    )[0].mean()

    # Spectral rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=signal_norm,
        sr=fs,
        roll_percent=0.85
    )[0].mean()

    # MFCCs
    mfccs = librosa.feature.mfcc(
        y=signal_norm,
        sr=fs,
        n_mfcc=13
    )

    mfcc_means = mfccs.mean(axis=1)

    feature_dict = {
        "hlpr": hlpr,
        "centroide": centroide,
        "zcr": zcr,
        "rms": rms,
        "rolloff": rolloff,
    }

    for i in range(13):
        feature_dict[f"mfcc_{i+1}"] = mfcc_means[i]

    feature_df = pd.DataFrame([feature_dict])

    return feature_df, freqs, psd, signal_norm


def predict_features(feature_df):
    missing_cols = [col for col in feature_cols if col not in feature_df.columns]

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    X = feature_df[feature_cols]

    prediction = model.predict(X)
    probabilities = model.predict_proba(X)

    label = label_encoder.inverse_transform(prediction)[0]
    confidence = np.max(probabilities[0])

    return label, confidence, probabilities[0]


def acquire_signal_from_arduino(arduino_ip):
    arduino_ip = arduino_ip.replace("http://", "").replace("https://", "").strip("/")
    url = f"http://{arduino_ip}/data"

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
        raise ValueError("Sampling frequency not found in Arduino response.")

    if len(samples) < 100:
        raise ValueError("Too few samples received.")

    return np.array(samples, dtype=float), fs


def show_result_cards(label, confidence, feature_df):
    hlpr = feature_df["hlpr"].iloc[0]
    rms = feature_df["rms"].iloc[0]
    centroid = feature_df["centroide"].iloc[0]
    zcr = feature_df["zcr"].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric("Prediction", label)

    with c2:
        st.metric("Confidence", f"{confidence:.1%}")

    with c3:
        st.metric("HLPR", f"{hlpr:.4f}")

    with c4:
        st.metric("RMS", f"{rms:.4f}")

    with c5:
        st.metric("Centroid", f"{centroid:.1f} Hz")


def show_probability_chart(probabilities):
    prob_df = pd.DataFrame({
        "Condition": label_encoder.classes_,
        "Probability": probabilities
    })

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(prob_df["Condition"], prob_df["Probability"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title("Class Probability")
    plt.xticks(rotation=25)
    plt.tight_layout()

    st.pyplot(fig)

    return prob_df


def show_signal_and_psd(signal_norm, fs, freqs, psd):
    t = np.arange(len(signal_norm)) / fs

    signal_df = pd.DataFrame({
        "Time (s)": t,
        "Amplitude": signal_norm
    })

    psd_df = pd.DataFrame({
        "Frequency (Hz)": freqs,
        "PSD": psd
    })

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Time-Domain Signal")
        st.line_chart(signal_df.set_index("Time (s)"))

    with c2:
        st.markdown("### Welch PSD")
        st.line_chart(psd_df.set_index("Frequency (Hz)"))


def show_interpretation(label, confidence):
    if confidence < 0.60:
        st.markdown(
            """
            <div class="warning-card">
            <b>Low-confidence result.</b><br>
            The measurement should be repeated and signal quality should be reviewed.
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class="success-card">
            <b>Experimental classification:</b> {label}<br>
            <b>Confidence:</b> {confidence:.1%}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        """
        <div class="info-card">
        <b>Important:</b> MOVA is an investigational preventive monitoring support tool.
        This result is not a clinical diagnosis and must not replace medical evaluation,
        Doppler ultrasound, or vascular access assessment.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# Header
# ============================================================

st.markdown(
    """
    <div class="title-card">
        <h1>MOVA Acoustic Monitoring Dashboard</h1>
        <p>Preventive acoustic monitoring support for arteriovenous fistulas in hemodialysis-related settings.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("MOVA Input Mode")

mode = st.sidebar.radio(
    "Select input source",
    [
        "Upload WAV file",
        "Upload CSV features",
        "Arduino IP acquisition"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Model Information")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Classes:")
st.sidebar.write(list(label_encoder.classes_))

with st.sidebar.expander("Required feature columns"):
    st.write(feature_cols)


# ============================================================
# Mode 1: WAV upload
# ============================================================

if mode == "Upload WAV file":

    st.markdown('<div class="section-title">Upload WAV Acoustic Recording</div>', unsafe_allow_html=True)

    st.markdown(
        """
        Upload a `.wav` recording acquired from the MOVA acoustic sensor.  
        The dashboard will extract acoustic features, classify the sample, and display the signal and spectrum.
        """
    )

    wav_file = st.file_uploader(
        "Upload WAV file",
        type=["wav"]
    )

    if wav_file is not None:

        st.audio(wav_file)

        try:
            signal, fs = librosa.load(wav_file, sr=None, mono=True)

            feature_df, freqs, psd, signal_norm = extract_features_from_signal(signal, fs)
            label, confidence, probabilities = predict_features(feature_df)

            show_result_cards(label, confidence, feature_df)
            show_interpretation(label, confidence)

            st.markdown('<div class="section-title">Signal Visualization</div>', unsafe_allow_html=True)
            show_signal_and_psd(signal_norm, fs, freqs, psd)

            st.markdown('<div class="section-title">Class Probabilities</div>', unsafe_allow_html=True)
            prob_df = show_probability_chart(probabilities)

            st.markdown('<div class="section-title">Extracted Features</div>', unsafe_allow_html=True)
            st.dataframe(feature_df, use_container_width=True)

            output = feature_df.copy()
            output["predicted_condition"] = label
            output["confidence"] = confidence
            output["fs"] = fs
            output["duration_s"] = len(signal) / fs

            st.download_button(
                label="Download WAV prediction features",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="mova_wav_prediction.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Could not process WAV file: {e}")

    else:
        st.info("Upload a WAV file to start acoustic classification.")


# ============================================================
# Mode 2: CSV upload
# ============================================================

elif mode == "Upload CSV features":

    st.markdown('<div class="section-title">Upload Feature CSV</div>', unsafe_allow_html=True)

    st.markdown(
        """
        Upload a CSV file containing extracted acoustic features.  
        Recommended file: `mova_features_combined.csv`.
        """
    )

    csv_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if csv_file is not None:

        df = pd.read_csv(csv_file)
        df.columns = df.columns.str.strip()

        st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
        st.dataframe(df.head(), use_container_width=True)

        missing_cols = [col for col in feature_cols if col not in df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
            st.stop()

        X = df[feature_cols]
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)

        predicted_labels = label_encoder.inverse_transform(predictions)
        confidence = np.max(probabilities, axis=1)

        results = df.copy()
        results["predicted_condition"] = predicted_labels
        results["confidence"] = confidence

        st.markdown('<div class="section-title">Summary</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Total samples", len(results))

        with c2:
            st.metric("Classes", len(label_encoder.classes_))

        with c3:
            st.metric("Average confidence", f"{confidence.mean():.1%}")

        st.markdown("### Prediction Count")
        st.bar_chart(results["predicted_condition"].value_counts())

        st.markdown('<div class="section-title">Classification Results</div>', unsafe_allow_html=True)
        st.dataframe(results, use_container_width=True)

        st.markdown('<div class="section-title">Single Sample Explorer</div>', unsafe_allow_html=True)

        selected_index = st.selectbox(
            "Select sample",
            options=list(results.index)
        )

        selected_row = results.loc[selected_index]
        selected_position = list(results.index).index(selected_index)
        selected_probabilities = probabilities[selected_position]

        feature_df = pd.DataFrame([selected_row[feature_cols]])

        show_result_cards(
            selected_row["predicted_condition"],
            selected_row["confidence"],
            feature_df
        )

        show_interpretation(
            selected_row["predicted_condition"],
            selected_row["confidence"]
        )

        st.markdown("### Class Probabilities")
        show_probability_chart(selected_probabilities)

        st.download_button(
            label="Download CSV predictions",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="mova_predictions.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a CSV file to view batch predictions.")


# ============================================================
# Mode 3: Arduino IP
# ============================================================

elif mode == "Arduino IP acquisition":

    st.markdown('<div class="section-title">Arduino IP Acquisition</div>', unsafe_allow_html=True)

    st.markdown(
        """
        This mode is prepared for local network acquisition from the Arduino UNO R4 WiFi.  
        The expected endpoint is:
        """
    )

    st.code("http://ARDUINO_IP/data")

    st.markdown(
        """
        Expected Arduino response:
        """
    )

    st.code(
        """
fs,2000
512
514
518
520
...
        """
    )

    arduino_ip = st.text_input(
        "Arduino IP address",
        value="192.168.1.85"
    )

    if st.button("Acquire signal from Arduino"):

        try:
            with st.spinner("Acquiring signal from Arduino..."):
                signal, fs = acquire_signal_from_arduino(arduino_ip)

            feature_df, freqs, psd, signal_norm = extract_features_from_signal(signal, fs)
            label, confidence, probabilities = predict_features(feature_df)

            show_result_cards(label, confidence, feature_df)
            show_interpretation(label, confidence)

            st.markdown('<div class="section-title">Live Signal Visualization</div>', unsafe_allow_html=True)
            show_signal_and_psd(signal_norm, fs, freqs, psd)

            st.markdown('<div class="section-title">Class Probabilities</div>', unsafe_allow_html=True)
            show_probability_chart(probabilities)

            st.markdown('<div class="section-title">Extracted Live Features</div>', unsafe_allow_html=True)
            st.dataframe(feature_df, use_container_width=True)

            output = feature_df.copy()
            output["predicted_condition"] = label
            output["confidence"] = confidence
            output["fs"] = fs
            output["duration_s"] = len(signal) / fs

            st.download_button(
                label="Download live acquisition result",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="mova_live_acquisition.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Could not acquire or process Arduino signal: {e}")

    st.markdown(
        """
        <div class="info-card">
        <b>Offline note:</b> If the Arduino is not available, use the WAV upload mode to demonstrate
        the same signal-processing and machine-learning pipeline.
        </div>
        """,
        unsafe_allow_html=True
    )
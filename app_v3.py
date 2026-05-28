import io
import time
from datetime import datetime
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.signal import welch


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="MOVA Monitor",
    page_icon="🩺",
    layout="wide"
)


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F7F8F6;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #111827;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 17px;
        color: #6B7280;
        margin-bottom: 22px;
    }

    .result-card {
        background-color: #FFFFFF;
        padding: 24px;
        border-radius: 18px;
        border: 1px solid #E5E7EB;
        box-shadow: 0px 4px 14px rgba(15, 23, 42, 0.04);
        margin-bottom: 18px;
    }

    .section-card {
        background-color: #FFFFFF;
        padding: 22px;
        border-radius: 18px;
        border: 1px solid #E5E7EB;
        box-shadow: 0px 4px 14px rgba(15, 23, 42, 0.035);
        margin-bottom: 18px;
    }

    .small-muted {
        color: #6B7280;
        font-size: 14px;
    }

    .green-box {
        background-color: #EEF7EF;
        border-left: 6px solid #64896B;
        padding: 16px;
        border-radius: 12px;
        color: #2F6B4F;
        margin-top: 10px;
    }

    .yellow-box {
        background-color: #FFFBEB;
        border-left: 6px solid #F2C900;
        padding: 16px;
        border-radius: 12px;
        color: #8A6A00;
        margin-top: 10px;
    }

    .red-box {
        background-color: #FDEDE8;
        border-left: 6px solid #C7533A;
        padding: 16px;
        border-radius: 12px;
        color: #8F2F1F;
        margin-top: 10px;
    }

    .gray-box {
        background-color: #F3F4F6;
        border-left: 6px solid #9CA3AF;
        padding: 16px;
        border-radius: 12px;
        color: #4B5563;
        margin-top: 10px;
    }

    .quality-good {
        background-color: #EEF7EF;
        border: 1px solid #A8D5BA;
        padding: 14px;
        border-radius: 12px;
        color: #2F6B4F;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .quality-warning {
        background-color: #FFFBEB;
        border: 1px solid #F2C900;
        padding: 14px;
        border-radius: 12px;
        color: #8A6A00;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .quality-invalid {
        background-color: #F3F4F6;
        border: 1px solid #9CA3AF;
        padding: 14px;
        border-radius: 12px;
        color: #4B5563;
        font-weight: 600;
        margin-bottom: 12px;
    }

    .step-box {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        padding: 12px 14px;
        border-radius: 12px;
        margin-bottom: 8px;
        color: #374151;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MODEL LOADING
# ============================================================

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


# ============================================================
# HLPR BAND MODES
# ============================================================

HLPR_BAND_OPTIONS = {
    "Phantom calibrated bands: 20–80 Hz / 100–200 Hz": {
        "low": (20, 80),
        "high": (100, 200),
        "description": "Experimental bands adjusted to the phantom response."
    },
    "Literature reference bands: 100–250 Hz / 500–700 Hz": {
        "low": (100, 250),
        "high": (500, 700),
        "description": "Bands aligned with the literature-based acoustic framework."
    }
}


# ============================================================
# BASIC HELPERS
# ============================================================

def show_logo():
    logo_path = Path("assets/mova_logo.png")

    if logo_path.exists():
        st.sidebar.image(str(logo_path), use_container_width=True)
    else:
        st.sidebar.title("MOVA")


def clean_path_label(text):
    return (
        str(text)
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("%", "percent")
        .replace("-", "_")
        .replace(":", "_")
    )


def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ============================================================
# SIGNAL QUALITY
# ============================================================

def assess_signal_quality(raw_signal, confidence=None, validation_mode="Research mode"):
    """
    Signal-quality gate.

    Research mode:
    - More permissive.
    - Useful for phantom calibration.
    - Allows weak/noisy measurements to be saved and reviewed.

    Strict clinical mode:
    - More conservative.
    - Better for final demonstration when signal quality is controlled.
    """

    raw_signal = np.asarray(raw_signal, dtype=float)

    if len(raw_signal) < 100:
        return (
            "Invalid",
            "Too few samples were received. Repeat the measurement.",
            "quality-invalid",
            False
        )

    raw_min = float(np.min(raw_signal))
    raw_max = float(np.max(raw_signal))
    raw_range = raw_max - raw_min
    raw_std = float(np.std(raw_signal))

    if raw_max <= 1100:
        adc_min = 0
        adc_max = 1023
    else:
        adc_min = 0
        adc_max = 4095

    saturation_margin = 3
    saturated_low = np.mean(raw_signal <= adc_min + saturation_margin)
    saturated_high = np.mean(raw_signal >= adc_max - saturation_margin)
    saturation_ratio = saturated_low + saturated_high

    if validation_mode == "Strict clinical mode":
        saturation_limit = 0.01
        weak_range_limit = 5
        weak_std_limit = 1
        high_range_limit = 850
    else:
        saturation_limit = 0.05
        weak_range_limit = 3
        weak_std_limit = 0.5
        high_range_limit = 950

    if saturation_ratio > saturation_limit:
        return (
            "Invalid",
            "Signal appears saturated or clipped. Save only as invalid/debug unless sensor coupling is corrected.",
            "quality-invalid",
            False
        )

    if raw_range < weak_range_limit or raw_std < weak_std_limit:
        if validation_mode == "Research mode":
            return (
                "Review",
                "Signal is weak. It may still be useful for calibration, but sensor coupling should be improved.",
                "quality-warning",
                True
            )
        else:
            return (
                "Invalid",
                "Signal is too weak or nearly flat. Check sensor contact, wiring, and acoustic coupling.",
                "quality-invalid",
                False
            )

    if raw_range > high_range_limit and adc_max == 1023:
        return (
            "Review",
            "Signal amplitude is very large. Check for impacts, cable movement, pump vibration, or excessive gain.",
            "quality-warning",
            True
        )

    if confidence is not None and confidence < 0.60:
        if validation_mode == "Research mode":
            return (
                "Review",
                "Model confidence is low. Save the signal for review, but do not use it for training until verified.",
                "quality-warning",
                True
            )
        else:
            return (
                "Review",
                "Model confidence is low. Repeat the measurement and check sensor placement.",
                "quality-warning",
                False
            )

    return (
        "Good",
        "Signal quality is acceptable for experimental processing.",
        "quality-good",
        True
    )


def show_signal_quality(quality_label, quality_message, quality_class):
    st.markdown(
        f"""
        <div class="{quality_class}">
            Signal quality: {quality_label}<br>
            {quality_message}
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def compute_bandpower(freqs, psd, start_hz, end_hz):
    band = (freqs >= start_hz) & (freqs <= end_hz)
    if not np.any(band):
        return 0.0
    return float(np.trapezoid(psd[band], freqs[band]))


def compute_spectral_entropy(psd):
    psd = np.asarray(psd, dtype=float)
    psd_sum = np.sum(psd)

    if psd_sum <= 0:
        return 0.0

    p = psd / psd_sum
    p = p[p > 0]

    entropy = -np.sum(p * np.log2(p))
    entropy_norm = entropy / np.log2(len(psd)) if len(psd) > 1 else 0.0

    return float(entropy_norm)


def extract_features(signal, fs, low_band_range=(20, 80), high_band_range=(100, 200)):
    signal = np.asarray(signal, dtype=float)

    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    raw_signal = signal.copy()

    signal = signal - np.mean(signal)

    max_abs = np.max(np.abs(signal))
    signal_norm = signal / max_abs if max_abs > 0 else signal

    rms = float(np.sqrt(np.mean(signal_norm ** 2)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(signal_norm)[0]))

    nperseg = min(1024, len(signal_norm))
    noverlap = min(512, nperseg // 2)

    freqs, psd = welch(
        signal_norm,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap
    )

    low_start, low_end = low_band_range
    high_start, high_end = high_band_range

    e_low = compute_bandpower(freqs, psd, low_start, low_end)
    e_high = compute_bandpower(freqs, psd, high_start, high_end)
    hlpr = float(e_high / e_low) if e_low > 0 else 0.0

    centroide = float(librosa.feature.spectral_centroid(y=signal_norm, sr=fs)[0].mean())
    rolloff = float(librosa.feature.spectral_rolloff(y=signal_norm, sr=fs, roll_percent=0.85)[0].mean())

    try:
        bandwidth = float(librosa.feature.spectral_bandwidth(y=signal_norm, sr=fs)[0].mean())
    except Exception:
        bandwidth = 0.0

    try:
        spectral_flatness = float(librosa.feature.spectral_flatness(y=signal_norm)[0].mean())
    except Exception:
        spectral_flatness = 0.0

    spectral_entropy = compute_spectral_entropy(psd)
    dominant_frequency = float(freqs[np.argmax(psd)]) if len(psd) > 0 else 0.0

    bandpower_20_80 = compute_bandpower(freqs, psd, 20, 80)
    bandpower_80_150 = compute_bandpower(freqs, psd, 80, 150)
    bandpower_150_300 = compute_bandpower(freqs, psd, 150, 300)
    bandpower_300_500 = compute_bandpower(freqs, psd, 300, 500)
    bandpower_500_700 = compute_bandpower(freqs, psd, 500, 700)
    bandpower_700_1000 = compute_bandpower(freqs, psd, 700, min(1000, fs / 2))

    total_20_1000 = compute_bandpower(freqs, psd, 20, min(1000, fs / 2))
    selected_energy = e_low + e_high
    residual_energy = max(total_20_1000 - selected_energy, 1e-12)
    snr_estimate_db = float(10 * np.log10((selected_energy + 1e-12) / residual_energy))

    mfccs = librosa.feature.mfcc(
        y=signal_norm,
        sr=fs,
        n_mfcc=13
    )

    features = {
        "hlpr": float(hlpr),
        "centroide": float(centroide),
        "zcr": float(zcr),
        "rms": float(rms),
        "rolloff": float(rolloff),
        "bandwidth": float(bandwidth),

        "dominant_frequency": dominant_frequency,
        "spectral_entropy": spectral_entropy,
        "spectral_flatness": spectral_flatness,
        "snr_estimate_db": snr_estimate_db,

        "bandpower_20_80": bandpower_20_80,
        "bandpower_80_150": bandpower_80_150,
        "bandpower_150_300": bandpower_150_300,
        "bandpower_300_500": bandpower_300_500,
        "bandpower_500_700": bandpower_500_700,
        "bandpower_700_1000": bandpower_700_1000,

        "e_low": float(e_low),
        "e_high": float(e_high),

        "raw_min": float(np.min(raw_signal)),
        "raw_max": float(np.max(raw_signal)),
        "raw_mean": float(np.mean(raw_signal)),
        "raw_std": float(np.std(raw_signal)),
        "raw_peak_to_peak": float(np.max(raw_signal) - np.min(raw_signal)),

        "low_band_start": float(low_start),
        "low_band_end": float(low_end),
        "high_band_start": float(high_start),
        "high_band_end": float(high_end),
    }

    for i in range(13):
        features[f"mfcc_{i+1}"] = float(np.mean(mfccs[i]))
        features[f"mfcc_mean_{i}"] = float(np.mean(mfccs[i]))
        features[f"mfcc_std_{i}"] = float(np.std(mfccs[i]))

    feature_df = pd.DataFrame([features])

    return feature_df, signal_norm, freqs, psd


# ============================================================
# MODEL PREDICTION
# ============================================================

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


def status_from_prediction(label, confidence, signal_is_valid=True):
    text = str(label).lower()

    if not signal_is_valid:
        return {
            "status": "gray",
            "title": "Invalid or review-needed measurement",
            "patient_title": "Measurement needs review",
            "action": "The signal quality was not sufficient for reliable interpretation. Save it for calibration if needed, but repeat the measurement before using it for decisions.",
            "box_class": "gray-box"
        }

    if confidence < 0.60:
        return {
            "status": "gray",
            "title": "Low-confidence measurement",
            "patient_title": "Measurement inconclusive",
            "action": "Repeat the measurement and review signal quality.",
            "box_class": "gray-box"
        }

    if "0" in text or "control" in text or "sin" in text:
        return {
            "status": "green",
            "title": "Stable acoustic pattern",
            "patient_title": "Stable acoustic flow",
            "action": "Continue routine fistula care and monitoring.",
            "box_class": "green-box"
        }

    if "50" in text:
        return {
            "status": "yellow",
            "title": "Initial acoustic alteration",
            "patient_title": "Monitor closely",
            "action": "Repeat the measurement. If the result persists or symptoms are present, contact dialysis staff.",
            "box_class": "yellow-box"
        }

    if "80" in text:
        return {
            "status": "red",
            "title": "Persistent acoustic alteration",
            "patient_title": "Clinical review recommended",
            "action": "Contact dialysis or clinical staff for review.",
            "box_class": "red-box"
        }

    return {
        "status": "gray",
        "title": "Unclassified acoustic pattern",
        "patient_title": "Measurement inconclusive",
        "action": "Repeat the measurement and review signal quality.",
        "box_class": "gray-box"
    }


# ============================================================
# ARDUINO ACQUISITION
# ============================================================

def acquire_from_arduino(ip, timeout_seconds=25):
    ip = ip.replace("http://", "").replace("https://", "").strip("/")
    ip = ip.replace("/data", "").strip("/")
    url = f"http://{ip}/data"

    response = requests.get(url, timeout=timeout_seconds)
    response.raise_for_status()

    lines = response.text.strip().splitlines()

    fs = None
    samples = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        if line.startswith("fs,"):
            fs = int(line.split(",")[1])
        else:
            try:
                samples.append(float(line))
            except ValueError:
                pass

    if fs is None:
        raise ValueError("Sampling frequency was not found in the device response.")

    if len(samples) < 100:
        raise ValueError("Too few samples were received from the device.")

    return np.array(samples), fs


# ============================================================
# PLOTS
# ============================================================

def show_spectrogram(signal_norm, fs):
    st.markdown("### Spectrogram")

    fig, ax = plt.subplots(figsize=(10, 4))

    S = librosa.stft(
        signal_norm,
        n_fft=1024,
        hop_length=256
    )

    S_db = librosa.amplitude_to_db(
        np.abs(S),
        ref=np.max
    )

    img = librosa.display.specshow(
        S_db,
        sr=fs,
        hop_length=256,
        x_axis="time",
        y_axis="hz",
        ax=ax
    )

    ax.set_title("STFT Spectrogram")
    ax.set_ylim(0, min(1000, fs / 2))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")

    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# DISPLAY
# ============================================================

def show_hlpr_scale(feature_df, selected_band_mode):
    hlpr = feature_df["hlpr"].iloc[0]
    e_low = feature_df["e_low"].iloc[0]
    e_high = feature_df["e_high"].iloc[0]

    low_start = int(feature_df["low_band_start"].iloc[0])
    low_end = int(feature_df["low_band_end"].iloc[0])
    high_start = int(feature_df["high_band_start"].iloc[0])
    high_end = int(feature_df["high_band_end"].iloc[0])

    st.markdown("### HLPR acoustic index")

    c1, c2, c3 = st.columns(3)

    c1.metric("HLPR", f"{hlpr:.4f}")
    c2.metric("Low-band energy", f"{e_low:.2e}")
    c3.metric("High-band energy", f"{e_high:.2e}")

    st.caption(
        f"Selected mode: {selected_band_mode}. "
        f"Low band: {low_start}–{low_end} Hz. "
        f"High band: {high_start}–{high_end} Hz."
    )

    st.info(
        "HLPR = E_high / E_low. This value is interpreted as an experimental acoustic feature. "
        "It should not be used as a standalone clinical diagnostic threshold."
    )


def show_patient_view(
    label,
    confidence,
    feature_df,
    selected_band_mode,
    quality_label,
    quality_message,
    quality_class,
    signal_is_valid
):
    status = status_from_prediction(label, confidence, signal_is_valid=signal_is_valid)
    hlpr = feature_df["hlpr"].iloc[0]

    st.subheader("Patient view")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="small-muted">Today’s MOVA result</div>
                <h2>{status["patient_title"]}</h2>
                <p>{status["title"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("HLPR", f"{hlpr:.2f}")
        c2.metric("Model confidence", f"{confidence:.1%}")
        c3.metric("Acoustic class", str(label))

        show_signal_quality(quality_label, quality_message, quality_class)

        st.info(
            "HLPR is an acoustic flow index that compares high-frequency and low-frequency "
            "energy in the fistula sound. It is an experimental indicator, not a diagnosis."
        )

        with st.expander("Show HLPR details"):
            show_hlpr_scale(feature_df, selected_band_mode)

    with col2:
        st.markdown(
            f"""
            <div class="{status["box_class"]}">
                <b>Recommended action</b><br><br>
                {status["action"]}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.warning(
            "If there is pain, swelling, bleeding, fever, redness, pus, or loss of thrill/vibration, "
            "contact the dialysis team. MOVA does not replace clinical evaluation."
        )


def show_clinical_view(
    label,
    confidence,
    proba,
    feature_df,
    selected_band_mode,
    quality_label,
    quality_message,
    quality_class,
    signal_is_valid,
    signal_norm=None,
    fs=None,
    freqs=None,
    psd=None
):
    st.subheader("Clinical view")

    status = status_from_prediction(label, confidence, signal_is_valid=signal_is_valid)

    st.markdown(
        f"""
        <div class="{status["box_class"]}">
            <b>System interpretation:</b> {status["title"]}<br>
            <b>Recommended action:</b> {status["action"]}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Prediction summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Prediction", label)
    col2.metric("Confidence", f"{confidence:.1%}")
    col3.metric("HLPR", f"{feature_df['hlpr'].iloc[0]:.4f}")
    col4.metric("RMS", f"{feature_df['rms'].iloc[0]:.4f}")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Centroid", f"{feature_df['centroide'].iloc[0]:.1f} Hz")
    col6.metric("ZCR", f"{feature_df['zcr'].iloc[0]:.4f}")
    col7.metric("Rolloff", f"{feature_df['rolloff'].iloc[0]:.1f} Hz")
    col8.metric("Dominant freq.", f"{feature_df['dominant_frequency'].iloc[0]:.1f} Hz")

    col9, col10, col11 = st.columns(3)
    col9.metric("Spectral entropy", f"{feature_df['spectral_entropy'].iloc[0]:.3f}")
    col10.metric("Flatness", f"{feature_df['spectral_flatness'].iloc[0]:.4f}")
    col11.metric("SNR estimate", f"{feature_df['snr_estimate_db'].iloc[0]:.2f} dB")

    show_signal_quality(quality_label, quality_message, quality_class)
    show_hlpr_scale(feature_df, selected_band_mode)

    st.markdown("### Class probabilities")

    prob_df = pd.DataFrame({
        "Condition": label_encoder.classes_,
        "Probability": proba
    })

    st.bar_chart(prob_df.set_index("Condition"))
    st.dataframe(prob_df, use_container_width=True)

    if signal_norm is not None and fs is not None:
        st.markdown("### Time-domain signal")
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

    if signal_norm is not None and fs is not None:
        show_spectrogram(signal_norm, fs)

    st.markdown("### Extracted features")
    st.dataframe(feature_df, use_container_width=True)


# ============================================================
# SAVE AND REPORT
# ============================================================

def create_measurement_report_text(
    predicted_label,
    confidence,
    fs,
    duration_s,
    selected_band_mode,
    validation_mode,
    quality_label,
    quality_message,
    true_condition,
    feature_df
):
    timestamp_readable = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = f"""
MOVA Measurement Report
=======================

Timestamp:
{timestamp_readable}

Measurement summary
-------------------
True experimental condition: {true_condition}
Predicted acoustic class: {predicted_label}
Model confidence: {confidence:.4f}
Signal validation mode: {validation_mode}
Signal quality: {quality_label}
Signal quality message: {quality_message}

Acquisition
-----------
Sampling frequency: {fs} Hz
Duration: {duration_s:.2f} s
HLPR band mode: {selected_band_mode}

Key acoustic features
---------------------
HLPR: {feature_df["hlpr"].iloc[0]:.6f}
RMS: {feature_df["rms"].iloc[0]:.6f}
Spectral centroid: {feature_df["centroide"].iloc[0]:.3f} Hz
Zero-crossing rate: {feature_df["zcr"].iloc[0]:.6f}
Spectral rolloff: {feature_df["rolloff"].iloc[0]:.3f} Hz
Dominant frequency: {feature_df["dominant_frequency"].iloc[0]:.3f} Hz
Spectral entropy: {feature_df["spectral_entropy"].iloc[0]:.6f}
Spectral flatness: {feature_df["spectral_flatness"].iloc[0]:.6f}
SNR estimate: {feature_df["snr_estimate_db"].iloc[0]:.3f} dB

Raw signal summary
------------------
Raw min: {feature_df["raw_min"].iloc[0]:.3f}
Raw max: {feature_df["raw_max"].iloc[0]:.3f}
Raw mean: {feature_df["raw_mean"].iloc[0]:.3f}
Raw std: {feature_df["raw_std"].iloc[0]:.3f}
Raw peak-to-peak: {feature_df["raw_peak_to_peak"].iloc[0]:.3f}

Interpretation note
-------------------
MOVA is an investigational preventive monitoring support tool.
It does not diagnose stenosis and does not replace clinical evaluation,
Doppler ultrasound, nephrology assessment, vascular access assessment,
dialysis staff judgment, or emergency medical care.
"""
    return report.strip()


def save_measurement(
    signal,
    fs,
    feature_df,
    predicted_label,
    confidence,
    true_condition,
    selected_band_mode,
    validation_mode,
    quality_label,
    quality_message
):
    timestamp = get_timestamp()
    safe_condition = clean_path_label(true_condition)

    base_dir = Path("live_measurements") / safe_condition
    base_dir.mkdir(parents=True, exist_ok=True)

    signal_df = pd.DataFrame({
        "sample_index": np.arange(len(signal)),
        "raw_adc": signal
    })

    signal_path = base_dir / f"{timestamp}_signal.csv"
    features_path = base_dir / f"{timestamp}_features.csv"
    metadata_path = base_dir / f"{timestamp}_metadata.txt"
    report_path = base_dir / f"{timestamp}_report.txt"

    signal_df.to_csv(signal_path, index=False)

    features_to_save = feature_df.copy()
    features_to_save["true_condition"] = true_condition
    features_to_save["predicted_label"] = predicted_label
    features_to_save["confidence"] = confidence
    features_to_save["fs"] = fs
    features_to_save["duration_s"] = len(signal) / fs
    features_to_save["hlpr_band_mode"] = selected_band_mode
    features_to_save["validation_mode"] = validation_mode
    features_to_save["signal_quality"] = quality_label
    features_to_save["signal_quality_message"] = quality_message
    features_to_save["timestamp"] = timestamp

    features_to_save.to_csv(features_path, index=False)

    report_text = create_measurement_report_text(
        predicted_label=predicted_label,
        confidence=confidence,
        fs=fs,
        duration_s=len(signal) / fs,
        selected_band_mode=selected_band_mode,
        validation_mode=validation_mode,
        quality_label=quality_label,
        quality_message=quality_message,
        true_condition=true_condition,
        feature_df=feature_df
    )

    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("MOVA Live Measurement Metadata\n")
        f.write("==============================\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"True condition: {true_condition}\n")
        f.write(f"Predicted label: {predicted_label}\n")
        f.write(f"Confidence: {confidence:.4f}\n")
        f.write(f"Validation mode: {validation_mode}\n")
        f.write(f"Signal quality: {quality_label}\n")
        f.write(f"Signal quality message: {quality_message}\n")
        f.write(f"Sampling frequency: {fs} Hz\n")
        f.write(f"Duration: {len(signal) / fs:.2f} s\n")
        f.write(f"HLPR band mode: {selected_band_mode}\n")
        f.write(f"Signal file: {signal_path.name}\n")
        f.write(f"Features file: {features_path.name}\n")
        f.write(f"Report file: {report_path.name}\n")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    return signal_path, features_path, metadata_path, report_path, report_text


# ============================================================
# PIPELINE
# ============================================================

def process_and_display_measurement(
    signal,
    fs,
    selected_band_mode,
    validation_mode,
    low_band_range,
    high_band_range,
    view_mode
):
    feature_df, signal_norm, freqs, psd = extract_features(
        signal=signal,
        fs=fs,
        low_band_range=low_band_range,
        high_band_range=high_band_range
    )

    label, confidence, proba = predict_features(feature_df)

    quality_label, quality_message, quality_class, preliminary_valid = assess_signal_quality(
        raw_signal=signal,
        confidence=None,
        validation_mode=validation_mode
    )

    if confidence < 0.60:
        quality_label, quality_message, quality_class, confidence_valid = assess_signal_quality(
            raw_signal=signal,
            confidence=confidence,
            validation_mode=validation_mode
        )
        signal_is_valid = preliminary_valid and confidence_valid
    else:
        signal_is_valid = preliminary_valid

    if view_mode == "Patient view":
        show_patient_view(
            label=label,
            confidence=confidence,
            feature_df=feature_df,
            selected_band_mode=selected_band_mode,
            quality_label=quality_label,
            quality_message=quality_message,
            quality_class=quality_class,
            signal_is_valid=signal_is_valid
        )
    else:
        show_clinical_view(
            label=label,
            confidence=confidence,
            proba=proba,
            feature_df=feature_df,
            selected_band_mode=selected_band_mode,
            quality_label=quality_label,
            quality_message=quality_message,
            quality_class=quality_class,
            signal_is_valid=signal_is_valid,
            signal_norm=signal_norm,
            fs=fs,
            freqs=freqs,
            psd=psd
        )

    return feature_df, signal_norm, freqs, psd, label, confidence, proba, quality_label, quality_message, signal_is_valid


# ============================================================
# BATCH ANALYSIS
# ============================================================

def show_batch_analysis(df):
    missing = [col for col in feature_cols if col not in df.columns]

    if missing:
        st.error(f"Missing required columns: {missing}")
        return

    X = df[feature_cols]

    preds = model.predict(X)
    probs = model.predict_proba(X)

    labels = label_encoder.inverse_transform(preds)
    confidence = np.max(probs, axis=1)

    results = df.copy()
    results["predicted_condition"] = labels
    results["confidence"] = confidence

    st.subheader("Batch analysis summary")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total samples", len(results))
    c2.metric("Classes", len(label_encoder.classes_))
    c3.metric("Average confidence", f"{confidence.mean():.1%}")

    st.markdown("### Predicted condition count")
    st.bar_chart(results["predicted_condition"].value_counts())

    st.markdown("### Results table")
    st.dataframe(results, use_container_width=True)

    st.download_button(
        "Download predictions",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="mova_predictions.csv",
        mime="text/csv"
    )


# ============================================================
# HEADER
# ============================================================

st.markdown('<div class="main-title">MOVA Monitor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Preventive acoustic monitoring for arteriovenous fistula care.</div>',
    unsafe_allow_html=True
)

if model is None:
    st.error("Model files were not found. Run `train_model.py` first to create the `models` folder.")
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

show_logo()

st.sidebar.markdown("### View mode")

view_mode = st.sidebar.radio(
    "View mode",
    ["Patient view", "Clinical view"],
    label_visibility="collapsed"
)

st.sidebar.markdown("### Measurement source")

input_mode = st.sidebar.radio(
    "Measurement source",
    ["Upload recording", "Batch analysis", "Live measurement"],
    label_visibility="collapsed"
)

st.sidebar.markdown("### HLPR band mode")

selected_band_mode = st.sidebar.selectbox(
    "HLPR band mode",
    list(HLPR_BAND_OPTIONS.keys()),
    label_visibility="collapsed"
)

low_band_range = HLPR_BAND_OPTIONS[selected_band_mode]["low"]
high_band_range = HLPR_BAND_OPTIONS[selected_band_mode]["high"]

st.sidebar.caption(HLPR_BAND_OPTIONS[selected_band_mode]["description"])

st.sidebar.markdown("### Signal validation")

validation_mode = st.sidebar.radio(
    "Signal validation mode",
    ["Research mode", "Strict clinical mode"],
    label_visibility="collapsed"
)

if validation_mode == "Research mode":
    st.sidebar.info(
        "Research mode is more permissive. It allows noisy or weak phantom signals to be saved for calibration."
    )
else:
    st.sidebar.warning(
        "Strict clinical mode is conservative and may reject noisy or weak measurements."
    )

st.sidebar.markdown("---")
st.sidebar.markdown("### Model")
st.sidebar.write("Random Forest")
st.sidebar.write(list(label_encoder.classes_))

with st.sidebar.expander("Required model features"):
    st.write(feature_cols)

with st.sidebar.expander("Measurement workflow"):
    st.markdown(
        """
        <div class="step-box">1. Select source.</div>
        <div class="step-box">2. Acquire or upload signal.</div>
        <div class="step-box">3. Check signal quality.</div>
        <div class="step-box">4. Review prediction.</div>
        <div class="step-box">5. Save measurement for future dataset.</div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# UPLOAD RECORDING
# ============================================================

if input_mode == "Upload recording":
    st.header("Analyze recorded signal")

    st.write(
        "Upload a WAV recording acquired from MOVA or from a previous experimental measurement. "
        "The system extracts acoustic features, calculates HLPR, displays the spectrogram, "
        "and classifies the acoustic pattern."
    )

    duration_seconds = st.slider(
        "Analysis window duration",
        min_value=2.0,
        max_value=15.0,
        value=4.0,
        step=1.0
    )

    wav_file = st.file_uploader("Upload WAV file", type=["wav"])

    if wav_file:
        st.audio(wav_file)

        try:
            signal, fs = librosa.load(
                io.BytesIO(wav_file.getvalue()),
                sr=22050,
                mono=True,
                duration=duration_seconds
            )

            (
                feature_df,
                signal_norm,
                freqs,
                psd,
                label,
                confidence,
                proba,
                quality_label,
                quality_message,
                signal_is_valid
            ) = process_and_display_measurement(
                signal=signal,
                fs=fs,
                selected_band_mode=selected_band_mode,
                validation_mode=validation_mode,
                low_band_range=low_band_range,
                high_band_range=high_band_range,
                view_mode=view_mode
            )

            output = feature_df.copy()
            output["predicted_condition"] = label
            output["confidence"] = confidence
            output["fs"] = fs
            output["duration_s"] = len(signal) / fs
            output["hlpr_band_mode"] = selected_band_mode
            output["validation_mode"] = validation_mode
            output["signal_quality"] = quality_label
            output["signal_quality_message"] = quality_message

            st.download_button(
                "Download measurement features",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="mova_wav_measurement_features.csv",
                mime="text/csv"
            )

            report_text = create_measurement_report_text(
                predicted_label=label,
                confidence=confidence,
                fs=fs,
                duration_s=len(signal) / fs,
                selected_band_mode=selected_band_mode,
                validation_mode=validation_mode,
                quality_label=quality_label,
                quality_message=quality_message,
                true_condition="Uploaded recording",
                feature_df=feature_df
            )

            st.download_button(
                "Download measurement report",
                data=report_text.encode("utf-8"),
                file_name="mova_wav_measurement_report.txt",
                mime="text/plain"
            )

        except Exception as e:
            st.error(f"Could not process WAV file: {e}")


# ============================================================
# BATCH ANALYSIS
# ============================================================

elif input_mode == "Batch analysis":
    st.header("Analyze feature dataset")

    st.write(
        "Upload a CSV file containing extracted acoustic features to classify multiple measurements "
        "and generate summary results."
    )

    st.info(
        "Batch analysis uses the HLPR values already contained in the uploaded CSV. "
        "To recalculate HLPR with a selected band mode, use Upload recording or Live measurement."
    )

    csv_file = st.file_uploader("Upload CSV file", type=["csv"])

    if csv_file:
        df = pd.read_csv(csv_file)
        df.columns = df.columns.str.strip()

        st.markdown("### Dataset preview")
        st.dataframe(df.head(), use_container_width=True)

        show_batch_analysis(df)


# ============================================================
# LIVE MEASUREMENT
# ============================================================

elif input_mode == "Live measurement":
    st.header("Start new MOVA measurement")

    st.write(
        "Acquire a new signal window from the MOVA device and process it automatically. "
        "This mode is prepared for local acquisition through the device endpoint."
    )

    st.info(
        "This section does not require the device for the app to load. "
        "It only connects to the device when you press Start measurement."
    )

    device_ip = st.text_input("MOVA device IP", value="172.20.10.4")

    measurement_duration = st.slider(
        "Measurement duration",
        min_value=2,
        max_value=15,
        value=4,
        step=1
    )

    st.caption(
        "Start with 2–4 seconds for testing. Once the connection is stable, increase to 15 seconds."
    )

    col_start, col_repeat = st.columns([1, 1])

    with col_start:
        start = st.button("Start measurement", type="primary")

    with col_repeat:
        repeat = st.button("Repeat measurement")

    if repeat:
        st.rerun()

    if start:
        try:
            progress = st.progress(0)
            status_text = st.empty()

            status_text.write("Preparing MOVA measurement...")
            progress.progress(10)
            time.sleep(0.5)

            status_text.write("Requesting signal from MOVA device...")
            progress.progress(25)

            signal, fs = acquire_from_arduino(
                ip=device_ip,
                timeout_seconds=measurement_duration + 25
            )

            progress.progress(65)
            status_text.write("Processing signal...")

            (
                feature_df,
                signal_norm,
                freqs,
                psd,
                label,
                confidence,
                proba,
                quality_label,
                quality_message,
                signal_is_valid
            ) = process_and_display_measurement(
                signal=signal,
                fs=fs,
                selected_band_mode=selected_band_mode,
                validation_mode=validation_mode,
                low_band_range=low_band_range,
                high_band_range=high_band_range,
                view_mode=view_mode
            )

            progress.progress(100)
            status_text.write("Measurement complete.")

            st.markdown("### Save this live measurement")

            true_condition = st.selectbox(
                "True experimental condition",
                [
                    "Unknown",
                    "Control 0%",
                    "Stenosis 50%",
                    "Stenosis 80%",
                    "Pump off",
                    "Pump on",
                    "Invalid / Do not use for training"
                ]
            )

            save_button = st.button("Save live measurement")

            if save_button:
                (
                    signal_path,
                    features_path,
                    metadata_path,
                    report_path,
                    report_text
                ) = save_measurement(
                    signal=signal,
                    fs=fs,
                    feature_df=feature_df,
                    predicted_label=label,
                    confidence=confidence,
                    true_condition=true_condition,
                    selected_band_mode=selected_band_mode,
                    validation_mode=validation_mode,
                    quality_label=quality_label,
                    quality_message=quality_message
                )

                st.success("Live measurement saved successfully.")
                st.write(f"Signal saved to: `{signal_path}`")
                st.write(f"Features saved to: `{features_path}`")
                st.write(f"Metadata saved to: `{metadata_path}`")
                st.write(f"Report saved to: `{report_path}`")

            output = feature_df.copy()
            output["predicted_condition"] = label
            output["confidence"] = confidence
            output["fs"] = fs
            output["duration_s"] = len(signal) / fs
            output["hlpr_band_mode"] = selected_band_mode
            output["validation_mode"] = validation_mode
            output["signal_quality"] = quality_label
            output["signal_quality_message"] = quality_message

            st.download_button(
                "Download live measurement features",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="mova_live_measurement_features.csv",
                mime="text/csv"
            )

            report_text = create_measurement_report_text(
                predicted_label=label,
                confidence=confidence,
                fs=fs,
                duration_s=len(signal) / fs,
                selected_band_mode=selected_band_mode,
                validation_mode=validation_mode,
                quality_label=quality_label,
                quality_message=quality_message,
                true_condition=true_condition,
                feature_df=feature_df
            )

            st.download_button(
                "Download measurement report",
                data=report_text.encode("utf-8"),
                file_name="mova_live_measurement_report.txt",
                mime="text/plain"
            )

        except Exception as e:
            st.error(f"Could not complete the measurement: {e}")


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "MOVA is an investigational preventive monitoring support tool. "
    "It does not diagnose stenosis or replace clinical evaluation, Doppler ultrasound, or emergency medical care."
)
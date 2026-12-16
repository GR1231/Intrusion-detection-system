#CICFlowMeter-alapu halozati forgalom osztalyozasa mentett modellekkel.
from pathlib import Path
from typing import Callable, Mapping, Optional
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "captured_traffic"
INPUT_DIR = CAPTURE_DIR / "flows.csv"
OUTPUT_DIR = Path("forgalom_osztalyozas")
LogCallback = Callable[[str], None]

# A tanitasi adathalmaz CICFlowMeter-oszlopnevei es a csomagfigyelo
# altal eloallitott rovid oszlopnevek kozotti megfeleltetes.
# A kulcs a modell feature_names_in_ listajaban szereplo nev.
FEATURE_MAPPING = {
    "Destination Port": "dst_port",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Backward Packets": "tot_bwd_pkts",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Total Length of Bwd Packets": "totlen_bwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Bwd Packet Length Mean": "bwd_pkt_len_mean",
    "Bwd Packet Length Std": "bwd_pkt_len_std",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Std": "flow_iat_std",
    "Flow IAT Max": "flow_iat_max",
    "Flow IAT Min": "flow_iat_min",
    "Fwd IAT Total": "fwd_iat_tot",
    "Fwd IAT Mean": "fwd_iat_mean",
    "Fwd IAT Std": "fwd_iat_std",
    "Fwd IAT Max": "fwd_iat_max",
    "Fwd IAT Min": "fwd_iat_min",
    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Bwd IAT Max": "bwd_iat_max",
    "Bwd IAT Min": "bwd_iat_min",
    "Fwd PSH Flags": "fwd_psh_flags",
    "Bwd PSH Flags": "bwd_psh_flags",
    "Fwd URG Flags": "fwd_urg_flags",
    "Bwd URG Flags": "bwd_urg_flags",
    "Fwd Header Length": "fwd_header_len",
    "Bwd Header Length": "bwd_header_len",
    "Fwd Packets/s": "fwd_pkts_s",
    "Bwd Packets/s": "bwd_pkts_s",
    "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max",
    "Packet Length Mean": "pkt_len_mean",
    "Packet Length Std": "pkt_len_std",
    "Packet Length Variance": "pkt_len_var",
    "FIN Flag Count": "fin_flag_cnt",
    "SYN Flag Count": "syn_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "CWE Flag Count": "cwr_flag_count",
    "ECE Flag Count": "ece_flag_cnt",
    "Down/Up Ratio": "down_up_ratio",
    "Average Packet Size": "pkt_size_avg",
    "Avg Fwd Segment Size": "fwd_seg_size_avg",
    "Avg Bwd Segment Size": "bwd_seg_size_avg",
    # Egyes CICFlowMeter CSV-kben a duplikalt oszlop .1 utotagot kap.
    "Fwd Header Length.1": "fwd_header_len",
    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg",
    "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",
    "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Subflow Fwd Packets": "subflow_fwd_pkts",
    "Subflow Fwd Bytes": "subflow_fwd_byts",
    "Subflow Bwd Packets": "subflow_bwd_pkts",
    "Subflow Bwd Bytes": "subflow_bwd_byts",
    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",
    "act_data_pkt_fwd": "fwd_act_data_pkts",
    "min_seg_size_forward": "fwd_seg_size_min",
    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Active Max": "active_max",
    "Active Min": "active_min",
    "Idle Mean": "idle_mean",
    "Idle Std": "idle_std",
    "Idle Max": "idle_max",
    "Idle Min": "idle_min",
}


def _log(log: Optional[LogCallback], message: str) -> None:
    if log is not None:
        log(message)


def default_input_path() -> Path:
    captures = list(CAPTURE_DIR.glob("live_capture_*.csv"))
    if not captures:
        return INPUT_DIR
    return max(captures, key=lambda path: path.stat().st_mtime)


def load_traffic(file_path: Path, log: Optional[LogCallback] = None):
    _log(log, f"\nForgalmi adatok betöltése: {file_path}\n")
    df = pd.read_csv(file_path, low_memory=False, encoding="utf-8-sig")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    if df.empty:
        raise ValueError("A bemeneti CSV nem tartalmaz adatokat.")
    _log(log, f"Betöltött forgalmi minták: {len(df):,}\n")
    _log(log, f"Bemeneti oszlopok: {len(df.columns)}\n")
    return df


def prepare_features(df, model, log: Optional[LogCallback] = None):
    #A modell altal vart CICFlowMeter-neveket a csomagfigyelo oszlopaihoz illeszti.
    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        raise ValueError(
            "A modell nem tartalmazza a feature_names_in_ informaciot. "
            "DataFrame bemenettel tanitott modellt hasznalj."
        )

    # Kis/nagybetu fuggetlen oszlopindex a bemeneti CSV-hez.
    source_columns = {}
    for column in df.columns:
        source_columns.setdefault(str(column).strip().casefold(), column)

    X = pd.DataFrame(index=df.index)
    missing = []
    for feature in expected:
        feature_key = str(feature).strip().casefold()

        # Eloszor a kozvetlen nev-egyezest probaljuk (CICFlowMeter CSV-khez).
        source_name = source_columns.get(feature_key)

        # Ha nincs kozvetlen egyezes, a csomagfigyelo rovid nevet keressuk.
        if source_name is None:
            mapped_name = FEATURE_MAPPING.get(str(feature).strip())
            if mapped_name is not None:
                source_name = source_columns.get(mapped_name.casefold())

        if source_name is None:
            missing.append(feature)
            continue

        X[feature] = pd.to_numeric(df[source_name], errors="coerce")

    if missing:
        details = "\n".join(f"  - {feature}" for feature in missing[:20])
        if len(missing) > 20:
            details += f"\n  ... es tovabbi {len(missing) - 20} jellemzo"
        raise ValueError(
            f"{len(missing)} tanitasi jellemzo nem talalhato a bemeneti CSV-ben:\n"
            f"{details}\n"
            "Ellenorizd, hogy a csomagfigyelo ugyanazokat a jellemzoket "
            "allitja-e elo, amelyek a FEATURE_MAPPING tablaban szerepelnek."
        )

    X = X.replace([np.inf, -np.inf], np.nan)
    all_missing = X.columns[X.isna().all()].tolist()
    if all_missing:
        _log(
            log,
            f"Figyelem: {len(all_missing)} jellemzo minden erteke hianyzik; "
            "az imputer kezeli őket.\n",
        )
    _log(log, f"Sikeresen illesztett jellemzők: {X.shape[1]}\n")
    return X


def load_model(model_path: Path, log: Optional[LogCallback] = None):
    _log(log, f"Modell betöltése: {model_path}\n")
    model = joblib.load(model_path)
    classes = getattr(model, "classes_", None)
    if classes is None or not {0, 1}.issubset(set(classes)):
        raise ValueError("A modellnek a 0 (BENIGN) es 1 (ATTACK) osztalyokat kell ismernie.")
    return model


def predict_traffic(
    model_name: str,
    model_path: Path,
    df: pd.DataFrame,
    input_path: Path,
    log: Optional[LogCallback] = None,
):
    model = load_model(model_path, log)
    X = prepare_features(df, model, log)
    predictions = model.predict(X)
    if not set(np.unique(predictions)).issubset({0, 1}):
        raise ValueError("A modell ismeretlen osztalycimket adott vissza.")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        attack_index = list(model.classes_).index(1)
        attack_probabilities = probabilities[:, attack_index]
    else:
        attack_probabilities = np.full(len(predictions), np.nan)

    result = pd.DataFrame({
        "Predicted_Label": np.where(predictions == 0, "BENIGN", "ATTACK"),
        "Attack_Probability": attack_probabilities,
    }, index=df.index)
    output_df = pd.concat([df, result], axis=1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{model_name}_predictions.csv"
    output_df.to_csv(output_path, index=False)

    benign = int(np.sum(predictions == 0))
    attack = int(np.sum(predictions == 1))
    _log(log, "\n========== EREDMÉNYEK ==========\n")
    _log(log, f"Modell: {model_name}\n")
    _log(log, f"Modellfájl: {model_path}\n")
    _log(log, f"Összes forgalmi minta: {len(predictions):,}\n")
    _log(log, f"Normál forgalom: {benign:,}\n")
    _log(log, f"Támadó forgalom: {attack:,}\n")
    _log(log, f"Támadások aránya: {attack / len(predictions) * 100:.2f}%\n")
    _log(log, f"Eredmények mentve: {output_path}\n")
    return output_df


def run_detection(
    input_path: Path,
    model_paths: Mapping[str, Path],
    log: Optional[LogCallback] = None,
) -> tuple[dict[str, pd.DataFrame], list[tuple[str, str]]]:
    df = load_traffic(input_path, log)
    results = {}
    failed = []

    for name, model_path in model_paths.items():
        try:
            _log(log, f"\n{'=' * 50}\n")
            _log(log, f"{name} modell futtatása...\n")
            result = predict_traffic(name, model_path, df, input_path, log)
            results[name] = result
        except Exception as error:
            failed.append((name, str(error)))
            _log(log, f"HIBA ({name}): {error}\n")

    return results, failed


def format_detection_summary(
    results: Mapping[str, pd.DataFrame],
    failed: list[tuple[str, str]],
) -> str:
    summary_parts = []
    for name, result in results.items():
        attacks = int((result["Predicted_Label"] == "ATTACK").sum())
        benign = int((result["Predicted_Label"] == "BENIGN").sum())
        rate = attacks / len(result) * 100 if len(result) else 0.0
        summary_parts.append(
            f"{name}: {attacks:,} támadás, {benign:,} normál ({rate:.2f}%)"
        )

    summary = " | ".join(summary_parts)
    if failed:
        failure_names = ", ".join(name for name, _ in failed)
        if summary:
            summary += f" | Hibák: {failure_names}"
        else:
            summary = f"Hibák: {failure_names}"
    return summary


def save_predictions(result: pd.DataFrame, output_path: Path) -> None:
    result.to_csv(output_path, index=False)

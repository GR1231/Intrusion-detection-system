
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_DIR = Path("tanulas_eredmenyek")
OUTPUT_DIR = Path("forgalom_osztalyozas")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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

    # duplikalva van ez az egy jellemzo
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


MODEL_FILES = {
    "naive_bayes": "naive_bayes.joblib",
    "decision_tree": "decision_tree.joblib",
    "random_forest": "random_forest.joblib",
}

# Modell betoltese
def load_model(model_name):

    if model_name not in MODEL_FILES:
        raise ValueError(f"Ismeretlen modell: {model_name}")

    model_path = MODEL_DIR / MODEL_FILES[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modell nem talalhato: {model_path.resolve()}"
        )

    print(f"Modell betoltese: {model_name}")

    return joblib.load(model_path)


# CICFlowMeter CSV betoltese
def load_traffic(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"CICFlowMeter fajl nem talalhato: {file_path.resolve()}"
        )

    print(f"Forgalom betoltese: {file_path}")

    df = pd.read_csv(file_path, low_memory=False)

    df.columns = df.columns.str.strip()

    df = df.loc[:, ~df.columns.duplicated()].copy()

    if df.empty:
        raise ValueError("A bemeneti CSV nem tartalmaz adatokat.")

    print(f"Betoltott forgalmi mintak: {len(df):,}")
    print(f"Bemeneti oszlopok: {len(df.columns)}")

    return df


# Jellemzok illesztese a tanitasi adathalmazhoz
def prepare_features(df, model):

    # Tanitasi jellemzok lekerdezese
    expected_features = getattr(model, "feature_names_in_", None)

    if expected_features is None:
        raise ValueError(
            "A modell nem tartalmazza a tanitasi jellemzoneveket. "
            "Ellenorizd a modell mentését."
        )

    expected_features = list(expected_features)

    # Bemeneti oszlopnevek normalizalasa
    source_columns = {
        col.strip().lower(): col
        for col in df.columns
    }

    X = pd.DataFrame(index=df.index)

    missing_features = []

    # Jellemzok megfeleltetese
    for feature in expected_features:

        source_name = FEATURE_MAPPING.get(feature)

        if source_name is None:
            missing_features.append(feature)
            continue

        source_name = source_name.lower()

        if source_name not in source_columns:
            missing_features.append(
                f"{feature} (CICFlowMeter: {source_name})"
            )
            continue

        original_column = source_columns[source_name]

        X[feature] = pd.to_numeric(
            df[original_column],
            errors="coerce"
        )

    # Hianyzo jellemzok ellenorzese
    if missing_features:

        print("\nHIBA: Nem sikerult minden jellemzot megfeleltetni!")

        for feature in missing_features:
            print(f" - {feature}")

        raise ValueError(
            f"{len(missing_features)} hianyzo jellemzo. "
            "Az osztalyozas megszakitva."
        )

    # Vegtelen ertekek kezelese
    X = X.replace([np.inf, -np.inf], np.nan)

    print(f"\nSikeresen megfeleltetett jellemzok: {X.shape[1]}")

    return X


# Forgalom osztalyozasa
def predict_traffic(model_name, df):

    model = load_model(model_name)

    X = prepare_features(df, model)

    print(f"\n{model_name} osztalyozas...")

    predictions = model.predict(X)

    # Tamadas valoszinusege
    probabilities = model.predict_proba(X)

    attack_class_index = list(model.classes_).index(1)

    attack_probabilities = probabilities[:, attack_class_index]

    # Eredmenyek osszeallitasa
    results = pd.DataFrame({
        "Predicted_Label": np.where(
            predictions == 0,
            "BENIGN",
            "ATTACK"
        ),
        "Attack_Probability": attack_probabilities,
    }, index=df.index)

    # Eredeti CICFlowMeter adatok megorzese
    output_df = pd.concat(
        [df, results],
        axis=1
    )

    # Eredmenyek mentese
    output_path = OUTPUT_DIR / f"{model_name}_predictions.csv"

    output_df.to_csv(output_path, index=False)

    # Statisztikak
    benign_count = (predictions == 0).sum()
    attack_count = (predictions == 1).sum()

    print("\n========== EREDMENYEK ==========")
    print(f"Modell: {model_name}")
    print(f"Osszes forgalmi minta: {len(predictions):,}")
    print(f"Normal forgalom: {benign_count:,}")
    print(f"Tamado forgalom: {attack_count:,}")

    print(
        f"Tamadasok aranya: "
        f"{attack_count / len(predictions) * 100:.2f}%"
    )

    print(f"Eredmenyek mentve: {output_path}")

    print("================================")

    return output_df


# Program inditasa
def main():

    parser = argparse.ArgumentParser(
        description="CICFlowMeter forgalom osztalyozasa mentett IDS modellekkel."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="CICFlowMeter altal generalt CSV fajl."
    )

    parser.add_argument(
        "--model",
        choices=[
            "naive_bayes",
            "decision_tree",
            "random_forest",
            "all"
        ],
        default="all",
        help="Hasznalando modell."
    )

    args = parser.parse_args()

    # Forgalom betoltese
    df = load_traffic(args.input)

    # Modellek kivalasztasa
    if args.model == "all":
        models = list(MODEL_FILES.keys())
    else:
        models = [args.model]

    # Osztalyozas
    for model_name in models:

        predict_traffic(model_name, df)

    print("\nProgram befejezve.")


if __name__ == "__main__":
    main()

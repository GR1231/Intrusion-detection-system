#CICFlowMeter-alapu halozati forgalom osztalyozasa mentett modellekkel.
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

INPUT_DIR = Path("captured_traffic/live_capture_20261216_200539.csv")
DEFAULT_MODEL_DIR = Path("tanulas_eredmenyek")
OUTPUT_DIR = Path("forgalom_osztalyozas")
MODEL_FILES = {
    "naive_bayes": "naive_bayes.joblib",
    "decision_tree": "decision_tree.joblib",
    "random_forest": "random_forest.joblib",
}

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


def clean_path(value):
    return Path(value.strip().strip('"').strip("'")).expanduser()


def prompt_existing_file(prompt, default=None, extensions=None):
    while True:
        suffix = f" [{default}]" if default is not None else ""
        value = input(f"{prompt}{suffix}: ").strip()
        if not value and default is not None:
            path = Path(default).expanduser()
        elif not value:
            print("A fajl eleresi utja nem lehet ures.")
            continue
        else:
            path = clean_path(value)
        if not path.is_file():
            print(f"A fajl nem talalhato: {path.resolve()}")
            continue
        if extensions and path.suffix.lower() not in extensions:
            print(f"Nem megfelelo fajlkiterjesztes. Elfogadott: {', '.join(extensions)}")
            continue
        return path


def load_traffic(file_path):
    print(f"\nForgalmi adatok betoltese: {file_path}")
    df = pd.read_csv(file_path, low_memory=False, encoding="utf-8-sig")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    if df.empty:
        raise ValueError("A bemeneti CSV nem tartalmaz adatokat.")
    print(f"Betoltott forgalmi mintak: {len(df):,}")
    print(f"Bemeneti oszlopok: {len(df.columns)}")
    return df


def prepare_features(df, model):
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
        print(
            f"Figyelem: {len(all_missing)} jellemzo minden erteke hianyzik; "
            "az imputer kezeli oket."
        )
    print(f"Sikeresen illesztett jellemzok: {X.shape[1]}")
    return X


def load_model(model_path):
    print(f"Modell betoltese: {model_path}")
    model = joblib.load(model_path)
    classes = getattr(model, "classes_", None)
    if classes is None or not {0, 1}.issubset(set(classes)):
        raise ValueError("A modellnek a 0 (BENIGN) es 1 (ATTACK) osztalyokat kell ismernie.")
    return model


def predict_traffic(model_name, model_path, df, input_path):
    model = load_model(model_path)
    X = prepare_features(df, model)
    print(f"\n{model_name} osztalyozas...")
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
    print("\n========== EREDMENYEK ==========")
    print(f"Modell: {model_name}")
    print(f"Modell fajl: {model_path}")
    print(f"Osszes forgalmi minta: {len(predictions):,}")
    print(f"Normal forgalom: {benign:,}")
    print(f"Tamado forgalom: {attack:,}")
    print(f"Tamadasok aranya: {attack / len(predictions) * 100:.2f}%")
    print(f"Eredmenyek mentve: {output_path}")
    return output_df


def choose_models():
    print("\nValaszthato modellek:")
    for name in MODEL_FILES:
        print(f"  - {name}")
    print("  - all (mindharom modell)")
    while True:
        selection = input("Hasznalando modell(ek) (vesszovel elvalasztva vagy all) [all]: ").strip().lower() or "all"
        if selection == "all":
            return list(MODEL_FILES)
        selected = [part.strip() for part in selection.split(",") if part.strip()]
        unknown = [name for name in selected if name not in MODEL_FILES]
        if selected and not unknown:
            return list(dict.fromkeys(selected))
        print(f"Ismeretlen modellnev: {', '.join(unknown) if unknown else selection}")


def collect_model_paths(model_names):
    paths = {}
    for name in model_names:
        paths[name] = prompt_existing_file(
            f"Add meg a(z) {name} modell .joblib fajljat",
            default=DEFAULT_MODEL_DIR / MODEL_FILES[name],
            extensions={".joblib"},
        )
    return paths


def main():
    print("\n========== HALOZATI FORGALOM FELISMERES - IDS ==========")
    input_path = prompt_existing_file("Bemeneti CICFlowMeter CSV eleresi utja", default=INPUT_DIR, extensions={".csv"})
    selected_models = choose_models()
    model_paths = collect_model_paths(selected_models)
    df = load_traffic(input_path)

    successful, failed = [], []
    for name in selected_models:
        try:
            predict_traffic(name, model_paths[name], df, input_path)
            successful.append(name)
        except Exception as error:
            failed.append((name, str(error)))
            print(f"\nHIBA a(z) {name} modell futtatasa kozben: {error}")

    print("\n========== FUTTATAS OSSZEGZESE ==========")
    print(f"Sikeres modellek: {', '.join(successful) if successful else 'nincs'}")
    if failed:
        print("Sikertelen modellek:")
        for name, message in failed:
            print(f"  - {name}: {message}")
    print("Program befejezve.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nA felhasznalo megszakitotta a programot.")
    except Exception as error:
        print(f"\nHIBA: {error}")
        raise

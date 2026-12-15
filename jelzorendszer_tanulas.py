#IDS modellek tanitasa es ertekelese.
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#Artalmatlan hiba uzenetek elkerulese
import matplotlib
matplotlib.use("Agg")

from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
)


DATASET_DIR = Path("Bemeneti-adathalmaz")
OUTPUT_DIR = Path("tanulas_eredmenyek")
PICTURE_OUTPUT_DIR = OUTPUT_DIR / "modell_kepek"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def normalize_columns(df):
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df.loc[:, ~df.columns.duplicated()].copy()


def load_dataset(folder_path):
    #CSV-k betoltese/osszeolvasztasa, cimkek es numerikus jellemzok ellenorzese.
    folder_path = Path(folder_path)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Adathalmaz mappa nem talalhato: {folder_path.resolve()}")

    merged_path = folder_path / "Bemeneti-adat-osszes.csv"
    if merged_path.exists():
        print(f"Meglevo osszefuzott CSV betoltese: {merged_path}")
        df = normalize_columns(pd.read_csv(merged_path, low_memory=False, encoding="utf-8-sig"))
    else:
        csv_files = sorted(p for p in folder_path.glob("*.csv") if p.name != merged_path.name)
        if not csv_files:
            raise FileNotFoundError(f"Nem talalhato CSV fajl: {folder_path.resolve()}")
        print(f"{len(csv_files)} CSV fajl osszefuzese...")
        parts, reference_columns = [], None
        for path in csv_files:
            print(f"  Betoltes: {path.name}")
            part = normalize_columns(pd.read_csv(path, low_memory=False, encoding="utf-8-sig"))
            columns = set(part.columns)
            if reference_columns is None:
                reference_columns = columns
            elif columns != reference_columns:
                print(f"Figyelem: {path.name} oszlopai elternek az elso CSV-tol; hianyzo oszlopai NaN erteket kapnak.")
            parts.append(part)
        df = normalize_columns(pd.concat(parts, ignore_index=True, sort=False))
        df.to_csv(merged_path, index=False)
        print(f"Osszefuzott adathalmaz mentve: {merged_path}")

    label_columns = [c for c in df.columns if c.casefold() == "label"]
    if len(label_columns) != 1:
        raise ValueError("Az adathalmaznak pontosan egy 'Label' nevu oszlopot kell tartalmaznia.")
    label_column = label_columns[0]
    labels = df[label_column].astype("string").str.strip().str.upper()
    valid = labels.notna() & labels.ne("")
    df, labels = df.loc[valid].copy(), labels.loc[valid]
    y = (labels != "BENIGN").astype("int8")  # BENIGN=0, minden mas nem ures cimke=1

    X = df.drop(columns=[label_column]).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    if X.empty or X.shape[1] == 0:
        raise ValueError("Nem talalhato hasznalhato numerikus jellemzo.")
    if y.nunique() != 2:
        raise ValueError("Az adathalmaznak normal (BENIGN) es tamado (ATTACK) mintakat is tartalmaznia kell.")
    if y.value_counts().min() < 2:
        raise ValueError("Mindket osztalybol legalabb ket minta kell a stratifikalt felosztashoz.")

    print("\n========== ADATHALMAZ INFORMACIOK ==========")
    print(f"Adathalmaz merete: {len(df):,} sor, {df.shape[1]} oszlop")
    print(f"Hasznalt jellemzok szama: {X.shape[1]}")
    print(f"Normal mintak: {(y == 0).sum():,}")
    print(f"Tamadas mintak: {(y == 1).sum():,}")
    return X, y


def split_dataset(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def create_models():
    #Az imputalas es skalazas a modellekkel egyutt mentett pipeline adattipus resze.
    return {
        "Naive Bayes": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
            ("classifier", GaussianNB()),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
            ("classifier", DecisionTreeClassifier(
                random_state=RANDOM_STATE, class_weight="balanced",
                max_depth=20, min_samples_leaf=2,
            )),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
            ("classifier", RandomForestClassifier(
                n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1,
                class_weight="balanced", max_depth=25, min_samples_leaf=2,
            )),
        ]),
    }


def undersample(X_train, y_train):
    #Alulmintavetelezes kizarolag a tanito adatokon, tesztadat-szivargas nelkul.
    return RandomUnderSampler(random_state=RANDOM_STATE).fit_resample(X_train, y_train)


def train_and_evaluate(models, X_train, X_test, y_train, y_test):
    results, trained_models = [], {}
    PICTURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        print(f"\n{name} tanitasa...")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        attack_index = list(model.classes_).index(1)
        attack_probabilities = probabilities[:, attack_index]

        metrics = {
            "Modell": name,
            "Helyesseg": accuracy_score(y_test, predictions),
            "Pontossag": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-Score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, attack_probabilities),
        }
        results.append(metrics)
        trained_models[name] = model
        print(" | ".join(f"{key}: {value:.4f}" for key, value in metrics.items() if key != "Modell"))
        print("\nKlasszifikacios riport:")
        print(classification_report(
            y_test, predictions, labels=[0, 1], target_names=["Normal", "Tamadas"], zero_division=0,
        ))

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        plt.figure(figsize=(5, 4))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Normal", "Tamadas"], yticklabels=["Normal", "Tamadas"])
        plt.xlabel("Predikalt osztaly")
        plt.ylabel("Tenyleges osztaly")
        plt.title(f"Konfuzios matrix - {name}")
        plt.tight_layout()
        filename = name.lower().replace(" ", "_")
        plt.savefig(PICTURE_OUTPUT_DIR / f"konfuzios_matrix_{filename}.png", dpi=150)
        plt.close()

    # IDS feladatnal az F1-score szerinti rendezett osszehasonlitas hasznosabb,
    # mert a pontossag onmagaban elfedheti a tamadasok kihagyasat.
    results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    return results_df, trained_models


def compare_models(results_df):
    print("\n========== MODELLEK OSSZEHASONLITASA ==========")
    print(results_df.to_string(index=False, formatters={
        col: "{:.4f}".format for col in ["Helyesseg", "Pontossag", "Recall", "F1-Score", "ROC-AUC"]
    }))
    print("")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_DIR / "modell_osszehasonlitas.csv", index=False)

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(data=results_df, x="Modell", y="F1-Score", hue="Modell", palette="viridis", legend=False)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Modell")
    ax.set_title("Modellek F1-score alapjan")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)
    plt.tight_layout()
    plt.savefig(PICTURE_OUTPUT_DIR / "modell_f1_osszehasonlitas.png", dpi=150)
    plt.close()


def save_models(models):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        filename = name.lower().replace(" ", "_") + ".joblib"
        path = OUTPUT_DIR / filename
        joblib.dump(model, path)
        print(f"Modell mentve: {path.resolve()}")


def main():
    X, y = load_dataset(DATASET_DIR)
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    print(f"\nTanito mintak alulmintavetelezes elott: {len(X_train):,}")
    print(f"Tesztmintak: {len(X_test):,}")
    X_train, y_train = undersample(X_train, y_train)
    print("\nTanito adatok alulmintavetelezes utan:")
    print(f"Tanito mintak: {len(X_train):,}")
    print(f"Tesztmintak: {len(X_test):,}")
    print(f"Normal tanito mintak: {(y_train == 0).sum():,}")
    print(f"Tamado tanito mintak: {(y_train == 1).sum():,}")

    results, models = train_and_evaluate(create_models(), X_train, X_test, y_train, y_test)
    compare_models(results)
    save_models(models)
    print("\nA tanitas es ertekeles befejezodott.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nA felhasznalo megszakitotta a programot.")
    except Exception as error:
        print(f"\nHIBA: {error}")
        raise

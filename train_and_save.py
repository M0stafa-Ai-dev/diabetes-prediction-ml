import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from xgboost import XGBClassifier

# Paths
DATA_PATH = "diabetes_prediction_dataset.csv"
CHART_DIR = os.path.join("static", "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# Color palette
MY_COLORS = [
    "#8c0404", "#f25ed0", "#000000", "#16A085", "#34495E", "#21618C",
    "#512E5F", "#45B39D", "#AAB7B8", "#20B2AA", "#FF7F50", "#DA70D6",
]

INSIGHT_TITLES = {
    1: "Diabetes Rate by Gender",
    2: "Diabetes Rate by Smoking History",
    3: "Overall Diabetes Distribution",
    4: "Hypertension Distribution",
    5: "BMI Distribution vs. Diabetes",
    6: "HbA1c Level Distribution vs. Diabetes",
    7: "Age vs. BMI by Diabetes Status (Sample: 1,000)",
    8: "Blood Glucose vs. HbA1c by Diabetes Status (Sample: 1,000)",
    9: "Feature Correlation Heatmap (Label-Encoded)",
}


def remove_legend_if_present(ax):
    leg = ax.get_legend()
    if leg is not None:
        leg.remove()


def main():
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(str(msg))

    log("=== DIABETES PREDICTION PROJECT - REPORT SUMMARY ===")
    log(f"Python: {sys.version.split()[0]}")
    for pkg_name in ["pandas", "numpy", "matplotlib", "seaborn", "sklearn", "xgboost", "joblib", "flask"]:
        try:
            mod = __import__(pkg_name)
            log(f"{pkg_name}: {getattr(mod, '__version__', 'installed')}")
        except ImportError:
            log(f"{pkg_name}: not installed")

    # 1. Load & clean data
    df = pd.read_csv(DATA_PATH)
    raw_rows, raw_cols = df.shape
    null_counts = df.isnull().sum().to_dict()
    dup_count = int(df.duplicated().sum())

    df = df.drop_duplicates().copy()
    clean_rows, clean_cols = df.shape

    log("\n--- 1. DATASET CLEANING ---")
    log(f"Raw shape: {raw_rows} rows x {raw_cols} cols")
    log(f"Duplicates removed: {dup_count} ({dup_count / raw_rows * 100:.2f}%)")
    log(f"Clean shape: {clean_rows} rows x {clean_cols} cols")
    log(f"Null counts: {null_counts}")

    # Keep readable copy BEFORE encoding for EDA charts & defaults
    df_raw = df.copy()

    # 2. Categorical & binary summaries
    log("\n--- 2. CATEGORICAL & BINARY DISTRIBUTIONS ---")
    for cat_col in ["gender", "smoking_history"]:
        vc = df_raw[cat_col].value_counts()
        rates = df_raw.groupby(cat_col)["diabetes"].mean() * 100
        log(f"\n{cat_col}:")
        for k, cnt in vc.items():
            pos_cnt = int(df_raw.loc[df_raw[cat_col] == k, "diabetes"].sum())
            log(f"  {k}: {cnt} ({cnt / clean_rows * 100:.2f}%) | Diabetes: {pos_cnt} ({rates[k]:.2f}%)")

    for bin_col in ["diabetes", "hypertension", "heart_disease"]:
        vc = df_raw[bin_col].value_counts().sort_index()
        log(f"\n{bin_col}:")
        for k, cnt in vc.items():
            log(f"  {k}: {cnt} ({cnt / clean_rows * 100:.2f}%)")

    # 3. Numeric descriptive stats & BMI IQR outliers
    num_cols = ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"]
    log("\n--- 3. NUMERIC SUMMARY (CLEAN DATA) ---")
    log(df_raw[num_cols + ["diabetes"]].describe().round(4).to_string())

    q1 = df_raw["bmi"].quantile(0.25)
    q3 = df_raw["bmi"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    bmi_outliers = df_raw[(df_raw["bmi"] < lower_bound) | (df_raw["bmi"] > upper_bound)]
    log("\n--- 4. BMI IQR OUTLIERS (RETAINED AS HIGH-RISK CASES) ---")
    log(f"Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, Lower={lower_bound:.2f}, Upper={upper_bound:.2f}")
    log(f"Outlier rows: {len(bmi_outliers)} ({len(bmi_outliers) / clean_rows * 100:.2f}%)")
    log(f"Diabetes rate in BMI outliers: {bmi_outliers['diabetes'].mean() * 100:.2f}% ({int(bmi_outliers['diabetes'].sum())} cases)")
    log(f"Diabetes rate overall: {df_raw['diabetes'].mean() * 100:.2f}% ({int(df_raw['diabetes'].sum())} cases)")

    # 4. Save limits & readable defaults BEFORE encoding
    data_limits = {
        col: {"min": float(df_raw[col].min()), "max": float(df_raw[col].max())}
        for col in num_cols
    }
    defaults = {}
    for col in df_raw.drop("diabetes", axis=1).columns:
        if col in ["gender", "smoking_history"]:
            defaults[col] = str(df_raw[col].mode()[0])
        elif col in ["hypertension", "heart_disease", "blood_glucose_level"]:
            defaults[col] = int(df_raw[col].median())
        else:
            defaults[col] = round(float(df_raw[col].median()), 2)

    # 5. Encode categorical features with SEPARATE LabelEncoder per column
    encoders = {}
    for col in ["gender", "smoking_history"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    cat_options = {col: encoders[col].classes_.tolist() for col in encoders}

    log("\n--- 5. LABEL ENCODING MAPPING ---")
    for col, classes in cat_options.items():
        mapping = {cls: idx for idx, cls in enumerate(classes)}
        log(f"  {col}: {mapping}")

    # 6. Correlation with diabetes (encoded)
    corr_matrix = df.corr(numeric_only=True)
    log("\n--- 6. CORRELATION WITH DIABETES (ENCODED) ---")
    for col, val in corr_matrix["diabetes"].sort_values(ascending=False).items():
        log(f"  {col}: {val:.4f}")

    # 7. Generate 9 titled EDA charts (using df_raw for readable labels)
    sns.set_style("whitegrid")

    # c1: Diabetes Rate by Gender
    gender_order = df_raw["gender"].value_counts().index.tolist()
    gender_palette = [MY_COLORS[3], MY_COLORS[0], MY_COLORS[4]][:len(gender_order)]
    plt.figure(figsize=(6.5, 4.5))
    ax = sns.barplot(
        data=df_raw, x="gender", y="diabetes",
        order=gender_order, hue="gender", hue_order=gender_order,
        dodge=False, palette=gender_palette,
    )
    remove_legend_if_present(ax)
    plt.title(INSIGHT_TITLES[1])
    plt.xlabel("Gender")
    plt.ylabel("Diabetes Proportion")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c1.png"), dpi=150)
    plt.close()

    # c2: Diabetes Rate by Smoking History
    smoke_order = df_raw["smoking_history"].value_counts().index.tolist()
    smoke_colors = [MY_COLORS[i] for i in [3, 0, 5, 10, 6, 4]][:len(smoke_order)]
    plt.figure(figsize=(7, 4.8))
    ax = sns.barplot(
        data=df_raw, x="smoking_history", y="diabetes",
        order=smoke_order, hue="smoking_history", hue_order=smoke_order,
        dodge=False, palette=smoke_colors,
    )
    remove_legend_if_present(ax)
    plt.title(INSIGHT_TITLES[2])
    plt.xlabel("Smoking History")
    plt.ylabel("Diabetes Proportion")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c2.png"), dpi=150)
    plt.close()

    # c3: Overall Diabetes Distribution (Pie)
    diab_counts = df_raw["diabetes"].value_counts().sort_index()
    plt.figure(figsize=(6, 5.2))
    plt.pie(
        diab_counts.values,
        labels=["Normal (0)", "Diabetes (1)"],
        autopct="%1.1f%%",
        colors=[MY_COLORS[3], MY_COLORS[0]],
        startangle=90,
        explode=(0, 0.08),
    )
    plt.title(INSIGHT_TITLES[3])
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c3.png"), dpi=150)
    plt.close()

    # c4: Hypertension Distribution (Pie)
    hyp_counts = df_raw["hypertension"].value_counts().sort_index()
    plt.figure(figsize=(6, 5.2))
    plt.pie(
        hyp_counts.values,
        labels=["No Hypertension (0)", "Hypertension (1)"],
        autopct="%1.1f%%",
        colors=[MY_COLORS[10], MY_COLORS[6]],
        startangle=90,
        explode=(0, 0.08),
    )
    plt.title(INSIGHT_TITLES[4])
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c4.png"), dpi=150)
    plt.close()

    # c5: BMI Distribution vs Diabetes (Box)
    plt.figure(figsize=(6.5, 4.5))
    ax = sns.boxplot(
        data=df_raw, x="diabetes", y="bmi",
        order=[0, 1], hue="diabetes", hue_order=[0, 1],
        dodge=False, palette=[MY_COLORS[3], MY_COLORS[0]],
    )
    remove_legend_if_present(ax)
    plt.xticks([0, 1], ["Normal (0)", "Diabetes (1)"])
    plt.title(INSIGHT_TITLES[5])
    plt.xlabel("Diabetes Status")
    plt.ylabel("BMI")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c5.png"), dpi=150)
    plt.close()

    # c6: HbA1c Level Distribution vs Diabetes (Box)
    plt.figure(figsize=(6.5, 4.5))
    ax = sns.boxplot(
        data=df_raw, x="diabetes", y="HbA1c_level",
        order=[0, 1], hue="diabetes", hue_order=[0, 1],
        dodge=False, palette=[MY_COLORS[1], MY_COLORS[5]],
    )
    remove_legend_if_present(ax)
    plt.xticks([0, 1], ["Normal (0)", "Diabetes (1)"])
    plt.title(INSIGHT_TITLES[6])
    plt.xlabel("Diabetes Status")
    plt.ylabel("HbA1c Level (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c6.png"), dpi=150)
    plt.close()

    # Deterministic 1,000-row sample for scatter plots
    sample_df = df_raw.sample(n=min(1000, len(df_raw)), random_state=42)

    # c7: Age vs BMI (Scatter)
    plt.figure(figsize=(6.5, 4.5))
    ax = sns.scatterplot(
        data=sample_df, x="age", y="bmi",
        hue="diabetes", hue_order=[0, 1],
        palette=[MY_COLORS[3], MY_COLORS[0]], alpha=0.7,
    )
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) == 2:
        ax.legend(handles, ["Normal (0)", "Diabetes (1)"], title="Status")
    plt.title(INSIGHT_TITLES[7])
    plt.xlabel("Age (years)")
    plt.ylabel("BMI")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c7.png"), dpi=150)
    plt.close()

    # c8: Blood Glucose vs HbA1c (Scatter)
    plt.figure(figsize=(6.5, 4.5))
    ax = sns.scatterplot(
        data=sample_df, x="blood_glucose_level", y="HbA1c_level",
        hue="diabetes", hue_order=[0, 1],
        palette=[MY_COLORS[1], MY_COLORS[5]], alpha=0.7,
    )
    handles, _ = ax.get_legend_handles_labels()
    if len(handles) == 2:
        ax.legend(handles, ["Normal (0)", "Diabetes (1)"], title="Status")
    plt.title(INSIGHT_TITLES[8])
    plt.xlabel("Blood Glucose Level (mg/dL)")
    plt.ylabel("HbA1c Level (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c8.png"), dpi=150)
    plt.close()

    # c9: Correlation Heatmap (Encoded)
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdPu", square=True)
    plt.title(INSIGHT_TITLES[9])
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "c9.png"), dpi=150)
    plt.close()

    # 8. Stratified train/test split (80/20)
    X = df.drop("diabetes", axis=1)
    y = df["diabetes"]
    cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    log("\n--- 7. TRAIN/TEST SPLIT (STRATIFIED 80/20) ---")
    log(f"X_train: {X_train.shape[0]} rows | Diabetes rate: {y_train.mean() * 100:.2f}% ({int(y_train.sum())} pos)")
    log(f"X_test:  {X_test.shape[0]} rows | Diabetes rate: {y_test.mean() * 100:.2f}% ({int(y_test.sum())} pos)")

    # 9. MinMaxScaler fit strictly on X_train (no data leakage)
    scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=cols, index=X_test.index)

    # 10. Train & evaluate the 3 classifiers
    models_dict = {
        "XGBClassifier": XGBClassifier(random_state=42, eval_metric="logloss"),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    model_results = {}
    log("\n--- 8. MODEL EVALUATION RESULTS (TEST SET) ---")
    for name, model in models_dict.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        report_dict = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        model_results[name] = {
            "acc": round(acc * 100, 2),
            "auc": round(auc, 4),
            "precision_1": round(report_dict["1"]["precision"] * 100, 2),
            "recall_1": round(report_dict["1"]["recall"] * 100, 2),
            "f1_1": round(report_dict["1"]["f1-score"] * 100, 2),
            "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "report": report_dict,
        }

        log(f"\n[{name}]")
        log(f"  Accuracy: {acc * 100:.2f}% | ROC-AUC: {auc:.4f}")
        log(f"  Confusion Matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        log(classification_report(y_test, y_pred, digits=4))

        if hasattr(model, "feature_importances_"):
            fi = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
            log("  Feature Importances:")
            for feat, score in fi.items():
                log(f"    {feat}: {score:.4f}")
        elif hasattr(model, "coef_"):
            coefs = pd.Series(model.coef_[0], index=cols).sort_values(key=abs, ascending=False)
            log("  Logistic Regression Coefficients (scaled features):")
            for feat, coef in coefs.items():
                log(f"    {feat}: {coef:.4f}")

        # Plot Confusion Matrix with clear labels
        plt.figure(figsize=(4.8, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal (0)", "Diabetes (1)"],
            yticklabels=["Normal (0)", "Diabetes (1)"],
        )
        plt.title(f"Confusion Matrix: {name}")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()
        plt.savefig(os.path.join(CHART_DIR, f"cm_{name}.png"), dpi=150)
        plt.close()

    # 11. Select best model by Class 1 F1-score (suitable for imbalanced data)
    best_model_name = max(
        model_results, key=lambda k: model_results[k]["report"]["1"]["f1-score"]
    )
    best_model = models_dict[best_model_name]

    log("\n--- 9. BEST MODEL SELECTED ---")
    log(
        f"Selected model: {best_model_name} "
        f"(Class 1 F1={model_results[best_model_name]['f1_1']}%, "
        f"Recall={model_results[best_model_name]['recall_1']}%, "
        f"Precision={model_results[best_model_name]['precision_1']}%, "
        f"Accuracy={model_results[best_model_name]['acc']}%, "
        f"ROC-AUC={model_results[best_model_name]['auc']})"
    )

    # 12. Save all artifacts cleanly
    metadata = {
        "best_model_name": best_model_name,
        "model_results": model_results,
        "cols": cols,
        "limits": data_limits,
        "cats": cat_options,
        "defaults": defaults,
        "insight_titles": INSIGHT_TITLES,
    }
    joblib.dump(best_model, "diabetes_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoders, "encoders.pkl")
    joblib.dump(metadata, "metadata.pkl")

    with open("report_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log("\n[OK] Saved: diabetes_model.pkl, scaler.pkl, encoders.pkl, metadata.pkl, report_summary.txt")
    log(f"[OK] Saved 9 EDA charts + 3 Confusion Matrices inside '{CHART_DIR}'")


if __name__ == "__main__":
    main()
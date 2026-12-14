import os
import warnings

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Prediksi Kinerja Tim Mahasiswa",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "setapProcessT1.xlsx")
TARGET = "SE Process grade"
FEATURES = [
    "meetingHoursTotal",
    "inPersonMeetingHoursTotal",
    "codingDeliverablesHoursTotal",
    "nonCodingDeliverablesHoursTotal",
    "helpHoursTotal",
    "commitCount",
    "issueCount",
]
LABELS = {
    "meetingHoursTotal": "Total jam rapat tim",
    "inPersonMeetingHoursTotal": "Total jam pertemuan langsung",
    "codingDeliverablesHoursTotal": "Total jam pengerjaan coding",
    "nonCodingDeliverablesHoursTotal": "Total jam pengerjaan non-coding",
    "helpHoursTotal": "Total jam memperoleh bantuan",
    "commitCount": "Jumlah commit",
    "issueCount": "Jumlah issue",
}

@st.cache_data
def load_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            "File setapProcessT1.xlsx tidak ditemukan. Pastikan file dataset berada "
            "di folder yang sama dengan app.py di GitHub."
        )
    data = pd.read_excel(file_path, engine="openpyxl")
    missing = [c for c in FEATURES + [TARGET] if c not in data.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan dalam dataset: {missing}")
    data = data.copy()
    for col in FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        data[col] = data[col].fillna(data[col].median())
    data[TARGET] = data[TARGET].astype(str).str.strip().str.upper()
    data = data[data[TARGET].isin(["A", "F"])].copy()
    if data.empty:
        raise ValueError("Dataset tidak memiliki label target A atau F yang valid.")
    return data


@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline mengikuti alur notebook: scaling dipelajari dari data latih saja.
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(class_weight="balanced", random_state=42),
            ),
        ]
    )
    param_grid = {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [None, 3, 5, 8],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="f1_weighted",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ),
        "f1": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "recall_f": recall_score(
            y_test, predictions, labels=["F"], average="macro", zero_division=0
        ),
    }
    return model, metrics, search.best_params_, X_test, y_test, predictions


st.title("📊 Prediksi Kinerja Tim Mahasiswa dalam Menyelesaikan Proyek Kelompok")
st.write(
    "Dashboard ini memperkirakan kategori **SE Process grade (A/F)** berdasarkan "
    "aktivitas kerja tim, seperti jam rapat, jam pengerjaan, jumlah commit, dan issue."
)
st.warning(
    "Transparansi: dataset ini merupakan data simulasi buatan kelompok sebanyak "
    "120 tim dan 85 kolom yang mengikuti skema dataset UCI Software Engineering "
    "Teamwork Assessment. Data ini bukan data observasi mahasiswa nyata. Hasil "
    "prediksi hanya informasi pendukung, bukan penentu nilai akhir."
)

try:
    df = load_data(DATA_FILE)
    with st.spinner("Menyiapkan dan mengevaluasi model Random Forest. Mohon tunggu..."):
        model, metrics, best_params, X_test, y_test, y_pred = train_model(df)
except Exception as exc:
    st.error(f"Aplikasi belum dapat dijalankan: {exc}")
    st.stop()

st.subheader("Ringkasan Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah tim", f"{len(df)}")
c2.metric("Jumlah kolom dataset", f"{df.shape[1]}")
c3.metric("Fitur model", f"{len(FEATURES)}")

st.subheader("Evaluasi Model Random Forest")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
m2.metric("Precision weighted", f"{metrics['precision']:.2%}")
m3.metric("F1-score weighted", f"{metrics['f1']:.2%}")
m4.metric("Recall kelas F", f"{metrics['recall_f']:.2%}")
st.caption(f"Parameter terbaik GridSearchCV: {best_params}")

st.subheader("Coba Prediksi Aktivitas Tim")
st.write("Masukkan aktivitas tim pada panel di bawah, lalu tekan tombol prediksi.")
with st.form("prediction_form"):
    left, right = st.columns(2)
    values = {}
    for index, feature in enumerate(FEATURES):
        column = left if index < 4 else right
        median_value = float(df[feature].median())
        if feature in ("commitCount", "issueCount"):
            values[feature] = column.number_input(
                LABELS[feature],
                min_value=0,
                value=max(0, int(round(median_value))),
                step=1,
            )
        else:
            values[feature] = column.number_input(
                LABELS[feature],
                min_value=0.0,
                value=max(0.0, round(median_value, 1)),
                step=0.5,
            )
    submitted = st.form_submit_button("🔮 Prediksi kategori tim", use_container_width=True)

if submitted:
    sample = pd.DataFrame([values], columns=FEATURES)
    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]
    class_probabilities = dict(zip(model.classes_, probabilities))
    result1, result2, result3 = st.columns(3)
    if prediction == "F":
        result1.error("Prediksi SE Process grade: F")
    else:
        result1.success("Prediksi SE Process grade: A")
    result2.metric("Probabilitas A", f"{class_probabilities.get('A', 0):.1%}")
    result3.metric("Probabilitas F", f"{class_probabilities.get('F', 0):.1%}")
    if prediction == "F":
        st.info(
            "Kategori F merupakan sinyal untuk meninjau kebutuhan pendampingan tim. "
            "Lakukan pemeriksaan lebih lanjut; prediksi bukan keputusan penilaian final."
        )
    else:
        st.info("Prediksi kategori A. Tetap lakukan evaluasi proses kerja tim secara menyeluruh.")

st.subheader("Visualisasi Data dan Model")
chart1, chart2 = st.columns(2)
with chart1:
    st.markdown("**Distribusi SE Process grade**")
    distribution = df[TARGET].value_counts().reindex(["A", "F"]).fillna(0)
    st.bar_chart(distribution)
with chart2:
    st.markdown("**Fitur paling berpengaruh**")
    forest = model.named_steps["model"]
    importance = pd.Series(
        forest.feature_importances_, index=[LABELS[f] for f in FEATURES]
    ).sort_values()
    st.bar_chart(importance)

chart3, chart4 = st.columns(2)
with chart3:
    st.markdown("**Jumlah commit dibanding jam coding**")
    st.scatter_chart(
        df,
        x="codingDeliverablesHoursTotal",
        y="commitCount",
        color=TARGET,
    )
with chart4:
    st.markdown("**Confusion matrix — data uji**")
    matrix = confusion_matrix(y_test, y_pred, labels=["A", "F"])
    st.dataframe(
        pd.DataFrame(
            matrix,
            index=["Aktual A", "Aktual F"],
            columns=["Prediksi A", "Prediksi F"],
        ),
        use_container_width=True,
    )

with st.expander("Lihat 5 baris pertama dataset"):
    st.dataframe(df.head(), use_container_width=True)
with st.expander("Lihat data fitur yang digunakan model"):
    st.dataframe(df[FEATURES + [TARGET]].head(20), use_container_width=True)

st.caption(
    "Catatan: dataset bersifat simulasi dan ukuran data uji terbatas. "
    "Performa model pada data ini belum menjamin hasil yang sama pada data nyata."
)

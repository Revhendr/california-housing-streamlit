from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="California Housing ML App",
    page_icon="🏠",
    layout="wide",
)

TARGET_COL = "median_house_value"
DATA_PATH = Path(__file__).parent / "housing.csv"

FEATURE_DESC = {
    "longitude": "Koordinat bujur lokasi blok perumahan (makin ke barat, makin dekat pantai).",
    "latitude": "Koordinat lintang lokasi blok perumahan (utara ke selatan California).",
    "housing_median_age": "Median usia bangunan rumah dalam satu blok (tahun).",
    "total_rooms": "Total jumlah kamar pada seluruh rumah di satu blok.",
    "total_bedrooms": "Total jumlah kamar tidur pada satu blok (memiliki nilai kosong).",
    "population": "Total jumlah penduduk yang tinggal di satu blok.",
    "households": "Total jumlah rumah tangga di satu blok.",
    "median_income": "Median pendapatan rumah tangga (dalam satuan puluhan ribu USD).",
    "median_house_value": "Target prediksi: median nilai/harga rumah (USD).",
    "ocean_proximity": "Kategori kedekatan lokasi blok terhadap laut/samudra.",
}


# ==============================================================================
# FUNGSI PEMUATAN DATA & PELATIHAN MODEL (DENGAN CACHE)
# ==============================================================================
@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error(
            f"File `{DATA_PATH.name}` tidak ditemukan di folder `{DATA_PATH.parent}`. "
            "Pastikan `housing.csv` sejajar dengan `app.py`."
        )
        st.stop()
    return pd.read_csv(DATA_PATH)


@st.cache_data
def compute_iqr_outliers(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((s < lower) | (s > upper)).sum())
        rows.append({
            "Fitur": col,
            "Q1": round(float(q1), 2),
            "Q3": round(float(q3), 2),
            "Batas Bawah": round(float(lower), 2),
            "Batas Atas": round(float(upper), 2),
            "Jumlah Outlier": cnt,
            "Persentase (%)": round(cnt / len(s) * 100, 2),
        })
    return pd.DataFrame(rows)


def calc_vif(data_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = data_df.columns.tolist()
    for c in cols:
        others = [x for x in cols if x != c]
        lr = LinearRegression().fit(data_df[others], data_df[c])
        r2_c = lr.score(data_df[others], data_df[c])
        vif_val = np.inf if r2_c >= 0.999999 else 1.0 / (1.0 - r2_c)
        rows.append({"Fitur": c, "VIF": round(float(vif_val), 2)})
    return pd.DataFrame(rows)


@st.cache_resource
def train_model(
    model_name: str,
    test_size: float,
    n_estimators: int,
    max_depth: int | None,
    _df: pd.DataFrame,
):
    num_features = [
        c for c in _df.select_dtypes(include=[np.number]).columns if c != TARGET_COL
    ]
    cat_features = _df.select_dtypes(exclude=[np.number]).columns.tolist()

    X = _df.drop(columns=[TARGET_COL])
    y = _df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_features,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_features,
        ),
    ])

    if model_name == "Random Forest Regressor":
        estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1,
        )
    elif model_name == "Decision Tree Regressor":
        estimator = DecisionTreeRegressor(
            max_depth=max_depth,
            random_state=42,
        )
    else:
        estimator = LinearRegression()

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }

    raw_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [
        n.replace("num__", "").replace("cat__", "") for n in raw_names
    ]

    return pipeline, y_test, y_pred, metrics, clean_names


@st.cache_data
def compare_all_models(test_size: float, _df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in [
        "Linear Regression",
        "Decision Tree Regressor",
        "Random Forest Regressor",
    ]:
        depth = 12 if name == "Decision Tree Regressor" else (20 if name == "Random Forest Regressor" else None)
        _, _, _, m, _ = train_model(name, test_size, 100, depth, _df)
        rows.append({
            "Model": name,
            "R2 Score": round(m["r2"], 4),
            "RMSE (USD)": round(m["rmse"], 2),
            "MAE (USD)": round(m["mae"], 2),
        })
    return pd.DataFrame(rows).sort_values("R2 Score", ascending=False)


# ==============================================================================
# LOAD DATA & SIDEBAR
# ==============================================================================
df = load_data()
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
feature_num_cols = [c for c in num_cols if c != TARGET_COL]

with st.sidebar:
    st.title("🏠 California Housing")
    st.caption("Aplikasi Web Machine Learning (Regresi Harga Rumah)")
    st.divider()
    menu = st.radio(
        "Navigasi Halaman",
        [
            "1. Overview Dataset",
            "2. EDA & Visualisasi",
            "3. 10 Masalah Kritis & PCA",
            "4. Modelling & Evaluasi",
            "5. Simulasi Prediksi Harga",
        ],
    )
    st.divider()
    st.markdown(
        "**Identitas Mahasiswa**  \n"
        "Nama: Farhan Hendriansyah  \n"
        "NIM: 241011402620  \n"
        "Kelas: 05TPLK004  \n"
        "Dataset: `housing.csv`"
    )

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("Analisis & Prediksi Harga Rumah California")
st.write(
    "Dashboard interaktif end-to-end dari **Exploratory Data Analysis (EDA)**, "
    "mitigasi **10 masalah kritis**, **reduksi dimensi PCA**, hingga **modelling "
    "regresi dan evaluasi metrik** pada dataset California Housing."
)

# ==============================================================================
# HALAMAN 1: OVERVIEW DATASET
# ==============================================================================
if menu == "1. Overview Dataset":
    st.header("Overview Dataset")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Baris", f"{len(df):,}")
    col2.metric("Jumlah Kolom", f"{df.shape[1]}")
    col3.metric("Total Missing Value", f"{int(df.isna().sum().sum()):,}")
    col4.metric("Baris Duplikat", f"{int(df.duplicated().sum()):,}")

    st.subheader("Pratinjau Data")
    n_rows = st.slider("Jumlah baris yang ditampilkan", 5, 50, 10)
    st.dataframe(df.head(n_rows))

    st.subheader("Informasi Kolom, Tipe Data & Missing Value")
    info_df = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str).values,
        "Missing Value": df.isna().sum().values,
        "Persentase Missing (%)": (df.isna().mean().values * 100).round(2),
        "Nilai Unik": df.nunique().values,
        "Deskripsi": [FEATURE_DESC.get(c, "-") for c in df.columns],
    })
    st.dataframe(info_df, hide_index=True)

    st.subheader("Statistik Deskriptif")
    st.dataframe(df.describe().T.round(2))

# ==============================================================================
# HALAMAN 2: EDA & VISUALISASI
# ==============================================================================
elif menu == "2. EDA & Visualisasi":
    st.header("Exploratory Data Analysis (EDA) & Visualisasi")

    tab_dist, tab_rel, tab_corr, tab_out = st.tabs([
        "Distribusi Fitur",
        "Hubungan & Peta Lokasi",
        "Korelasi",
        "Deteksi Outlier (IQR)",
    ])

    with tab_dist:
        c1, c2 = st.columns(2)
        with c1:
            sel_num = st.selectbox("Pilih fitur numerik", num_cols, index=num_cols.index(TARGET_COL))
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.histplot(df[sel_num].dropna(), kde=True, bins=35, color="#1f77b4", ax=ax)
            ax.set_title(f"Distribusi {sel_num} (Skewness: {df[sel_num].skew():.2f})")
            ax.set_xlabel(sel_num)
            ax.set_ylabel("Frekuensi")
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            if cat_cols:
                sel_cat = cat_cols[0]
                vc = df[sel_cat].value_counts()
                fig, ax = plt.subplots(figsize=(6.5, 4))
                sns.barplot(x=vc.index, y=vc.values, palette="viridis", hue=vc.index, legend=False, ax=ax)
                ax.set_title(f"Frekuensi Kategori {sel_cat}")
                ax.set_xlabel(sel_cat)
                ax.set_ylabel("Jumlah Data")
                ax.tick_params(axis="x", rotation=20)
                st.pyplot(fig)
                plt.close(fig)

    with tab_rel:
        c1, c2 = st.columns(2)
        with c1:
            x_feat = st.selectbox(
                "Pilih fitur sumbu X terhadap Harga Rumah",
                feature_num_cols,
                index=feature_num_cols.index("median_income") if "median_income" in feature_num_cols else 0,
            )
            sample_plot = df.sample(min(len(df), 3000), random_state=42)
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            ax.scatter(
                sample_plot[x_feat],
                sample_plot[TARGET_COL],
                alpha=0.35,
                s=15,
                color="#2e6f95",
            )
            ax.set_title(f"{x_feat} vs {TARGET_COL}")
            ax.set_xlabel(x_feat)
            ax.set_ylabel(TARGET_COL)
            ax.grid(alpha=0.25)
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            if "longitude" in df.columns and "latitude" in df.columns:
                sample_map = df.sample(min(len(df), 5000), random_state=42)
                fig, ax = plt.subplots(figsize=(6.5, 4.5))
                sc = ax.scatter(
                    sample_map["longitude"],
                    sample_map["latitude"],
                    c=sample_map[TARGET_COL],
                    cmap="coolwarm",
                    alpha=0.5,
                    s=12,
                )
                cbar = plt.colorbar(sc, ax=ax)
                cbar.set_label("Median House Value (USD)")
                ax.set_title("Sebaran Geografis Harga Rumah California")
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
                ax.grid(alpha=0.25)
                st.pyplot(fig)
                plt.close(fig)

    with tab_corr:
        corr_method = st.radio("Metode korelasi", ["pearson", "spearman"], horizontal=True)
        corr_mat = df[num_cols].corr(method=corr_method)
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title(f"Matriks Korelasi ({corr_method.capitalize()})")
        st.pyplot(fig)
        plt.close(fig)

    with tab_out:
        st.write("Deteksi outlier menggunakan batas pagar Tukey IQR (`Q1 - 1.5×IQR` dan `Q3 + 1.5×IQR`).")
        outlier_df = compute_iqr_outliers(df, num_cols)
        st.dataframe(outlier_df, hide_index=True)

        box_col = st.selectbox("Pilih fitur untuk Boxplot", num_cols, index=num_cols.index("median_income") if "median_income" in num_cols else 0)
        fig, ax = plt.subplots(figsize=(8, 3.2))
        sns.boxplot(x=df[box_col].dropna(), color="#f4a261", ax=ax)
        ax.set_title(f"Boxplot {box_col}")
        st.pyplot(fig)
        plt.close(fig)

# ==============================================================================
# HALAMAN 3: 10 MASALAH KRITIS EDA & PCA
# ==============================================================================
elif menu == "3. 10 Masalah Kritis & PCA":
    st.header("Evaluasi 10 Masalah Kritis EDA & Reduksi Dimensi PCA")

    tab_eda10, tab_pca = st.tabs(["10 Masalah Kritis EDA", "Reduksi Dimensi (PCA)"])

    with tab_eda10:
        df_enc = pd.get_dummies(df, columns=cat_cols, dtype=int)
        X_all = df_enc.drop(columns=[TARGET_COL])
        y_all = df_enc[TARGET_COL]

        # 1. Data Leakage
        with st.expander("1. Kebocoran Data (Data Leakage) Saat Preprocessing", expanded=True):
            X_bocor = StandardScaler().fit_transform(X_all.fillna(X_all.median()))
            X_trl, X_tsl, y_trl, y_tsl = train_test_split(X_bocor, y_all, test_size=0.2, random_state=42)
            r2_leak = r2_score(y_tsl, LinearRegression().fit(X_trl, y_trl).predict(X_tsl))

            X_tr, X_ts, y_tr, y_ts = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
            pipe_clean = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ])
            pipe_clean.fit(X_tr, y_tr)
            r2_clean = r2_score(y_ts, pipe_clean.predict(X_ts))
            c1, c2 = st.columns(2)
            c1.metric("Sebelum / Bocor (R²)", f"{r2_leak:.4f}")
            c2.metric("Sesudah / Pipeline (R²)", f"{r2_clean:.4f}")
            st.caption("Mitigasi: bungkus imputer dan scaler dalam `Pipeline` agar `fit` hanya berjalan pada data latih.")

        # 2. Skewness
        with st.expander("2. Penskalaan Fitur pada Data Menceng Ekstrem (population)"):
            pop_clean = df["population"].dropna()
            pop_std = StandardScaler().fit_transform(pop_clean.to_frame()).flatten()
            pop_log = np.log1p(pop_clean)
            _ = RobustScaler().fit_transform(pop_log.to_frame())
            c1, c2 = st.columns(2)
            c1.metric("Skewness StandardScaler", f"{pd.Series(pop_std).skew():.3f}")
            c2.metric("Skewness Log1p Transform", f"{pop_log.skew():.3f}")
            st.caption("Mitigasi: `StandardScaler` tidak mengubah kemencengan; gunakan `np.log1p` dan `RobustScaler`.")

        # 3. Listwise Deletion
        with st.expander("3. Penghapusan Baris Kosong Membabi Buta (dropna)"):
            df_drop = df.dropna()
            diff_mean = df_drop[TARGET_COL].mean() - df[TARGET_COL].mean()
            c1, c2, c3 = st.columns(3)
            c1.metric("Baris Asli", f"{len(df):,}")
            c2.metric("Setelah dropna()", f"{len(df_drop):,}")
            c3.metric("Pergeseran Mean Harga", f"${diff_mean:+,.2f}")
            st.caption("Mitigasi: gunakan imputasi (`SimpleImputer`/`KNNImputer`) agar 100% sampel tetap terjaga.")

        # 4. Multikolinearitas
        with st.expander("4. Multikolinearitas Tinggi Antarfitur Prediktor (VIF)"):
            vif_cols = ["total_rooms", "total_bedrooms", "population", "households", "median_income"]
            vif_data = df[vif_cols].dropna()
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Sebelum (semua fitur):**")
                st.dataframe(calc_vif(vif_data), hide_index=True)
            with c2:
                st.write("**Sesudah (buang fitur redundan `total_bedrooms` & `households`):**")
                st.dataframe(calc_vif(vif_data[["total_rooms", "population", "median_income"]]), hide_index=True)

        # 5. Imbalance Class
        with st.expander("5. Paradoks Akurasi pada Ketidakseimbangan Kelas"):
            y_cls = (df[TARGET_COL] > 400000).astype(int)
            X_cls = df[["median_income", "total_rooms", "housing_median_age"]].fillna(0)
            pred_dummy = np.zeros(len(y_cls))
            acc_dummy = accuracy_score(y_cls, pred_dummy)
            f1_dummy = f1_score(y_cls, pred_dummy, average="macro", zero_division=0)
            c1, c2 = st.columns(2)
            c1.metric("Dummy (Akurasi / F1 Macro)", f"{acc_dummy*100:.1f}% / {f1_dummy:.3f}")
            if y_cls.nunique() > 1:
                clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_cls, y_cls)
                pred_bal = clf.predict(X_cls)
                f1_bal = f1_score(y_cls, pred_bal, average="macro", zero_division=0)
                c2.metric("Balanced LogReg (F1 Macro)", f"{f1_bal:.3f}")
            st.caption("Target uji: rumah sangat mahal (`median_house_value > $400,000`).")

        # 6. Pearson vs Spearman vs Mutual Info
        with st.expander("6. Bias Asumsi Linearitas (Pearson vs Spearman vs Mutual Info)"):
            sample_mi = df[["housing_median_age", "total_rooms", "population", "median_income", TARGET_COL]].copy()
            if len(sample_mi) > 5000:
                sample_mi = sample_mi.sample(5000, random_state=42)
            X_mi = sample_mi.drop(columns=[TARGET_COL]).fillna(sample_mi.median(numeric_only=True))
            y_mi = sample_mi[TARGET_COL]
            comp = pd.DataFrame({
                "Pearson (|r|)": X_mi.corrwith(y_mi, method="pearson").abs(),
                "Spearman (|rho|)": X_mi.corrwith(y_mi, method="spearman").abs(),
                "Mutual Info": mutual_info_regression(X_mi, y_mi, random_state=42),
            }).round(4)
            st.dataframe(comp)

        # 7. High Cardinality ID
        with st.expander("7. Fitur Identitas Unik (ID) Disangka Prediktor Kuat"):
            df_id = df[["median_income", "housing_median_age", TARGET_COL]].dropna().copy()
            df_id["house_id_num"] = np.arange(len(df_id))
            dt_w = DecisionTreeRegressor(random_state=42).fit(
                df_id[["house_id_num", "median_income", "housing_median_age"]], df_id[TARGET_COL]
            )
            dt_wo = DecisionTreeRegressor(random_state=42).fit(
                df_id[["median_income", "housing_median_age"]], df_id[TARGET_COL]
            )
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Tercemar kolom ID:**")
                st.dataframe(
                    pd.DataFrame({
                        "Fitur": ["house_id_num", "median_income", "housing_median_age"],
                        "Importance": dt_w.feature_importances_.round(4),
                    }),
                    hide_index=True,
                )
            with c2:
                st.write("**Setelah kolom ID dihapus:**")
                st.dataframe(
                    pd.DataFrame({
                        "Fitur": ["median_income", "housing_median_age"],
                        "Importance": dt_wo.feature_importances_.round(4),
                    }),
                    hide_index=True,
                )

        # 8. Masking Effect
        with st.expander("8. Masking Effect pada Z-Score Klasik"):
            inc = df["median_income"].dropna().reset_index(drop=True)
            inc_masked = pd.concat([inc, pd.Series([1000.0])], ignore_index=True)
            z_classic = np.abs((inc_masked - inc_masked.mean()) / inc_masked.std(ddof=0))
            med = inc_masked.median()
            mad = np.median(np.abs(inc_masked - med))
            mod_z = 0.6745 * np.abs(inc_masked - med) / mad if mad > 0 else np.zeros(len(inc_masked))
            c1, c2 = st.columns(2)
            c1.metric("Z-Score Klasik (|Z| > 3)", f"{int((z_classic > 3).sum())} outlier")
            c2.metric("Modified Z-Score (|M| > 3.5)", f"{int((mod_z > 3.5).sum())} outlier")
            st.caption("Simulasi: ditambah 1 nilai ekstrem buatan `median_income = 1000.0`.")

        # 9. Multimodalitas / Subpopulasi
        with st.expander("9. Pengabaian Subpopulasi Tersembunyi (ocean_proximity)"):
            st.metric("Mean Global Harga Rumah", f"${df[TARGET_COL].mean():,.2f}")
            subpop = (
                df.groupby("ocean_proximity")[TARGET_COL]
                .agg(Jumlah="count", Mean="mean", Median="median")
                .sort_values("Mean", ascending=False)
                .round(2)
            )
            st.dataframe(subpop)

        # 10. Outlier Valid
        with st.expander("10. Menghapus Outlier Valid (True Positive Signal)"):
            q1_i, q3_i = df["median_income"].quantile(0.25), df["median_income"].quantile(0.75)
            upper_i = q3_i + 1.5 * (q3_i - q1_i)
            mask_out = df["median_income"] > upper_i
            prop_out = (df.loc[mask_out, TARGET_COL] > 400000).mean() * 100 if mask_out.any() else 0.0
            prop_all = (df[TARGET_COL] > 400000).mean() * 100
            c1, c2, c3 = st.columns(3)
            c1.metric("Jumlah Outlier Pendapatan", f"{int(mask_out.sum()):,}")
            c2.metric("Rumah >$400k di Kelompok Outlier", f"{prop_out:.1f}%")
            c3.metric("Rumah >$400k di Populasi Umum", f"{prop_all:.1f}%")
            st.caption("Mitigasi: jangan hapus outlier valid ini; gunakan transformasi non-linear (Log/Yeo-Johnson).")

    with tab_pca:
        st.subheader("Analisis Principal Component Analysis (PCA)")
        var_threshold = st.slider(
            "Target minimal varians (informasi) yang dipertahankan",
            min_value=0.70,
            max_value=0.99,
            value=0.90,
            step=0.01,
        )

        df_enc = pd.get_dummies(df, columns=cat_cols, dtype=int)
        X_pca_raw = df_enc.drop(columns=[TARGET_COL])
        X_pca_clean = X_pca_raw.fillna(X_pca_raw.median())
        X_pca_scaled = StandardScaler().fit_transform(X_pca_clean)

        pca_sel = PCA(n_components=var_threshold, random_state=42).fit(X_pca_scaled)
        pca_full = PCA(random_state=42).fit(X_pca_scaled)

        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Fitur Asli", f"{X_pca_clean.shape[1]}")
        c2.metric("Komponen Utama Terpilih", f"{pca_sel.n_components_}")
        c3.metric("Varians Dipertahankan", f"{pca_sel.explained_variance_ratio_.sum() * 100:.2f}%")

        fig, ax = plt.subplots(figsize=(8, 4.2))
        cum_var = np.cumsum(pca_full.explained_variance_ratio_)
        x_axis = range(1, len(cum_var) + 1)
        ax.plot(x_axis, cum_var, marker="o", linestyle="--", color="#1f77b4", label="Varians Kumulatif")
        ax.axhline(y=var_threshold, color="#d62728", linestyle="-", label=f"Batas {int(var_threshold*100)}%")
        ax.set_title("Scree Plot PCA: Kumulatif Varians yang Dipertahankan")
        ax.set_xlabel("Jumlah Komponen Utama")
        ax.set_ylabel("Kumulatif Varians")
        ax.set_xticks(list(x_axis))
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        ev_df = pd.DataFrame({
            "Komponen": [f"PC{i+1}" for i in range(pca_sel.n_components_)],
            "Varians (%)": (pca_sel.explained_variance_ratio_ * 100).round(2),
            "Kumulatif (%)": (np.cumsum(pca_sel.explained_variance_ratio_) * 100).round(2),
        })
        st.dataframe(ev_df, hide_index=True)

# ==============================================================================
# HALAMAN 4: MODELLING & EVALUASI
# ==============================================================================
elif menu == "4. Modelling & Evaluasi":
    st.header("Modelling & Metrik Evaluasi Regresi")

    c_cfg1, c_cfg2, c_cfg3 = st.columns(3)
    with c_cfg1:
        selected_model = st.selectbox(
            "Pilih Algoritma",
            ["Random Forest Regressor", "Decision Tree Regressor", "Linear Regression"],
        )
    with c_cfg2:
        test_pct = st.slider("Proporsi Data Uji (%)", 10, 40, 20, step=5)
    with c_cfg3:
        if selected_model == "Random Forest Regressor":
            n_est = st.slider("Jumlah Pohon (n_estimators)", 20, 150, 100, step=10)
            max_depth = st.slider("Kedalaman Maksimal (max_depth)", 5, 30, 20)
        elif selected_model == "Decision Tree Regressor":
            n_est = 100
            max_depth = st.slider("Kedalaman Maksimal (max_depth)", 2, 30, 12)
        else:
            n_est = 100
            max_depth = None

    with st.spinner("Melatih model di dalam Pipeline (bebas data leakage)..."):
        pipeline, y_test, y_pred, metrics, feat_names = train_model(
            selected_model, test_pct / 100.0, n_est, max_depth, df
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score (Koef. Determinasi)", f"{metrics['r2']:.4f}")
    m2.metric("RMSE (Root Mean Squared Error)", f"${metrics['rmse']:,.2f}")
    m3.metric("MAE (Mean Absolute Error)", f"${metrics['mae']:,.2f}")

    c_plot1, c_plot2 = st.columns(2)
    with c_plot1:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.scatter(y_test, y_pred, alpha=0.35, s=14, color="#1f77b4")
        min_v = min(float(y_test.min()), float(y_pred.min()))
        max_v = max(float(y_test.max()), float(y_pred.max()))
        ax.plot([min_v, max_v], [min_v, max_v], "r--", lw=2, label="Prediksi Sempurna")
        ax.set_title(f"Harga Aktual vs Prediksi ({selected_model})")
        ax.set_xlabel("Harga Aktual (USD)")
        ax.set_ylabel("Harga Prediksi (USD)")
        ax.legend()
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    with c_plot2:
        residuals = y_test - y_pred
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        sns.histplot(residuals, bins=35, kde=True, color="#e76f51", ax=ax)
        ax.axvline(0, color="black", linestyle="--", lw=1.5)
        ax.set_title("Distribusi Residual (Aktual - Prediksi)")
        ax.set_xlabel("Error (USD)")
        ax.set_ylabel("Frekuensi")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Tingkat Kepentingan Fitur")
    model_step = pipeline.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        imp_df = pd.DataFrame({
            "Fitur": feat_names,
            "Importance": model_step.feature_importances_,
        }).sort_values("Importance", ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(x="Importance", y="Fitur", data=imp_df, palette="Blues_r", hue="Fitur", legend=False, ax=ax)
        ax.set_title(f"Feature Importance ({selected_model})")
        st.pyplot(fig)
        plt.close(fig)
    elif hasattr(model_step, "coef_"):
        coef_df = pd.DataFrame({
            "Fitur": feat_names,
            "Koefisien": model_step.coef_,
        }).sort_values("Koefisien", key=np.abs, ascending=False)
        st.dataframe(coef_df.round(2), hide_index=True)

    st.subheader("Perbandingan Ketiga Model")
    with st.spinner("Menghitung perbandingan model..."):
        comp_df = compare_all_models(test_pct / 100.0, df)
    st.dataframe(comp_df, hide_index=True)

# ==============================================================================
# HALAMAN 5: SIMULASI PREDIKSI HARGA RUMAH
# ==============================================================================
elif menu == "5. Simulasi Prediksi Harga":
    st.header("Simulasi Prediksi Harga Rumah")
    st.write("Masukkan spesifikasi blok perumahan untuk mendapatkan estimasi harga (`median_house_value`).")

    pred_model_name = st.selectbox(
        "Model untuk prediksi",
        ["Random Forest Regressor", "Decision Tree Regressor", "Linear Regression"],
    )
    depth_default = 20 if pred_model_name == "Random Forest Regressor" else (12 if pred_model_name == "Decision Tree Regressor" else None)

    ocean_options = sorted(df["ocean_proximity"].dropna().unique().tolist())

    with st.form("form_prediksi"):
        col1, col2, col3 = st.columns(3)
        with col1:
            longitude = st.number_input("Longitude", value=float(df["longitude"].median()), format="%.2f")
            latitude = st.number_input("Latitude", value=float(df["latitude"].median()), format="%.2f")
            housing_median_age = st.number_input("Usia Median Rumah (tahun)", min_value=1.0, max_value=100.0, value=float(df["housing_median_age"].median()))
        with col2:
            total_rooms = st.number_input("Total Rooms", min_value=1.0, value=float(df["total_rooms"].median()))
            total_bedrooms = st.number_input("Total Bedrooms", min_value=1.0, value=float(df["total_bedrooms"].median()))
            population = st.number_input("Population", min_value=1.0, value=float(df["population"].median()))
        with col3:
            households = st.number_input("Households", min_value=1.0, value=float(df["households"].median()))
            median_income = st.number_input("Median Income (puluhan ribu USD)", min_value=0.1, value=float(df["median_income"].median()), format="%.2f")
            ocean_proximity = st.selectbox("Ocean Proximity", ocean_options)

        submit = st.form_submit_button("Prediksi Harga Rumah")

    if submit:
        input_df = pd.DataFrame([{
            "longitude": longitude,
            "latitude": latitude,
            "housing_median_age": housing_median_age,
            "total_rooms": total_rooms,
            "total_bedrooms": total_bedrooms,
            "population": population,
            "households": households,
            "median_income": median_income,
            "ocean_proximity": ocean_proximity,
        }])

        pipeline, _, _, metrics, _ = train_model(pred_model_name, 0.2, 100, depth_default, df)
        pred_price = float(pipeline.predict(input_df)[0])
        pred_price = max(pred_price, 0.0)

        st.success(f"Estimasi Harga Rumah (**{pred_model_name}**): **${pred_price:,.2f}**")

        if pred_price < 150000:
            kategori = "Terjangkau (Low)"
        elif pred_price < 300000:
            kategori = "Menengah (Medium)"
        else:
            kategori = "Tinggi / Premium (High)"

        c1, c2 = st.columns(2)
        c1.metric("Kategori Harga", kategori)
        c2.metric("R² Score Model Uji", f"{metrics['r2']:.4f}")
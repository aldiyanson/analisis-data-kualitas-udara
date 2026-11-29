from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Air Quality Index Dashboard", page_icon="☁️", layout="wide")

# Helper functions
def create_daerah_df(df):
    daerah_df = (
        df.groupby("kolom_station", as_index=False, observed=False)["index_AQI"]
        .mean()
        .sort_values(by="index_AQI", ascending=False)
    )
    return daerah_df

def create_Viklim_mean_df(df):
    Viklim_mean_df = df.groupby(by="kualitas_udara", observed=False).agg({
        "kolom_TEMP": "mean",
        "kolom_PRES": "mean",
        "kolom_DEWP": "mean",
        "kolom_WSPM": "mean"
    })
    urutan_kategori = [k for k in ["Baik", "Sedang", "Buruk"] if k in Viklim_mean_df.index]
    if urutan_kategori:
        Viklim_mean_df = Viklim_mean_df.loc[urutan_kategori]
    return Viklim_mean_df.T

@st.cache_data
def load_data():
    csv_path = Path(__file__).parent / "df_AQI.csv"
    df = pd.read_csv(csv_path)
    df["kolom_datetime"] = pd.to_datetime(df["kolom_datetime"])
    df.sort_values(by="kolom_datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Antisipasi jika kolom waktu turunan belum ada di CSV
    if "kolom_year" not in df.columns:
        df["kolom_year"] = df["kolom_datetime"].dt.year
    if "kolom_month" not in df.columns:
        df["kolom_month"] = df["kolom_datetime"].dt.strftime("%b")

    return df

# Menyiapkan dataset
df_AQI = load_data()

# Sidebar Filter
min_date = df_AQI["kolom_datetime"].min().date()
max_date = df_AQI["kolom_datetime"].max().date()
station_list = sorted(df_AQI["kolom_station"].unique().tolist())

with st.sidebar:
    st.header("Filter Data")
    date_range = st.date_input(
        label="Rentang Waktu",
        min_value=min_date,
        max_value=max_date,
        value=[min_date, max_date]
    )

    selected_stations = st.multiselect(
        label="Pilih Stasiun",
        options=station_list,
        default=station_list
    )

# Menangani kondisi saat user baru memilih 1 tanggal
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range[0] if isinstance(date_range, (tuple, list)) else date_range

if not selected_stations:
    selected_stations = station_list

main_df = df_AQI[
    (df_AQI["kolom_datetime"].dt.date >= start_date) &
    (df_AQI["kolom_datetime"].dt.date <= end_date) &
    (df_AQI["kolom_station"].isin(selected_stations))
]

if main_df.empty:
    st.warning("Tidak ada data untuk rentang waktu dan stasiun yang dipilih.")
    st.stop()

daerah_df = create_daerah_df(main_df)
Viklim_mean_df = create_Viklim_mean_df(main_df)
time_df = main_df.copy()

# Header Dashboard
st.header("Air Quality Index Dashboard ☁️")
st.caption(
    f"Periode Data: **{start_date}** s.d. **{end_date}** | "
    f"Total Stasiun Aktif: **{len(selected_stations)}** | "
    f"Skala `index_AQI`: Baik (1), Sedang (0), Buruk (-1)"
)

# ==========================================
# VISUALISASI 1: Best & Worst AQI by Station
# ==========================================
st.subheader("1. Best & Worst Air Quality Index (AQI) per Stasiun")

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(24, 6))

# Best Air Quality = rata-rata index_AQI paling tinggi (mendekati 1)
best_df = daerah_df.sort_values(by="index_AQI", ascending=False).head(5)
colors_best = ["#2ECC71"] + ["#D3D3D9"] * (len(best_df) - 1)

sns.barplot(
    x="index_AQI", y="kolom_station", hue="kolom_station",
    data=best_df, palette=colors_best, legend=False, ax=ax[0]
)
ax[0].set_ylabel(None)
ax[0].set_xlabel("Rata-rata index_AQI", fontsize=18)
ax[0].set_title("Best Air Quality (Highest Mean index_AQI)", loc="center", fontsize=22)
ax[0].tick_params(axis="y", labelsize=18)
ax[0].tick_params(axis="x", labelsize=16)

# Worst Air Quality = rata-rata index_AQI paling rendah (mendekati -1)
worst_df = daerah_df.sort_values(by="index_AQI", ascending=True).head(5)
colors_worst = ["#E74C3C"] + ["#D3D3D9"] * (len(worst_df) - 1)

sns.barplot(
    x="index_AQI", y="kolom_station", hue="kolom_station",
    data=worst_df, palette=colors_worst, legend=False, ax=ax[1]
)
ax[1].set_ylabel(None)
ax[1].set_xlabel("Rata-rata index_AQI", fontsize=18)
ax[1].invert_xaxis()
ax[1].yaxis.set_label_position("right")
ax[1].yaxis.tick_right()
ax[1].set_title("Worst Air Quality (Lowest Mean index_AQI)", loc="center", fontsize=22)
ax[1].tick_params(axis="y", labelsize=18)
ax[1].tick_params(axis="x", labelsize=16)

plt.tight_layout()
st.pyplot(fig)

# ==========================================
# VISUALISASI 2: Average Variabel Iklim
# ==========================================
st.subheader("2. Rata-rata Variabel Iklim Berdasarkan Kualitas Udara")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Average TEMP (°C)", value=round(main_df["kolom_TEMP"].mean(), 2))
with col2:
    st.metric("Average PRES (hPa)", value=round(main_df["kolom_PRES"].mean(), 2))
with col3:
    st.metric("Average DEWP (°C)", value=round(main_df["kolom_DEWP"].mean(), 2))
with col4:
    st.metric("Average WSPM (m/s)", value=round(main_df["kolom_WSPM"].mean(), 2))

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(16, 5), layout="constrained")

# Panel kiri: TEMP, DEWP, WSPM
vars_left = ["kolom_TEMP", "kolom_DEWP", "kolom_WSPM"]
labels_left = ["TEMP (°C)", "DEWP (°C)", "WSPM (m/s)"]
x = np.arange(len(labels_left))
width = 0.22

for idx, attribute in enumerate(Viklim_mean_df.columns):
    vals = Viklim_mean_df.loc[vars_left, attribute].values
    rects = ax[0].bar(x + idx * width, vals, width, label=attribute)
    ax[0].bar_label(rects, fmt="%.1f", padding=3, fontsize=8, rotation=30)

ax[0].set_ylabel("Rata-rata")
ax[0].set_title("Pengaruh TEMP, DEWP, & WSPM terhadap Kualitas Udara")
ax[0].set_xticks(x + width * (len(Viklim_mean_df.columns) - 1) / 2, labels_left)
ax[0].legend(loc="upper right", ncols=2, fontsize=8)
ax[0].margins(y=0.2)

# Panel kanan: PRES (skala ~1000 hPa dipisah agar tidak terpotong)
pres_vals = Viklim_mean_df.loc["kolom_PRES"]
bars_pres = ax[1].bar(pres_vals.index, pres_vals.values, color="#3498DB", width=0.5)
ax[1].bar_label(bars_pres, fmt="%.1f", padding=3, fontsize=9)
ax[1].set_ylabel("Tekanan Udara (hPa)")
ax[1].set_title("Rata-rata PRES (Tekanan Udara) per Kategori Kualitas Udara")
ax[1].set_ylim(pres_vals.min() - 10, pres_vals.max() + 10)
ax[1].tick_params(axis="x", rotation=20)

st.pyplot(fig)

# ==========================================
# VISUALISASI 3: Pola Tahunan & Bulanan
# ==========================================
st.subheader("3. Pola Perubahan Tahunan dan Bulanan Rata-rata index_AQI")

urutan_bulan = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

year_mean = time_df.groupby(by="kolom_year", observed=False)["index_AQI"].mean()
month_mean = time_df.groupby(by="kolom_month", observed=False)["index_AQI"].mean()
bulan_tersedia = [b for b in urutan_bulan if b in month_mean.index]
if bulan_tersedia:
    month_mean = month_mean.reindex(bulan_tersedia)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Best Year (Highest index_AQI)", value=str(year_mean.idxmax()))
with col2:
    st.metric("Worst Year (Lowest index_AQI)", value=str(year_mean.idxmin()))
with col3:
    st.metric("Best Month (Highest index_AQI)", value=str(month_mean.idxmax()))
with col4:
    st.metric("Worst Month (Lowest index_AQI)", value=str(month_mean.idxmin()))

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(20, 6))

sns.barplot(
    x=year_mean.index, y=year_mean.values,
    hue=year_mean.index, palette="winter", legend=False, ax=ax[0]
)
ax[0].set_title("RATA-RATA INDEX AQI PER TAHUN", fontsize=14, fontweight="bold")
ax[0].set_ylabel("Rata-rata index_AQI", fontsize=12)
ax[0].set_xlabel("Tahun", fontsize=12)

sns.barplot(
    x=month_mean.index, y=month_mean.values,
    hue=month_mean.index, palette="winter", legend=False, ax=ax[1]
)
ax[1].set_title("RATA-RATA INDEX AQI PER BULAN", fontsize=14, fontweight="bold")
ax[1].set_ylabel("Rata-rata index_AQI", fontsize=12)
ax[1].set_xlabel("Bulan", fontsize=12)

plt.tight_layout()
st.pyplot(fig)

# ==========================================
# RINGKASAN INSIGHT
# ==========================================
with st.expander("Lihat Ringkasan Insight"):
    st.markdown(
        """
- **Perbandingan Antar Stasiun:** Stasiun dengan rata-rata `index_AQI` **tertinggi** seperti **Dingling** (0.76) menunjukkan kualitas udara paling bersih, sedangkan stasiun dengan rata-rata `index_AQI` **terendah** seperti **Nongzhanguan** (0.56) memerlukan prioritas pengendalian polusi.
- **Pengaruh Variabel Iklim:** Kecepatan angin (`WSPM`) memiliki korelasi positif paling kuat terhadap `index_AQI` (0.21), menunjukkan peningkatan angin membantu menyebarkan polutan di udara dibandingkan pengaruh suhu (`TEMP`), titik embun (`DEWP`), dan tekanan udara (`PRES`).
- **Pola Temporal (Tahunan & Bulanan):** Kualitas udara berfluktuasi secara musiman—mencapai rata-rata `index_AQI` **tertinggi** pada tahun **2016** dan bulan **Agustus**, serta menurun ke titik **terendah** pada tahun **2014** dan bulan **Januari**.
        """
    )
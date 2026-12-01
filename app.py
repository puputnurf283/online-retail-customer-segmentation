import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Retail Analytics | Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = Path(__file__).parent / "data"

# =========================================================
# CUSTOM STYLE
# =========================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .stApp {
        background: #F4F7FB;
    }
    [data-testid="stSidebar"] {
        background: #17243B;
        border-right: 1px solid #263650;
    }
    [data-testid="stSidebar"] * {
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 8px 10px;
        border-radius: 8px;
    }
    .brand {
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: .08em;
        color: #FFFFFF;
        margin-bottom: 2px;
    }
    .sidebar-caption {
        color: #B8C4D6;
        font-size: .78rem;
        margin-bottom: 24px;
    }
    .page-kicker {
        color: #2457D6;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-size: .72rem;
        font-weight: 800;
        margin-bottom: 6px;
    }
    .page-title {
        color: #17243B;
        font-size: 2rem;
        line-height: 1.2;
        font-weight: 800;
        margin: 0;
    }
    .page-subtitle {
        color: #64748B;
        font-size: .94rem;
        margin-top: 8px;
        margin-bottom: 24px;
    }
    .section-title {
        color: #17243B;
        font-weight: 750;
        font-size: 1.12rem;
        margin: 8px 0 4px 0;
    }
    .section-help {
        color: #64748B;
        font-size: .83rem;
        margin-bottom: 12px;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 17px 18px;
        min-height: 112px;
        box-shadow: 0 3px 12px rgba(23,36,59,.035);
    }
    .metric-label {
        color: #64748B;
        font-size: .78rem;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .metric-value {
        color: #17243B;
        font-size: 1.7rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .metric-note {
        color: #94A3B8;
        font-size: .72rem;
        margin-top: 7px;
    }
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 3px 12px rgba(23,36,59,.035);
    }
    .info-card h4 {
        color: #17243B;
        margin: 0 0 8px 0;
        font-size: 1rem;
    }
    .info-card p {
        color: #64748B;
        margin: 0;
        font-size: .86rem;
        line-height: 1.65;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #E5EAF2;
        border-radius: 10px;
        overflow: hidden;
    }
    .stPlotlyChart {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 8px 8px 0 8px;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 14px 16px;
    }
    .small-note {
        color: #64748B;
        font-size: .78rem;
    }
    hr {
        border-color: #E5EAF2;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# DATA
# =========================================================
@st.cache_data
def load_data():
    required_files = [
        "df_raw.csv",
        "df_clean.csv",
        "rfm_cluster.csv",
        "clustering_metrics.csv",
        "elbow_metrics.csv"
    ]
    missing_files = [name for name in required_files if not (DATA_DIR / name).exists()]
    if missing_files:
        raise FileNotFoundError(
            "File berikut belum ditemukan di folder data/: " + ", ".join(missing_files)
        )

    raw = pd.read_csv(DATA_DIR / "df_raw.csv")
    clean = pd.read_csv(DATA_DIR / "df_clean.csv")
    rfm = pd.read_csv(DATA_DIR / "rfm_cluster.csv")
    metrics = pd.read_csv(DATA_DIR / "clustering_metrics.csv")
    elbow = pd.read_csv(DATA_DIR / "elbow_metrics.csv")

    # Kolom numerik yang diperlukan untuk visualisasi
    for col in ["Quantity", "UnitPrice"]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    for col in ["Recency", "Frequency", "Monetary", "Cluster"]:
        if col in rfm.columns:
            rfm[col] = pd.to_numeric(rfm[col], errors="coerce")

    for col in ["K", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz"]:
        if col in metrics.columns:
            metrics[col] = pd.to_numeric(metrics[col], errors="coerce")
    for col in ["K", "Inertia"]:
        if col in elbow.columns:
            elbow[col] = pd.to_numeric(elbow[col], errors="coerce")
    return raw, clean, rfm, metrics, elbow


try:
    df_raw, df_clean, rfm, metrics, elbow = load_data()
except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.info("Pastikan seluruh file CSV berada di dalam folder data yang sejajar dengan app.py.")
    st.stop()

required_rfm = {"CustomerID", "Recency", "Frequency", "Monetary", "Cluster"}
missing_rfm = required_rfm - set(rfm.columns)
if missing_rfm:
    st.error("Kolom pada rfm_cluster.csv belum lengkap: " + ", ".join(sorted(missing_rfm)))
    st.stop()

required_metrics = {"K", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz"}
missing_metrics = required_metrics - set(metrics.columns)
if missing_metrics:
    st.error("Kolom pada clustering_metrics.csv belum lengkap: " + ", ".join(sorted(missing_metrics)))
    st.stop()

required_elbow = {"K", "Inertia"}
missing_elbow = required_elbow - set(elbow.columns)

if missing_elbow:
    st.error(
        "Kolom pada elbow_metrics.csv belum lengkap: "
        + ", ".join(sorted(missing_elbow))
    )
    st.stop()

# =========================================================
# HELPERS
# =========================================================
NAVY = "#17243B"
BLUE = "#2457D6"
LIGHT_BLUE = "#DBEAFE"
ORANGE = "#F97316"
MUTED = "#64748B"
GRID = "#E8EDF5"
CLUSTER_COLORS = {0: BLUE, 1: ORANGE}

def page_header(kicker, title, subtitle):
    st.markdown(
        f'<div class="page-kicker">{kicker}</div>'
        f'<h1 class="page-title">{title}</h1>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )

def section_header(title, help_text=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if help_text:
        st.markdown(f'<div class="section-help">{help_text}</div>', unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True
    )

def style_fig(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=NAVY, size=12),
        title_font=dict(size=15, color=NAVY),
        title_x=0.02,
        title_xanchor="left",
        margin=dict(l=18, r=18, t=55, b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zerolinecolor=GRID)
    return fig

def format_cluster_profile(data):
    profile = (
        data.groupby("Cluster")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .reset_index()
        .sort_values("Cluster")
    )
    return profile

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown('<div class="brand">RETAIL ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">Customer Segmentation Dashboard<br>United Kingdom · Online Retail</div>', unsafe_allow_html=True)
    st.markdown("---")
    menu = st.radio(
        "MENU UTAMA",
        [
            "Dashboard Overview",
            "Exploratory Data Analysis",
            "RFM Analysis",
            "Modeling & Evaluation",
            "Clustering Results"
        ],
        label_visibility="visible"
    )
    st.markdown("---")
    st.caption("FINAL PROJECT · DATA MINING")

# =========================================================
# DASHBOARD OVERVIEW
# =========================================================
if menu == "Dashboard Overview":
    page_header(
        "ONLINE RETAIL · CUSTOMER ANALYTICS",
        "Customer Segmentation",
        "Analisis segmentasi pelanggan menggunakan pendekatan RFM dan algoritma K-Means."
    )

    total_customers = rfm["CustomerID"].nunique()
    total_clusters = rfm["Cluster"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("TOTAL TRANSAKSI AWAL", f"{len(df_raw):,}", "Sebelum data preparation")
    with c2:
        metric_card("DATA SETELAH CLEANING", f"{len(df_clean):,}", "Transaksi setelah pembersihan")
    with c3:
        metric_card("PELANGGAN DIANALISIS", f"{total_customers:,}", "Pelanggan unik dari UK")
    with c4:
        metric_card("JUMLAH CLUSTER", f"{total_clusters}", "Hasil segmentasi K-Means")

    st.write("")
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        section_header("Ringkasan Penelitian", "Gambaran singkat data dan pendekatan analisis.")
        st.markdown("""
        <div class="info-card">
            <h4>Fokus Analisis</h4>
            <p>Analisis dilakukan pada data transaksi pelanggan di United Kingdom (UK).
            Karakteristik pelanggan dibentuk menggunakan Recency, Frequency, dan Monetary (RFM),
            kemudian dikelompokkan menggunakan algoritma K-Means.</p>
        </div>
        """, unsafe_allow_html=True)
    with right:
        section_header("Model Terpilih", "Ringkasan metrik evaluasi untuk K terbaik.")
        best_row = metrics.loc[metrics["K"] == 2].iloc[0]
        st.markdown(
            f"""<div class="info-card">
                <h4>K-Means · K = 2</h4>
                <p>Silhouette Score: <b>{best_row['Silhouette']:.4f}</b><br>
                Davies-Bouldin Index: <b>{best_row['Davies-Bouldin']:.4f}</b><br>
                Calinski-Harabasz Index: <b>{best_row['Calinski-Harabasz']:,.2f}</b></p>
            </div>""",
            unsafe_allow_html=True
        )

    st.write("")
    section_header("Komposisi Pelanggan", "Jumlah pelanggan yang termasuk ke dalam masing-masing cluster.")
    counts = rfm["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah Pelanggan")
    fig = px.bar(
        counts, x="Cluster", y="Jumlah Pelanggan", color="Cluster",
        color_discrete_map=CLUSTER_COLORS, text="Jumlah Pelanggan",
        title="Jumlah Pelanggan pada Setiap Cluster"
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="Cluster", yaxis_title="Jumlah Pelanggan")
    st.plotly_chart(style_fig(fig, 310), use_container_width=True)

# =========================================================
# EDA
# =========================================================
elif menu == "Exploratory Data Analysis":
    page_header(
        "CRISP-DM · DATA UNDERSTANDING",
        "Exploratory Data Analysis",
        "Eksplorasi struktur, kualitas, dan karakteristik awal dataset sebelum proses pembersihan."
    )

    a, b, c = st.columns(3)
    with a:
        metric_card("JUMLAH TRANSAKSI", f"{len(df_raw):,}", "Data mentah")
    with b:
        metric_card("JUMLAH ATRIBUT", f"{len(df_raw.columns)}", "Kolom pada dataset")
    with c:
        metric_card("NEGARA", f"{df_raw['Country'].nunique():,}" if "Country" in df_raw.columns else "-", "Negara pada dataset")

    st.write("")
    section_header("Kualitas Data", "Jumlah nilai kosong pada setiap atribut dalam dataset mentah.")
    missing = df_raw.isna().sum().rename_axis("Atribut").reset_index(name="Jumlah Missing")
    missing["Persentase"] = missing["Jumlah Missing"] / len(df_raw) * 100
    fig = px.bar(
        missing.sort_values("Jumlah Missing", ascending=False),
        x="Atribut", y="Jumlah Missing", text="Jumlah Missing",
        title="Jumlah Missing Values per Atribut",
        color="Jumlah Missing", color_continuous_scale=["#DBEAFE", BLUE],
        hover_data={"Persentase": ":.2f"}
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Jumlah nilai kosong")
    st.plotly_chart(style_fig(fig, 350), use_container_width=True)
    st.dataframe(
        missing.style.format({"Jumlah Missing": "{:,.0f}", "Persentase": "{:.2f}%"}),
        use_container_width=True, hide_index=True
    )

    st.write("")
    section_header("Statistik Deskriptif", "Ringkasan statistik untuk atribut numerik Quantity dan UnitPrice.")
    desc = df_raw[["Quantity", "UnitPrice"]].describe().T
    st.dataframe(desc.style.format("{:,.2f}"), use_container_width=True)

    st.write("")
    section_header("Distribusi Atribut Numerik", "Histogram menampilkan persebaran nilai pada data mentah.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df_raw, x="Quantity", nbins=50, title="Distribusi Quantity",
                          color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Quantity", yaxis_title="Jumlah transaksi")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.histogram(df_raw, x="UnitPrice", nbins=50, title="Distribusi UnitPrice",
                          color_discrete_sequence=[ORANGE])
        fig.update_layout(xaxis_title="UnitPrice (GBP)", yaxis_title="Jumlah transaksi")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    st.write("")
    section_header("Deteksi Nilai Ekstrem", "Boxplot untuk melihat sebaran dan nilai ekstrem pada Quantity dan UnitPrice.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(df_raw, y="Quantity", title="Boxplot Quantity", color_discrete_sequence=[BLUE])
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.box(df_raw, y="UnitPrice", title="Boxplot UnitPrice", color_discrete_sequence=[ORANGE])
        st.plotly_chart(style_fig(fig), use_container_width=True)

# =========================================================
# RFM ANALYSIS
# =========================================================
elif menu == "RFM Analysis":
    page_header(
        "CRISP-DM · DATA PREPARATION",
        "RFM Analysis",
        "Pembentukan karakteristik pelanggan berdasarkan Recency, Frequency, dan Monetary."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("AVERAGE RECENCY", f"{rfm['Recency'].mean():.2f}", "Hari sejak transaksi terakhir")
    with c2:
        metric_card("AVERAGE FREQUENCY", f"{rfm['Frequency'].mean():.2f}", "Jumlah transaksi per pelanggan")
    with c3:
        metric_card("AVERAGE MONETARY", f"£{rfm['Monetary'].mean():,.2f}", "Total nilai belanja per pelanggan")

    st.write("")
    section_header("Distribusi Variabel RFM", "Histogram menunjukkan pola persebaran nilai RFM sebelum transformasi logaritma.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(rfm, x="Recency", nbins=30, title="Distribusi Recency",
                           color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Recency (hari)", yaxis_title="Jumlah pelanggan")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.histogram(rfm, x="Frequency", nbins=30, title="Distribusi Frequency",
                           color_discrete_sequence=[ORANGE])
        fig.update_layout(xaxis_title="Frequency (transaksi)", yaxis_title="Jumlah pelanggan")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    fig = px.histogram(rfm, x="Monetary", nbins=30, title="Distribusi Monetary",
                       color_discrete_sequence=[BLUE])
    fig.update_layout(xaxis_title="Monetary (GBP)", yaxis_title="Jumlah pelanggan")
    st.plotly_chart(style_fig(fig), use_container_width=True)

    st.write("")
    section_header("Statistik Deskriptif RFM", "Ringkasan nilai RFM seluruh pelanggan yang dianalisis.")
    st.dataframe(rfm[["Recency", "Frequency", "Monetary"]].describe().T.style.format("{:,.2f}"),
                 use_container_width=True)

    section_header("Data RFM Pelanggan")
    st.dataframe(rfm.head(20), use_container_width=True, hide_index=True)

# =========================================================
# MODELING & EVALUATION
# =========================================================
elif menu == "Modeling & Evaluation":
    page_header(
        "CRISP-DM · MODELING & EVALUATION",
        "Model Evaluation",
        "Perbandingan kualitas hasil clustering K-Means untuk beberapa nilai K."
    )

    best_sil = metrics.loc[metrics["Silhouette"].idxmax()]
    best_db = metrics.loc[metrics["Davies-Bouldin"].idxmin()]
    best_ch = metrics.loc[metrics["Calinski-Harabasz"].idxmax()]

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("BEST SILHOUETTE", f"{best_sil['Silhouette']:.4f}", f"K = {int(best_sil['K'])} · semakin tinggi semakin baik")
    with c2:
        metric_card("LOWEST DAVIES-BOULDIN", f"{best_db['Davies-Bouldin']:.4f}", f"K = {int(best_db['K'])} · semakin rendah semakin baik")
    with c3:
        metric_card("BEST CALINSKI-HARABASZ", f"{best_ch['Calinski-Harabasz']:,.2f}", f"K = {int(best_ch['K'])} · semakin tinggi semakin baik")

    st.write("")

    section_header(
        "Elbow Method",
        "Perubahan nilai inertia berdasarkan jumlah cluster yang diuji."
    )

    fig = px.line(
        elbow.sort_values("K"),
        x="K",
        y="Inertia",
        markers=True,
        title="Elbow Method (Inertia)",
        color_discrete_sequence=[BLUE]
    )

    fig.update_layout(
        xaxis_title="Jumlah Cluster (K)",
        yaxis_title="Inertia"
    )

    st.plotly_chart(
        style_fig(fig),
        use_container_width=True
    )

    st.caption(
        "Grafik Elbow Method digunakan sebagai visualisasi pendukung "
        "dalam menentukan jumlah cluster. Pemilihan K = 2 juga "
        "mempertimbangkan hasil Silhouette Score, Davies-Bouldin Index, "
        "dan Calinski-Harabasz Index."
    )

    st.write("")
    section_header("Perbandingan Metrik Evaluasi", "Setiap grafik memperlihatkan perubahan nilai metrik pada K = 2 hingga K = 10.")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(metrics, x="K", y="Silhouette", markers=True,
                      title="Silhouette Score", color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Jumlah Cluster (K)", yaxis_title="Silhouette Score")
        fig.add_vline(x=2, line_dash="dash", line_color=ORANGE, annotation_text="K = 2")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.line(metrics, x="K", y="Davies-Bouldin", markers=True,
                      title="Davies-Bouldin Index", color_discrete_sequence=[ORANGE])
        fig.update_layout(xaxis_title="Jumlah Cluster (K)", yaxis_title="Davies-Bouldin Index")
        fig.add_vline(x=2, line_dash="dash", line_color=BLUE, annotation_text="K = 2")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    fig = px.line(metrics, x="K", y="Calinski-Harabasz", markers=True,
                  title="Calinski-Harabasz Index", color_discrete_sequence=[BLUE])
    fig.update_layout(xaxis_title="Jumlah Cluster (K)", yaxis_title="Calinski-Harabasz Index")
    fig.add_vline(x=2, line_dash="dash", line_color=ORANGE, annotation_text="K = 2")
    st.plotly_chart(style_fig(fig), use_container_width=True)

    st.write("")
    section_header("Tabel Hasil Evaluasi", "Nilai metrik evaluasi yang digunakan sebagai dasar pemilihan jumlah cluster.")
    st.dataframe(metrics.style.format({
        "Silhouette": "{:.6f}",
        "Davies-Bouldin": "{:.6f}",
        "Calinski-Harabasz": "{:,.2f}"
    }), use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="info-card">
        <h4>Kesimpulan Evaluasi</h4>
        <p>Berdasarkan ketiga metrik evaluasi, K = 2 memberikan hasil terbaik pada pengujian ini:
        Silhouette Score tertinggi, Davies-Bouldin Index terendah, dan Calinski-Harabasz Index tertinggi.
        Oleh karena itu, jumlah cluster yang digunakan pada hasil segmentasi akhir adalah dua cluster.</p>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# CLUSTERING RESULTS
# =========================================================
elif menu == "Clustering Results":
    page_header(
        "CRISP-DM · FINAL MODEL",
        "Customer Segmentation Results",
        "Hasil akhir pengelompokan pelanggan menggunakan algoritma K-Means dengan dua cluster."
    )

    cluster_counts = (
        rfm["Cluster"].value_counts().sort_index()
        .rename_axis("Cluster").reset_index(name="Jumlah Pelanggan")
    )
    total = len(rfm)
    cluster_counts["Persentase"] = cluster_counts["Jumlah Pelanggan"] / total * 100

    c1, c2 = st.columns([1, 1])
    with c1:
        section_header("Jumlah Pelanggan per Cluster")
        fig = px.bar(
            cluster_counts, x="Cluster", y="Jumlah Pelanggan",
            color="Cluster", color_discrete_map=CLUSTER_COLORS,
            text="Jumlah Pelanggan", title="Jumlah Pelanggan per Cluster"
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, xaxis_title="Cluster", yaxis_title="Jumlah pelanggan")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        section_header("Proporsi Cluster")
        fig = px.pie(
            cluster_counts, names="Cluster", values="Jumlah Pelanggan",
            hole=0.58, color="Cluster", color_discrete_map=CLUSTER_COLORS,
            title="Proporsi Pelanggan pada Setiap Cluster"
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    st.write("")
    section_header("Profil RFM Setiap Cluster", "Rata-rata Recency, Frequency, dan Monetary pada masing-masing kelompok pelanggan.")
    profile = format_cluster_profile(rfm)
    st.dataframe(profile.style.format({
        "Recency": "{:.2f}",
        "Frequency": "{:.2f}",
        "Monetary": "£{:,.2f}"
    }), use_container_width=True, hide_index=True)

    # Tiga metrik memiliki skala berbeda; gunakan grafik terpisah agar perbandingan tidak menyesatkan.
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(profile, x="Cluster", y="Recency", color="Cluster",
                     color_discrete_map=CLUSTER_COLORS, title="Rata-rata Recency per Cluster")
        fig.update_layout(showlegend=False, xaxis_title="Cluster", yaxis_title="Recency (hari)")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.bar(profile, x="Cluster", y="Frequency", color="Cluster",
                     color_discrete_map=CLUSTER_COLORS, title="Rata-rata Frequency per Cluster")
        fig.update_layout(showlegend=False, xaxis_title="Cluster", yaxis_title="Frequency (transaksi)")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    fig = px.bar(profile, x="Cluster", y="Monetary", color="Cluster",
                 color_discrete_map=CLUSTER_COLORS, title="Rata-rata Monetary per Cluster")
    fig.update_layout(showlegend=False, xaxis_title="Cluster", yaxis_title="Monetary (GBP)")
    st.plotly_chart(style_fig(fig), use_container_width=True)

    st.write("")
    section_header("Persebaran Pelanggan", "Hubungan Recency dan Monetary dengan warna yang menunjukkan cluster.")
    fig = px.scatter(
        rfm, x="Recency", y="Monetary", color=rfm["Cluster"].astype(str),
        color_discrete_map={"0": BLUE, "1": ORANGE},
        opacity=0.62, hover_data=["CustomerID", "Frequency"],
        labels={"color": "Cluster", "Recency": "Recency (hari)", "Monetary": "Monetary (GBP)"},
        title="Persebaran Pelanggan Berdasarkan Recency dan Monetary"
    )
    st.plotly_chart(style_fig(fig, 430), use_container_width=True)

    st.write("")
    section_header("Data Pelanggan Hasil Clustering", "Gunakan pencarian cluster untuk melihat anggota kelompok tertentu.")
    cluster_options = ["Semua Cluster"] + sorted(rfm["Cluster"].dropna().unique().tolist())
    selected_cluster = st.selectbox("Pilih cluster", cluster_options)
    if selected_cluster == "Semua Cluster":
        shown = rfm
    else:
        shown = rfm[rfm["Cluster"] == selected_cluster]
    st.caption(f"Menampilkan {len(shown):,} dari {len(rfm):,} pelanggan.")
    st.dataframe(shown, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown(
    '<div class="small-note">Online Retail Customer Segmentation · RFM & K-Means · Final Project Data Mining</div>',
    unsafe_allow_html=True
)

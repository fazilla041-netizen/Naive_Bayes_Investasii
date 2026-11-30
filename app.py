
import os
import html
import pandas as pd
import streamlit as st
import plotly.express as px
import streamlit.components.v1 as components

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =====================================================
# 1. KONFIGURASI
# =====================================================
st.set_page_config(
    page_title="Investasi Cerdas",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

TRAIN_FILE = "dataset_investasi.csv"
PREDICT_FILE = "data_prediksi.csv"

FEATURES = [
    "Umur",
    "Status",
    "Penghasilan",
    "Hutang Konsumtif"
]
TARGET = "Investasi"

BURGUNDY = "#702638"
BURGUNDY_DARK = "#451522"
ROSE = "#B66F80"
DUSTY_ROSE = "#E7CFD3"
MAUVE = "#E9DFE5"
BACKGROUND = "#F2ECE9"
SURFACE = "#F8F1F0"
TABLE_BG = "#E9D8DE"
TABLE_ALT = "#F0E3E7"
TEXT = "#422A30"
MUTED = "#89767B"
BORDER = "#D5B9C1"


# =====================================================
# 2. CSS
# =====================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    font-family: 'Poppins', sans-serif !important;
}

.stApp, [data-testid="stAppViewContainer"] {
    background: #F2ECE9;
    color: #422A30;
}

.block-container {
    max-width: 1500px;
    padding: 1rem 1.7rem 1.5rem;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #451522, #702638 60%, #54202D);
    min-width: 270px;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 12px 15px 20px;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #FFF5F0;
}

.brand {
    padding: 3px 7px 15px;
    margin-bottom: 9px;
    border-bottom: 1px solid #87505B;
}

.brand-emblem {
    width: 53px;
    height: 53px;
    border-radius: 16px;
    background: linear-gradient(145deg, #F8E8DE, #D9B8BE);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 9px;
    box-shadow: 0 5px 14px #2D0C183D;
}

.brand-emblem span {
    font-size: 23px;
    font-weight: 800;
    color: #702638;
}

.brand-name {
    font-size: 21px;
    font-weight: 800;
    color: #FFF8EF;
}

.brand-sub {
    font-size: 9px;
    font-weight: 600;
    letter-spacing: 1px;
    color: #E8C9C8;
    margin-top: 5px;
}

.menu-label {
    color: #E3BFC3;
    font-size: 10px;
    letter-spacing: 1.4px;
    font-weight: 700;
    margin: 7px 8px;
}

[data-testid="stSidebar"] .stButton {
    width: 100%;
    margin: 2px 0;
}

[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    min-height: 43px;
    display: flex;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 8px 13px !important;
    border-radius: 10px;
    border: 1px solid transparent;
    background: transparent;
    color: #F8E9E6;
    font-family: 'Poppins', sans-serif;
    font-size: 13px;
    font-weight: 600;
}

[data-testid="stSidebar"] .stButton > button > div {
    width: 100%;
    display: flex;
    justify-content: flex-start !important;
}

[data-testid="stSidebar"] .stButton > button p {
    width: 100%;
    text-align: left !important;
    margin: 0;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: #854052;
    color: white;
    border-color: #A66A78;
}

.active-menu {
    display: flex;
    align-items: center;
    min-height: 43px;
    padding: 8px 13px;
    margin: 2px 0;
    border-radius: 10px;
    background: linear-gradient(105deg, #F8E8DE, #E7CFD3);
    color: #642235;
    font-size: 13px;
    font-weight: 700;
    border: 1px solid #F8E3D8;
}

.model-box {
    background: #5B2030;
    border: 1px solid #925363;
    border-radius: 12px;
    padding: 12px;
    margin-top: 17px;
}

.model-small {
    color: #E8C1C4;
    font-size: 10px;
}

.model-big {
    color: #FFF7EF;
    font-size: 17px;
    font-weight: 700;
    margin-top: 5px;
}

.model-desc, .sidebar-footer {
    color: #F0DCDD;
    font-size: 10px;
    line-height: 1.8;
    margin-top: 5px;
}

/* HEADER */
.topline {
    text-align: right;
    color: #89767B;
    font-size: 11px;
    margin-bottom: 9px;
}

.hero {
    background: linear-gradient(115deg, #451522, #702638 58%, #A64D62);
    border-radius: 17px;
    padding: 25px 27px;
    margin-bottom: 20px;
    box-shadow: 0 7px 20px #70263818;
    border: 1px solid #874052;
}

.hero h1 {
    color: #FFF8EF !important;
    font-size: 29px !important;
    font-weight: 800 !important;
    margin: 0 0 8px;
}

.hero p {
    color: #F3DFDF;
    font-size: 12px;
    line-height: 1.8;
    margin: 0;
}

/* JUDUL */
.section-title {
    color: #57202F;
    font-size: 21px;
    font-weight: 800;
    margin: 5px 0 3px;
}

.section-sub {
    color: #89767B;
    font-size: 12px;
    margin-bottom: 14px;
}

/* KARTU */
.metric {
    background: #E9DFE5;
    border: 1px solid #D8C4CE;
    border-radius: 12px;
    padding: 13px 15px;
    min-height: 94px;
}

.metric-top {
    color: #806670;
    font-size: 10px;
    font-weight: 700;
}

.metric-number {
    font-size: 27px;
    font-weight: 800;
    color: #702638;
    margin-top: 4px;
}

/* PANEL */
.panel {
    background: #F8F1F0;
    border: 1px solid #DDC9CE;
    border-radius: 12px;
    padding: 13px 14px;
    margin-bottom: 13px;
    box-shadow: 0 3px 10px #45152208;
}

.panel-title {
    display: inline-block;
    color: #702638;
    background: #E9DFE5;
    border: 1px solid #DCC9D2;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 700;
    padding: 6px 9px;
    margin-bottom: 9px;
}

.panel-note {
    color: #806F75;
    font-size: 11px;
    margin-top: 7px;
    line-height: 1.7;
}

.info-panel {
    background: linear-gradient(135deg, #E9DFE5, #E7CFD3);
    border: 1px solid #D8BFC8;
    border-radius: 12px;
    padding: 15px;
}

.info-panel h3 {
    color: #702638;
    font-size: 16px;
}

.info-panel p {
    color: #634751;
    font-size: 12px;
    line-height: 1.8;
}

/* FORM */
h1, h2, h3 {
    font-family: 'Poppins', sans-serif !important;
    color: #57202F;
}

label {
    font-size: 12px !important;
    color: #57202F !important;
}

div[data-baseweb="select"] > div {
    min-height: 42px;
    border-radius: 9px;
    border-color: #D8BFC8;
    background: #F1E5E7;
}

.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] button {
    min-height: 41px;
    border-radius: 9px;
    font-family: 'Poppins', sans-serif;
    font-size: 12px;
    font-weight: 600;
}

.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"],
[data-testid="stFormSubmitButton"] button {
    background: #702638;
    border-color: #702638;
    color: #FFF8EF;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] button:hover {
    background: #451522;
    color: white;
}

.stDownloadButton > button {
    background: #E9DFE5;
    color: #702638;
    border: 1px solid #D8BFC8;
}

/* TAB */
button[data-baseweb="tab"] {
    font-family: 'Poppins', sans-serif;
    font-size: 12px;
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #702638;
}

[data-baseweb="tab-highlight"] {
    background-color: #702638;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

.footer {
    text-align: center;
    color: #89767B;
    font-size: 10px;
    padding: 19px 0 4px;
}

hr {
    border-color: #DDC9CE !important;
}

@media (max-width: 800px) {
    .block-container {
        padding: .8rem;
    }
    .hero {
        padding: 20px;
    }
    .hero h1 {
        font-size: 24px !important;
    }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. FUNGSI TABEL BERWARNA
# =====================================================
def show_colored_table(df, height=300, max_height=600):
    """
    Tabel HTML dengan warna sel yang ditentukan langsung.
    Tidak menggunakan canvas tabel bawaan Streamlit.
    """
    if df is None or df.empty:
        st.info("Tidak ada data untuk ditampilkan.")
        return

    display_df = df.copy()

    headers = "".join(
        f"<th>{html.escape(str(col))}</th>"
        for col in display_df.columns
    )

    rows = []
    for row in display_df.itertuples(index=False, name=None):
        cells = "".join(
            f"<td>{html.escape(str(value))}</td>"
            for value in row
        )
        rows.append(f"<tr>{cells}</tr>")

    table_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <style>
        * {{
            box-sizing: border-box;
        }}
        body {{
            margin: 0;
            padding: 0;
            font-family: Arial, sans-serif;
            background: transparent;
            color: #422A30;
        }}
        .table-wrap {{
            width: 100%;
            max-height: {max_height}px;
            overflow: auto;
            border: 1px solid #D5B9C1;
            border-radius: 9px;
            background: #E9D8DE;
        }}
        table {{
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            font-size: 12px;
        }}
        thead th {{
            position: sticky;
            top: 0;
            z-index: 2;
            background: #702638;
            color: #FFF5F0;
            text-align: left;
            font-weight: 700;
            padding: 11px 12px;
            border-right: 1px solid #8B4657;
            white-space: nowrap;
        }}
        tbody td {{
            background: #E9D8DE;
            color: #422A30;
            padding: 10px 12px;
            border-right: 1px solid #D5B9C1;
            border-bottom: 1px solid #D5B9C1;
            white-space: nowrap;
        }}
        tbody tr:nth-child(even) td {{
            background: #F0E3E7;
        }}
        tbody tr:hover td {{
            background: #DCC0C9;
        }}
        th:last-child, td:last-child {{
            border-right: none;
        }}
        tbody tr:last-child td {{
            border-bottom: none;
        }}
    </style>
    </head>
    <body>
        <div class="table-wrap">
            <table>
                <thead><tr>{headers}</tr></thead>
                <tbody>{''.join(rows)}</tbody>
            </table>
        </div>
    </body>
    </html>
    """

    components.html(
        table_html,
        height=height,
        scrolling=False
    )


def show_panel_title(title):
    st.markdown(
        f'<div class="panel-title">{title}</div>',
        unsafe_allow_html=True
    )


# =====================================================
# 4. MEMBACA DATA
# =====================================================
def load_csv(path):
    df = pd.read_csv(
        path,
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    df = df.loc[
        :, ~df.columns.str.match(r"^Unnamed", case=False)
    ]

    return df


if not os.path.exists(TRAIN_FILE):
    st.error(
        "File dataset_investasi.csv tidak ditemukan. "
        "Letakkan file di folder yang sama dengan app.py."
    )
    st.stop()

try:
    data = load_csv(TRAIN_FILE)
except Exception as e:
    st.error(f"Dataset training gagal dibaca: {e}")
    st.stop()

missing = [col for col in FEATURES + [TARGET] if col not in data.columns]

if missing:
    st.error(f"Kolom dataset training belum lengkap: {missing}")
    st.write("Kolom yang terdeteksi:", data.columns.tolist())
    st.stop()

data = data.dropna(subset=FEATURES + [TARGET]).copy()

for col in FEATURES + [TARGET]:
    data[col] = data[col].astype(str).str.strip()

if data.empty or data[TARGET].nunique() < 2:
    st.error("Dataset harus berisi minimal dua kategori Investasi.")
    st.stop()


# =====================================================
# 5. MODEL NAIVE BAYES
# =====================================================
def create_model():
    preprocessing = ColumnTransformer([
        (
            "kategori",
            OneHotEncoder(handle_unknown="ignore"),
            FEATURES
        )
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("naive_bayes", MultinomialNB())
    ])


X = data[FEATURES]
y = data[TARGET]

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    evaluation_model = create_model()
    evaluation_model.fit(X_train, y_train)

    y_pred = evaluation_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    labels = sorted(y.unique())

    cm = confusion_matrix(y_test, y_pred, labels=labels)

except Exception as e:
    st.error(f"Evaluasi model gagal: {e}")
    st.stop()

model = create_model()
model.fit(X, y)


# =====================================================
# 6. SIDEBAR
# =====================================================
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-emblem"><span>IC</span></div>
        <div class="brand-name">Investasi Cerdas</div>
        <div class="brand-sub">SISTEM KLASIFIKASI NAIVE BAYES</div>
    </div>
    <div class="menu-label">MENU UTAMA</div>
    """, unsafe_allow_html=True)

    menus = [
        ("⌂", "Dashboard"),
        ("✧", "Prediksi Investasi"),
        ("▦", "Evaluasi Model"),
        ("▤", "Data")
    ]

    for icon, name in menus:
        menu_text = f"{icon}   {name}"

        if st.session_state.page == name:
            st.markdown(
                f'<div class="active-menu">{menu_text}</div>',
                unsafe_allow_html=True
            )
        elif st.button(menu_text, key=f"nav_{name}", use_container_width=True):
            st.session_state.page = name
            st.rerun()

    st.markdown("""
    <div class="model-box">
        <div class="model-small">● &nbsp; MODEL AKTIF</div>
        <div class="model-big">Naive Bayes</div>
        <div class="model-desc">
            Klasifikasi keputusan investasi berdasarkan data training.
        </div>
    </div>
    <div class="sidebar-footer">
        SISTEM INFORMASI<br>
        Investment Classification
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 7. HEADER
# =====================================================
st.markdown("""
<div class="topline">
    ◈ &nbsp; Sistem Prediksi Investasi &nbsp; / &nbsp; Naive Bayes
</div>
<div class="hero">
    <h1>Investment Intelligence</h1>
    <p>
        Sistem prediksi keputusan investasi menggunakan algoritma
        Naive Bayes untuk klasifikasi data investor.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 8. DASHBOARD
# =====================================================
if st.session_state.page == "Dashboard":

    st.markdown(
        '<div class="section-title">Ringkasan Dashboard</div>'
        '<div class="section-sub">Pantau dataset dan performa model klasifikasi investasi.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="metric">
            <div class="metric-top">TOTAL DATA TRAINING</div>
            <div class="metric-number">{len(data)}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric">
            <div class="metric-top">AKURASI MODEL</div>
            <div class="metric-number">{accuracy:.1%}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric">
            <div class="metric-top">JUMLAH KATEGORI</div>
            <div class="metric-number">{y.nunique()}</div>
        </div>
        """, unsafe_allow_html=True)

    left, right = st.columns([1.5, 1])

    with left:
        with st.container(border=True):
            show_panel_title("▤  Ringkasan Dataset")
            show_colored_table(data.head(8), height=300)

    with right:
        with st.container(border=True):
            show_panel_title("◉  Distribusi Investasi")

            distribution = (
                data[TARGET].value_counts()
                .rename_axis("Kategori")
                .reset_index(name="Jumlah")
            )

            fig = px.pie(
                distribution,
                names="Kategori",
                values="Jumlah",
                hole=0.60,
                color="Kategori",
                color_discrete_map={"Ya": BURGUNDY, "Tidak": ROSE}
            )
            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                marker=dict(line=dict(color=SURFACE, width=3))
            )
            fig.update_layout(
                margin=dict(l=5, r=5, t=8, b=8),
                paper_bgcolor=SURFACE,
                plot_bgcolor=SURFACE,
                legend=dict(orientation="h", y=-0.08),
                font=dict(family="Poppins", color=TEXT)
            )
            st.plotly_chart(fig, use_container_width=True)

    left2, right2 = st.columns([1.5, 1])

    with left2:
        with st.container(border=True):
            show_panel_title("▥  Jumlah per Kategori")

            bar_data = (
                data[TARGET].value_counts()
                .rename_axis("Kategori")
                .reset_index(name="Jumlah")
            )

            fig_bar = px.bar(
                bar_data,
                x="Kategori",
                y="Jumlah",
                text="Jumlah",
                color="Kategori",
                color_discrete_map={"Ya": BURGUNDY, "Tidak": ROSE},
                category_orders={"Kategori": ["Tidak", "Ya"]}
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(
                showlegend=False,
                margin=dict(l=5, r=5, t=15, b=5),
                paper_bgcolor=SURFACE,
                plot_bgcolor=SURFACE,
                xaxis_title="",
                yaxis_title="Jumlah Data",
                font=dict(family="Poppins", color=TEXT),
                yaxis=dict(gridcolor=BORDER)
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with right2:
        st.markdown("""
        <div class="info-panel">
            <h3>✦ Informasi Sistem</h3>
            <p>
                Sistem menggunakan algoritma Naive Bayes untuk
                mengklasifikasikan keputusan investasi berdasarkan
                umur, status, penghasilan, dan hutang konsumtif.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 9. PREDIKSI INVESTASI
# =====================================================
elif st.session_state.page == "Prediksi Investasi":

    st.markdown(
        '<div class="section-title">Prediksi Investasi</div>'
        '<div class="section-sub">Masukkan karakteristik investor untuk memperoleh hasil klasifikasi.</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):
        show_panel_title("Informasi Calon Investor")

        with st.form("form_prediksi"):
            left, right = st.columns(2)

            with left:
                umur = st.selectbox("Umur", sorted(data["Umur"].unique()))
                status = st.selectbox("Status", sorted(data["Status"].unique()))

            with right:
                penghasilan = st.selectbox(
                    "Penghasilan", sorted(data["Penghasilan"].unique())
                )
                hutang = st.selectbox(
                    "Hutang Konsumtif",
                    sorted(data["Hutang Konsumtif"].unique())
                )

            submit = st.form_submit_button(
                "Analisis Investasi",
                type="primary",
                use_container_width=True
            )

    if submit:
        sample = pd.DataFrame([{
            "Umur": umur,
            "Status": status,
            "Penghasilan": penghasilan,
            "Hutang Konsumtif": hutang
        }])

        result = model.predict(sample)[0]
        probabilities = model.predict_proba(sample)[0]
        classes = model.named_steps["naive_bayes"].classes_

        st.markdown(
            '<div class="section-title">Hasil Analisis</div>',
            unsafe_allow_html=True
        )

        if str(result).lower() == "ya":
            st.success("Hasil prediksi: YA — data masuk kategori Investasi Ya.")
        else:
            st.warning("Hasil prediksi: TIDAK — data masuk kategori Investasi Tidak.")

        probability_data = pd.DataFrame({
            "Kategori Investasi": classes,
            "Probabilitas (%)": (probabilities * 100).round(2)
        })

        with st.container(border=True):
            show_panel_title("Probabilitas Klasifikasi")
            show_colored_table(probability_data, height=150)

        st.caption(
            "Hasil merupakan klasifikasi berdasarkan data training, "
            "bukan rekomendasi investasi nyata."
        )


# =====================================================
# 10. EVALUASI MODEL
# =====================================================
elif st.session_state.page == "Evaluasi Model":

    st.markdown(
        '<div class="section-title">Evaluasi Model</div>'
        '<div class="section-sub">Pengukuran performa Naive Bayes menggunakan data testing.</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)
    c1.metric("Akurasi Model", f"{accuracy:.2%}")
    c2.metric("Jumlah Data Testing", len(y_test))

    cm_df = pd.DataFrame(
        cm,
        index=[f"Aktual {x}" for x in labels],
        columns=[f"Prediksi {x}" for x in labels]
    ).reset_index(names="Kelas")

    with st.container(border=True):
        show_panel_title("Confusion Matrix")
        show_colored_table(cm_df, height=180)

        st.markdown("""
        <div class="panel-note">
            Burgundy tua menandai kelas Ya pada aktual dan prediksi.
            Rose menandai sel yang melibatkan kelas Ya.
            Mauve menandai kelas Tidak. Baris menunjukkan kelas aktual,
            sedangkan kolom menunjukkan kelas prediksi.
        </div>
        """, unsafe_allow_html=True)

    with st.container(border=True):
        show_panel_title("Visualisasi Confusion Matrix")

        fig_cm = px.imshow(
            cm,
            x=[f"Prediksi {x}" for x in labels],
            y=[f"Aktual {x}" for x in labels],
            text_auto=True,
            aspect="auto",
            color_continuous_scale=[
                [0.0, "#E9DFE5"],
                [0.25, "#D9A0AA"],
                [0.60, "#B66F80"],
                [1.0, "#702638"]
            ]
        )
        fig_cm.update_traces(
            textfont=dict(size=18, color="#451522"),
            xgap=5,
            ygap=5
        )
        fig_cm.update_layout(
            margin=dict(l=10, r=10, t=15, b=10),
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            font=dict(family="Poppins", color="#57202F", size=12),
            coloraxis_showscale=False,
            xaxis=dict(side="bottom", title="Hasil Prediksi"),
            yaxis=dict(title="Kelas Aktual", autorange="reversed")
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose().round(3).reset_index(names="Kategori")

    with st.container(border=True):
        show_panel_title("Laporan Klasifikasi")
        show_colored_table(report_df, height=280)


# =====================================================
# 11. DATA TRAINING DAN PREDIKSI
# =====================================================
elif st.session_state.page == "Data":

    st.markdown(
        '<div class="section-title">Data dan Hasil Prediksi</div>'
        '<div class="section-sub">Lihat dataset, grafik distribusi, dan hasil klasifikasi data baru.</div>',
        unsafe_allow_html=True
    )

    tab1, tab2 = st.tabs(["Dataset Training", "Data Prediksi"])

    with tab1:
        with st.container(border=True):
            show_panel_title("Dataset Training")

            c1, c2 = st.columns(2)
            c1.metric("Total Data", len(data))
            c2.metric("Jumlah Kategori", data[TARGET].nunique())

            show_colored_table(data, height=390, max_height=370)

            st.download_button(
                "Unduh Dataset Training",
                data=data.to_csv(index=False).encode("utf-8-sig"),
                file_name="dataset_investasi.csv",
                mime="text/csv"
            )

        with st.container(border=True):
            show_panel_title("Distribusi Kategori Investasi")

            training_counts = (
                data[TARGET].value_counts()
                .rename_axis("Kategori")
                .reset_index(name="Jumlah")
            )

            fig_training = px.pie(
                training_counts,
                names="Kategori",
                values="Jumlah",
                hole=0.62,
                color="Kategori",
                color_discrete_map={"Ya": BURGUNDY, "Tidak": ROSE}
            )
            fig_training.update_traces(
                textposition="inside",
                textinfo="percent+label",
                marker=dict(line=dict(color=SURFACE, width=3))
            )
            fig_training.update_layout(
                margin=dict(l=8, r=8, t=10, b=15),
                paper_bgcolor=SURFACE,
                plot_bgcolor=SURFACE,
                legend=dict(orientation="h", y=-0.08),
                font=dict(family="Poppins", color=TEXT)
            )
            st.plotly_chart(fig_training, use_container_width=True)

    with tab2:
        if not os.path.exists(PREDICT_FILE):
            st.warning(
                "File data_prediksi.csv belum ditemukan. "
                "Simpan file tersebut di folder yang sama dengan app.py."
            )
        else:
            try:
                pred_data = load_csv(PREDICT_FILE)

                missing_pred = [
                    col for col in FEATURES if col not in pred_data.columns
                ]

                if missing_pred:
                    st.error(
                        f"Kolom data prediksi belum lengkap: {missing_pred}"
                    )
                    st.write("Kolom yang terbaca:", pred_data.columns.tolist())

                else:
                    pred_data = pred_data.dropna(subset=FEATURES).copy()

                    for col in FEATURES:
                        pred_data[col] = (
                            pred_data[col].astype(str).str.strip()
                        )

                    if pred_data.empty:
                        st.warning("Data prediksi masih kosong.")
                    else:
                        predicted = model.predict(pred_data[FEATURES])
                        probabilities = model.predict_proba(pred_data[FEATURES])
                        classes = list(
                            model.named_steps["naive_bayes"].classes_
                        )

                        output = pred_data.copy()
                        output["Prediksi Investasi"] = predicted

                        for i, class_name in enumerate(classes):
                            output[f"Probabilitas {class_name} (%)"] = (
                                probabilities[:, i] * 100
                            ).round(2)

                        total = len(output)
                        jumlah_ya = int(
                            (output["Prediksi Investasi"].str.lower() == "ya").sum()
                        )
                        jumlah_tidak = int(
                            (output["Prediksi Investasi"].str.lower() == "tidak").sum()
                        )

                        st.markdown(
                            '<div class="section-title">Ringkasan Hasil Prediksi</div>',
                            unsafe_allow_html=True
                        )

                        a, b, c = st.columns(3)

                        with a:
                            st.markdown(f"""
                            <div class="metric">
                                <div class="metric-top">TOTAL DATA</div>
                                <div class="metric-number">{total}</div>
                            </div>
                            """, unsafe_allow_html=True)

                        with b:
                            st.markdown(f"""
                            <div class="metric">
                                <div class="metric-top">PREDIKSI YA</div>
                                <div class="metric-number">{jumlah_ya}</div>
                            </div>
                            """, unsafe_allow_html=True)

                        with c:
                            st.markdown(f"""
                            <div class="metric">
                                <div class="metric-top">PREDIKSI TIDAK</div>
                                <div class="metric-number">{jumlah_tidak}</div>
                            </div>
                            """, unsafe_allow_html=True)

                        left, right = st.columns([1.2, 1])

                        with left:
                            with st.container(border=True):
                                show_panel_title("Distribusi Hasil Prediksi")

                                prediction_counts = pd.DataFrame({
                                    "Kategori": ["Ya", "Tidak"],
                                    "Jumlah": [jumlah_ya, jumlah_tidak]
                                })

                                fig_prediction = px.pie(
                                    prediction_counts,
                                    names="Kategori",
                                    values="Jumlah",
                                    hole=0.62,
                                    color="Kategori",
                                    color_discrete_map={
                                        "Ya": BURGUNDY,
                                        "Tidak": ROSE
                                    }
                                )
                                fig_prediction.update_traces(
                                    textposition="inside",
                                    textinfo="percent+label",
                                    marker=dict(line=dict(color=SURFACE, width=3))
                                )
                                fig_prediction.update_layout(
                                    margin=dict(l=8, r=8, t=10, b=15),
                                    paper_bgcolor=SURFACE,
                                    plot_bgcolor=SURFACE,
                                    legend=dict(orientation="h", y=-0.08),
                                    font=dict(family="Poppins", color=TEXT)
                                )
                                st.plotly_chart(
                                    fig_prediction,
                                    use_container_width=True
                                )

                        with right:
                            with st.container(border=True):
                                show_panel_title("Keterangan Hasil")

                                st.markdown(f"""
                                <div style="padding:10px 0;">
                                    <div style="color:#702638;font-weight:700;">
                                        ● Investasi Ya
                                    </div>
                                    <div style="font-size:26px;font-weight:800;color:#57202F;">
                                        {jumlah_ya} data
                                    </div>
                                    <div style="color:#89767B;font-size:11px;">
                                        {jumlah_ya / total * 100:.1f}% dari seluruh data
                                    </div>
                                </div>
                                <hr>
                                <div style="padding:10px 0;">
                                    <div style="color:#B66F80;font-weight:700;">
                                        ● Investasi Tidak
                                    </div>
                                    <div style="font-size:26px;font-weight:800;color:#57202F;">
                                        {jumlah_tidak} data
                                    </div>
                                    <div style="color:#89767B;font-size:11px;">
                                        {jumlah_tidak / total * 100:.1f}% dari seluruh data
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                        with st.container(border=True):
                            show_panel_title("Tabel Hasil Klasifikasi")
                            show_colored_table(output, height=390, max_height=370)

                            st.download_button(
                                "Unduh Hasil Prediksi CSV",
                                data=output.to_csv(index=False).encode("utf-8-sig"),
                                file_name="hasil_prediksi_investasi.csv",
                                mime="text/csv",
                                type="primary"
                            )

            except Exception as e:
                st.error(f"Gagal memproses data prediksi: {e}")


# =====================================================
# 12. FOOTER
# =====================================================
st.markdown("""
<div class="footer">
    Investasi Cerdas &nbsp; | &nbsp;
    Algoritma Naive Bayes &nbsp; | &nbsp;
    Sistem Informasi
</div>
""", unsafe_allow_html=True)

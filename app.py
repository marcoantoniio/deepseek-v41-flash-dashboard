from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# --------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Benchmark local de LLMs",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

FILES = {
    "UD-IQ1_M": "iq1_m.csv",
    "UD-IQ2_XXS": "iq2_xxs.csv",
    "UD-Q2_K_XL": "q2_k_xl.csv",
    "UD-IQ3_XXS": "iq3_xxs.csv",
    "UD-IQ3_S": "iq3_s.csv",
    "UD-Q3_K_XL + Q6": "q3_k_xl_q6.csv",
    "UD-Q4_K_XL + Q6": "q4_k_xl_q6.csv",
    "Qwen3.8 (Ollama)": "qwen38_ollama.csv",
}

QUESTION_LABELS = {
    "1_chat_curto": "1. Chat curto",
    "2_matematica": "2. Matemática",
    "3_codigo": "3. Código",
    "4_prosa_longa": "4. Prosa longa",
    "5_contexto_json": "5. Contexto + JSON",
}

MAX_TOKENS = {
    "1_chat_curto": 128,
    "2_matematica": 768,
    "3_codigo": 512,
    "4_prosa_longa": 512,
    "5_contexto_json": 256,
}

PALETTE = [
    "#4F8BF9", "#00C2A8", "#F5A623", "#EF5B5B", "#9B7BFF",
    "#2BD9FE", "#FF7AB6", "#A3E635", "#F97316",
]
COLOR_MAP = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(FILES)}

# --------------------------------------------------------------------------
# Design: tokens, tema Plotly e CSS
# --------------------------------------------------------------------------

FONT_STACK = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Roboto, '
    '"Helvetica Neue", Arial, "Noto Sans", sans-serif'
)
SURFACE = "#151A24"
BORDER = "rgba(255,255,255,0.08)"
GRID = "rgba(255,255,255,0.06)"
TEXT = "#E8ECF3"
MUTED = "#A3ACBE"
WARM = "#2DD4BF"
COLD = "#F87171"
MEAN_BAR = "#4F8BF9"
SEQ_SCALE = ["#14213D", "#1E4E8C", "#2F7DE1", "#38BDF8", "#99F6E4"]

_axis = dict(
    gridcolor=GRID,
    zeroline=False,
    showline=True,
    linecolor=BORDER,
    ticks="",
    automargin=True,
    title_font=dict(size=12, color=MUTED),
    tickfont=dict(size=12, color=MUTED),
)
pio.templates["bench"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT_STACK, size=13, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        xaxis=_axis,
        yaxis=_axis,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=12, color=MUTED),
        ),
        hoverlabel=dict(
            bgcolor=SURFACE, bordercolor=BORDER,
            font=dict(family=FONT_STACK, size=12, color=TEXT),
        ),
        coloraxis=dict(colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=MUTED))),
        uniformtext=dict(minsize=9, mode="hide"),
        bargap=0.22,
        margin=dict(l=8, r=8, t=40, b=8),
    )
)
pio.templates.default = "plotly_dark+bench"

st.markdown(
    f"""
    <style>
    .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3,
    .stApp button, .stApp input, [data-baseweb="tab"],
    [data-testid="stMarkdownContainer"] {{ font-family: {FONT_STACK}; }}
    .stMainBlockContainer {{ padding-top: 2.25rem; padding-bottom: 4rem; max-width: 1440px; }}
    .stMainBlockContainer h3 {{
        font-size: 1.08rem; font-weight: 600; letter-spacing: -0.005em;
        color: {TEXT}; padding: 1.25rem 0 0.25rem;
    }}
    .stApp p, .stApp li {{ color: #D5DAE4; }}
    hr {{ border-color: {BORDER} !important; margin: 1.75rem 0 !important; }}

    .hero {{ margin-bottom: 1.25rem; }}
    .hero h1 {{
        font-size: 1.9rem; font-weight: 700; letter-spacing: -0.02em;
        color: {TEXT}; margin: 0; padding: 0;
    }}
    .hero [data-testid="stHeaderActionElements"] {{ display: none; }}
    [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu {{ display: none !important; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
    .chip {{
        font-size: 0.8rem; color: {MUTED}; background: {SURFACE};
        border: 1px solid {BORDER}; border-radius: 999px; padding: 3px 11px;
    }}

    .kpi-wrap {{ container-type: inline-size; margin-bottom: 0.75rem; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
    @container (max-width: 920px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .kpi {{
        background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
        padding: 14px 16px; min-width: 0;
    }}
    .kpi-label {{
        color: {MUTED}; font-size: 0.72rem; font-weight: 600;
        letter-spacing: 0.06em; text-transform: uppercase;
    }}
    .kpi-value {{
        color: {TEXT}; font-size: 1.7rem; font-weight: 650; line-height: 1.15;
        margin-top: 4px; font-variant-numeric: tabular-nums; letter-spacing: -0.01em;
    }}
    .kpi-unit {{ color: {MUTED}; font-size: 0.85rem; font-weight: 500; margin-left: 5px; letter-spacing: 0; }}
    .kpi-model, .kpi-sub {{
        font-size: 0.82rem; line-height: 1.35;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }}
    .kpi-model {{ display: flex; align-items: center; gap: 7px; color: {TEXT}; font-weight: 600; margin-top: 10px; }}
    .kpi-sub {{ color: {MUTED}; margin-top: 2px; }}
    .dot {{ width: 8px; height: 8px; border-radius: 50%; flex: none; }}

    .card-title {{ color: {TEXT}; font-size: 0.98rem; font-weight: 600; letter-spacing: -0.005em; }}
    .chart-label {{ color: {MUTED}; font-size: 0.82rem; font-weight: 600; margin: 0.6rem 0 -0.5rem; }}
    .chart-legend {{
        display: flex; flex-wrap: wrap; gap: 4px 16px;
        color: {MUTED}; font-size: 0.8rem; margin: 2px 0 -8px;
    }}
    .legend-item {{ display: flex; align-items: center; gap: 6px; white-space: nowrap; }}
    .glyph {{ font-size: 0.85rem; line-height: 1; width: 0.9rem; text-align: center; }}

    [data-baseweb="tab-list"] {{ gap: 1.5rem; border-bottom: 1px solid {BORDER}; }}
    [data-baseweb="tab"] {{ padding: 0.6rem 0.1rem; }}
    [data-baseweb="tab"] p {{ font-size: 0.95rem; font-weight: 500; }}
    [data-baseweb="tab"][aria-selected="true"] p {{ color: {TEXT}; font-weight: 600; }}
    [data-baseweb="tab-panel"] {{ padding-top: 0.5rem; }}

    [data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
    [data-testid="stSidebar"] .brand {{ font-size: 1rem; font-weight: 650; color: {TEXT}; }}
    [data-testid="stSidebar"] .brand-sub {{ font-size: 0.8rem; color: {MUTED}; margin-top: 2px; }}
    [data-testid="stSidebar"] .group {{
        font-size: 0.75rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
        color: {MUTED}; margin: 1.25rem 0 0.25rem;
    }}
    [data-baseweb="tag"] {{ background: rgba(79,139,249,0.18) !important; border-radius: 6px !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def show(fig: go.Figure, **layout) -> None:
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch", theme=None)

# --------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for label, filename in FILES.items():
        path = DATA / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["label"] = label
        df["rodada"] = df.groupby("question_id").cumcount() + 1
        df["quente"] = df["rodada"] > 1
        df["tipo_rodada"] = df["quente"].map({True: "A quente (2ª/3ª)", False: "A frio (1ª)"})
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    for col in (
        "decode_tps", "total_tps", "prefill_tps", "ttft_s", "wall_s",
        "prompt_tokens", "completion_tokens", "reasoning_tokens",
        "answer_tokens",
    ):
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data["finish_reason"] = data["finish_reason"].fillna("?")
    data["pergunta_label"] = data["question_id"].map(QUESTION_LABELS).fillna(data["question_id"])
    data["erro"] = data["error"].astype("string").fillna("").astype(str)
    data = data[data["erro"] == ""].copy()
    data = data.dropna(subset=["decode_tps"])

    quality = pd.read_csv(DATA / "qualidade.csv", encoding="utf-8-sig")
    quality["status"] = quality["status"].fillna("ok")

    return data, quality


@st.cache_data(show_spinner=False)
def summarize(data: pd.DataFrame) -> pd.DataFrame:
    grouped = data.groupby("label")
    summary = pd.DataFrame(
        {
            "decode_media": grouped["decode_tps"].mean(),
            "decode_mediana": grouped["decode_tps"].median(),
            "decode_min": grouped["decode_tps"].min(),
            "decode_max": grouped["decode_tps"].max(),
            "decode_quente": data[data["quente"]].groupby("label")["decode_tps"].mean(),
            "decode_frio": data[~data["quente"]].groupby("label")["decode_tps"].mean(),
            "ttft_mediana": grouped["ttft_s"].median(),
            "prefill_mediana": grouped["prefill_tps"].median(),
            "total_media": grouped["total_tps"].mean(),
            "tokens": grouped["completion_tokens"].sum(),
            "tempo_s": grouped["wall_s"].sum(),
            "n": grouped.size(),
        }
    ).reset_index()
    return summary


def merge_quality(summary: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    cols = ["label", "size_gb", "top1", "kld", "retencao", "aider", "status", "obs"]
    out = summary.merge(quality[cols], on="label", how="left")
    out["status"] = out["status"].fillna("ok")
    max_speed = out["decode_media"].max()
    out["score"] = 0.5 * (out["decode_media"] / max_speed) + 0.5 * (out["top1"] / 100.0)
    return out


def fmt(value, digits: int = 1, suffix: str = "") -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}{suffix}"


def format_columns(df: pd.DataFrame, formats: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    for col, spec in formats.items():
        if col in out.columns:
            out[col] = out[col].map(lambda v: spec.format(v) if pd.notna(v) else "—")
    return out.fillna("—")


def kpi_card(title: str, value: str, unit: str, headline: str, subtitle: str, model: bool = True) -> str:
    dot = f'<span class="dot" style="background:{COLOR_MAP.get(headline, MUTED)}"></span>' if model else ""
    return (
        f'<div class="kpi"><div class="kpi-label">{title}</div>'
        f'<div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div>'
        f'<div class="kpi-model" title="{headline}">{dot}<span>{headline}</span></div>'
        f'<div class="kpi-sub" title="{subtitle}">{subtitle}</div></div>'
    )


def card_title(text: str) -> None:
    st.markdown(f'<div class="card-title">{text}</div>', unsafe_allow_html=True)


def chart_legend(items: list[tuple[str, str, str]]) -> None:
    """Legenda HTML em linha: (glifo, cor, rótulo). Glifos distintos evitam depender só da cor."""
    spans = "".join(
        f'<span class="legend-item"><span class="glyph" style="color:{color}">{glyph}</span>{label}</span>'
        for glyph, color, label in items
    )
    st.markdown(f'<div class="chart-legend">{spans}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Carregamento e filtros
# --------------------------------------------------------------------------

data, quality = load_data()
if data.empty:
    st.error("Nenhum CSV válido encontrado em data/.")
    st.stop()

all_labels = sorted(data["label"].unique())
all_questions = [
    q for q in QUESTION_LABELS if q in set(data["question_id"])
] + sorted(set(data["question_id"]) - set(QUESTION_LABELS))

with st.sidebar:
    st.markdown(
        '<div class="brand">Benchmark local de LLMs</div>'
        '<div class="brand-sub">DeepSeek V4.1 Flash (Abyss) + Qwen3.8 (Ollama)</div>'
        '<div class="group">Filtros</div>',
        unsafe_allow_html=True,
    )

    selected_labels = st.pills(
        "Modelos",
        options=all_labels,
        default=all_labels,
        selection_mode="multi",
    )
    selected_questions = st.pills(
        "Perguntas",
        options=all_questions,
        default=all_questions,
        selection_mode="multi",
        format_func=lambda q: QUESTION_LABELS.get(q, q),
    )
    st.markdown('<div class="group">Rodadas</div>', unsafe_allow_html=True)
    only_warm = st.toggle("Somente rodadas a quente", value=False)

filtered = data[data["label"].isin(selected_labels) & data["question_id"].isin(selected_questions)].copy()
if only_warm:
    filtered = filtered[filtered["quente"]].copy()

if filtered.empty:
    st.warning("Nenhuma linha com os filtros atuais.")
    st.stop()

summary = merge_quality(summarize(filtered), quality)
summary = summary.sort_values("decode_media", ascending=False).reset_index(drop=True)

ok_summary = summary[summary["status"] == "ok"].copy()
if ok_summary.empty:
    ok_summary = summary.copy()

fastest = ok_summary.loc[ok_summary["decode_media"].idxmax()]
best_quality = ok_summary.loc[ok_summary["top1"].idxmax()] if ok_summary["top1"].notna().any() else fastest
best_score = ok_summary.loc[ok_summary["score"].idxmax()] if ok_summary["score"].notna().any() else fastest

# --------------------------------------------------------------------------
# Cabeçalho e KPIs
# --------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
      <h1>Benchmark local de LLMs</h1>
      <div class="chips">
        <span class="chip">DeepSeek V4.1 Flash · Abyss · RTX 5090</span>
        <span class="chip">Qwen3.8 · Ollama · 2× RTX 3090</span>
        <span class="chip">5 perguntas × 3 rodadas</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

total_tokens = int(filtered["completion_tokens"].sum())
total_time = float(filtered["wall_s"].sum())

cards = [
    kpi_card(
        "Mais rápido",
        fmt(fastest["decode_media"], 2),
        "tok/s",
        fastest["label"],
        f"mediana {fmt(fastest['decode_mediana'], 2)} tok/s",
    ),
    kpi_card(
        "Melhor qualidade",
        fmt(best_quality["top1"], 1),
        "% top-1",
        best_quality["label"],
        f"KL {fmt(best_quality['kld'], 4)}",
    ),
    kpi_card(
        "Melhor equilíbrio",
        fmt(best_score["score"], 3),
        "score",
        best_score["label"],
        "50% velocidade + 50% top-1",
    ),
    kpi_card(
        "Volume medido",
        f"{total_tokens:,}".replace(",", "."),
        "tokens",
        f"{len(filtered)} requisições",
        f"{total_time:.0f} s de execução",
        model=False,
    ),
]
st.markdown(f'<div class="kpi-wrap"><div class="kpi-grid">{"".join(cards)}</div></div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Abas
# --------------------------------------------------------------------------

tab_overview, tab_questions, tab_quality, tab_data = st.tabs(
    ["Visão geral", "Por pergunta", "Qualidade × velocidade", "Dados"]
)

# ---------------- Visão geral ----------------

with tab_overview:
    with st.expander("Como ler os gráficos", expanded=False):
        st.markdown(
            """
            **Decode médio (tok/s):** velocidade de geração depois do primeiro token.
            Não inclui o tempo de leitura do prompt (prefill). É a métrica que mostra
            quantos tokens o modelo escreve por segundo no uso real, quanto maior,
            mais rápido o chat/agente.

            **A quente × a frio:** cada pergunta é feita 3 vezes. A **1ª rodada é fria**
            (prompt processado do zero, cache vazio, experts ainda não promovidos).
            As **2ª e 3ª são a quente** (o prefixo do prompt já está em cache e os
            experts quentes já estão na VRAM/RAM). A diferença entre as duas mostra
            o custo de aquecimento, “a quente” é o regime do dia a dia.

            **Tamanho × velocidade × qualidade:** o eixo X é o tamanho do build no
            disco, o eixo Y é o decode médio, a cor e o tamanho da bolha são o top-1.
            Mostra o trade-off: builds maiores e mais fiéis leem mais bytes do SSD
            por token e ficam mais lentos neste setup de 64 GB.

            **TTFT × decode:** TTFT é o tempo até o primeiro token. Há dois grupos:
            a 1ª rodada (fria) tem TTFT de segundos, as seguintes (quentes) têm TTFT
            de dezenas de milissegundos. O “vão” entre eles é o cache de prompt, não
            um erro do gráfico.
            """
        )

    # Modelos do mais rápido (topo) ao mais lento nos gráficos horizontais.
    y_order = summary["label"].tolist()[::-1]
    labels_speed = summary["label"].tolist()
    row_height = 420

    with st.container(border=True):
        card_title("Tamanho × velocidade × qualidade")
        scatter = ok_summary.dropna(subset=["size_gb", "top1"]).sort_values("size_gb").copy()
        if not scatter.empty:
            fig = px.scatter(
                scatter,
                x="size_gb",
                y="decode_media",
                size="top1",
                color="top1",
                text="label",
                hover_data={
                    "decode_mediana": ":.2f",
                    "ttft_mediana": ":.3f",
                    "kld": ":.4f",
                    "size_gb": ":.1f",
                    "top1": ":.1f",
                },
                color_continuous_scale=SEQ_SCALE,
                size_max=30,
                labels={
                    "size_gb": "tamanho (GB)",
                    "decode_media": "decode médio (tok/s)",
                    "top1": "top-1 (%)",
                },
            )
            # Rótulos alternados acima/abaixo para não colidirem entre bolhas vizinhas.
            fig.update_traces(
                textposition=["top center" if i % 2 == 0 else "bottom center" for i in range(len(scatter))],
                textfont=dict(size=11, color=TEXT),
                marker=dict(line=dict(width=1, color="rgba(255,255,255,0.35)"), opacity=0.9),
                cliponaxis=False,
            )
            fig.update_xaxes(range=[scatter["size_gb"].min() - 18, scatter["size_gb"].max() + 18])
            fig.update_yaxes(range=[scatter["decode_media"].min() - 9, scatter["decode_media"].max() + 7])
            fig.update_layout(coloraxis_colorbar=dict(
                len=0.8, thickness=8, title=dict(text="top-1 (%)", side="top", font=dict(size=11, color=MUTED)),
            ))
            show(fig, height=row_height, margin=dict(l=8, r=8, t=16, b=8))
        else:
            st.info("Sem dados de qualidade para os filtros atuais.")

    col_speed, col_box = st.columns(2, gap="medium", border=True)

    with col_speed:
        card_title("Decode por modelo")
        chart_legend([
            ("■", MEAN_BAR, "Média"), ("■", "#A5C3FC", "Mediana"),
            ("■", WARM, "A quente (2ª/3ª)"), ("■", COLD, "A frio (1ª)"),
        ])
        fig = go.Figure()
        for col, name, color in (
            ("decode_media", "Média", MEAN_BAR),
            ("decode_mediana", "Mediana", "#A5C3FC"),
            ("decode_quente", "A quente (2ª/3ª)", WARM),
            ("decode_frio", "A frio (1ª)", COLD),
        ):
            fig.add_bar(
                y=summary["label"],
                x=summary[col],
                orientation="h",
                name=name,
                marker=dict(color=color, line=dict(width=0)),
                hovertemplate="%{fullData.name}: %{x:.1f} tok/s<extra></extra>",
            )
        fig.update_yaxes(
            categoryorder="array", categoryarray=y_order,
            showline=False, showgrid=False, showspikes=False, ticklabelstandoff=6,
        )
        fig.update_xaxes(title_text="tokens/s", rangemode="tozero", showspikes=False)
        show(
            fig,
            height=row_height,
            barmode="group",
            bargap=0.26,
            bargroupgap=0.06,
            hovermode="closest",
            showlegend=False,
            margin=dict(l=8, r=8, t=16, b=8),
        )

    with col_box:
        card_title("Distribuição por modelo e rodada")
        chart_legend([("◆", COLD, "A frio (1ª)"), ("●", WARM, "A quente (2ª/3ª)")])
        box_df = filtered.copy()
        speed_index = {label: i for i, label in enumerate(labels_speed)}
        box_df["y_base"] = box_df["label"].map(speed_index)

        fig = go.Figure()
        for round_label, color, symbol, box_off, point_off in (
            ("A frio (1ª)", COLD, "diamond", -0.16, -0.60),
            ("A quente (2ª/3ª)", WARM, "circle", 0.16, 0.60),
        ):
            subset = box_df[box_df["tipo_rodada"] == round_label]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=subset["decode_tps"],
                    y=subset["y_base"] + point_off,
                    mode="markers",
                    name=round_label,
                    showlegend=False,
                    marker=dict(color=color, symbol=symbol, size=5, opacity=0.6),
                    customdata=subset["label"],
                    hovertemplate=(
                        "<b>%{customdata}</b> · " + round_label
                        + "<br>%{x:.1f} tok/s<extra></extra>"
                    ),
                )
            )
            stats = (
                subset.groupby("label")["decode_tps"]
                .agg(
                    lo="min", q1=lambda v: v.quantile(0.25), med="median",
                    q3=lambda v: v.quantile(0.75), hi="max",
                )
                .reset_index()
            )
            stats["y"] = stats["label"].map(speed_index) + box_off
            stats["hover"] = [
                f"<b>{row.label}</b> · {round_label}<br>"
                f"mediana {row.med:.1f} tok/s<br>"
                f"q1 {row.q1:.1f} · q3 {row.q3:.1f}<br>"
                f"min {row.lo:.1f} · max {row.hi:.1f}"
                for row in stats.itertuples()
            ]

            # Caixa desenhada com barra: hover nativo, sem texto fixo.
            fig.add_trace(
                go.Bar(
                    x=stats["q3"] - stats["q1"],
                    base=stats["q1"],
                    y=stats["y"],
                    orientation="h",
                    width=0.24,
                    marker=dict(color=color, line=dict(color=color, width=1)),
                    hovertext=stats["hover"],
                    hoverinfo="text",
                    showlegend=False,
                )
            )

            wx, wy, cx, cy = [], [], [], []
            for row in stats.itertuples():
                wx += [row.lo, row.q1, None, row.q3, row.hi, None]
                wy += [row.y, row.y, None, row.y, row.y, None]
                cx += [row.lo, row.lo, None, row.hi, row.hi, None]
                cy += [row.y - 0.07, row.y + 0.07, None, row.y - 0.07, row.y + 0.07, None]
            fig.add_trace(
                go.Scatter(
                    x=wx, y=wy, mode="lines",
                    line=dict(color=color, width=1.5),
                    hoverinfo="skip", showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=cx, y=cy, mode="lines",
                    line=dict(color=color, width=1.5),
                    hoverinfo="skip", showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[v for row in stats.itertuples() for v in (row.med, row.med, None)],
                    y=[v for row in stats.itertuples() for v in (row.y - 0.12, row.y + 0.12, None)],
                    mode="lines",
                    line=dict(color="rgba(0,0,0,0.35)", width=1.5),
                    hoverinfo="skip", showlegend=False,
                )
            )
        fig.update_yaxes(
            autorange="reversed",
            tickmode="array",
            tickvals=list(range(len(labels_speed))),
            ticktext=labels_speed,
            showline=False,
            showgrid=False,
            ticklabelstandoff=6,
        )
        show(
            fig,
            height=row_height,
            showlegend=False,
            xaxis_title="tokens/s",
            yaxis_title="",
            margin=dict(l=8, r=8, t=16, b=8),
        )

    with st.container(border=True):
        card_title("TTFT × decode")
        present = set(filtered["label"])
        chart_legend([("●", COLOR_MAP[label], label) for label in summary["label"] if label in present])
        cold = filtered[~filtered["quente"]].copy()
        warm = filtered[filtered["quente"]].copy()
        cols = st.columns(2, gap="large")
        groups = [
            (cold, "1ª rodada — fria"),
            (warm, "2ª/3ª rodadas — quentes"),
        ]
        for idx, (subset, title) in enumerate(groups):
            with cols[idx]:
                st.markdown(f'<div class="chart-label">{title}</div>', unsafe_allow_html=True)
                if subset.empty:
                    st.info("Sem dados neste filtro.")
                    continue
                fig = px.scatter(
                    subset,
                    x="ttft_s",
                    y="decode_tps",
                    color="label",
                    color_discrete_map=COLOR_MAP,
                    hover_data=["question_id", "rodada", "prompt_tokens", "completion_tokens"],
                    labels={"ttft_s": "TTFT (s)", "decode_tps": "decode (tok/s)"},
                    log_x=(idx == 0),
                )
                if idx == 0:
                    fig.update_xaxes(
                        tickvals=[0.1, 0.5, 1, 5, 10],
                        ticktext=["0,1", "0,5", "1", "5", "10"],
                        minor=dict(ticks=""),
                    )
                else:
                    fig.update_xaxes(tickformat=".2f")
                fig.update_traces(marker=dict(size=7, opacity=0.85, line=dict(width=0)))
                show(fig, height=row_height - 40, showlegend=False, margin=dict(l=8, r=8, t=16, b=8))

# ---------------- Por pergunta ----------------

with tab_questions:
    pivot = filtered.pivot_table(
        index="label",
        columns="pergunta_label",
        values="decode_tps",
        aggfunc="mean",
    )
    order = summary["label"].tolist()
    pivot = pivot.reindex([x for x in order if x in pivot.index])
    q_order = [QUESTION_LABELS[q] for q in all_questions if QUESTION_LABELS.get(q) in pivot.columns]
    pivot = pivot[[c for c in q_order if c in pivot.columns]]

    with st.container(border=True):
        card_title("Heatmap de decode médio (tok/s)")
        if not pivot.empty:
            fig = px.imshow(
                pivot,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale=SEQ_SCALE,
                labels=dict(color="tok/s"),
            )
            fig.update_traces(xgap=2, ygap=2, textfont=dict(size=12))
            fig.update_xaxes(side="top", showline=False, showgrid=False)
            fig.update_yaxes(showline=False, showgrid=False, ticklabelstandoff=6)
            show(
                fig,
                height=60 + 38 * len(pivot),
                margin=dict(l=8, r=8, t=8, b=8),
                xaxis_title="",
                yaxis_title="",
            )

    with st.container(border=True):
        card_title("Decode médio por pergunta")
        per_q = (
            filtered.groupby(["pergunta_label", "label"], as_index=False)["decode_tps"]
            .mean()
            .rename(columns={"decode_tps": "tok_s"})
        )
        fig = px.bar(
            per_q,
            x="pergunta_label",
            y="tok_s",
            color="label",
            barmode="group",
            color_discrete_map=COLOR_MAP,
            category_orders={"label": order, "pergunta_label": q_order},
            hover_name="label",
            hover_data={"tok_s": ":.2f"},
            labels={"pergunta_label": "", "tok_s": "tok/s", "label": "Modelo"},
        )
        show(fig, height=340, legend_title_text="", bargap=0.18, margin=dict(l=8, r=8, t=36, b=8))


# ---------------- Qualidade × velocidade ----------------

with tab_quality:
    quality_view = quality[quality["label"] != "UD-IQ1_S"].copy()
    quality_view["status_icon"] = quality_view["status"].map(
        {"ok": "✅ testado", "instavel": "❌ instável", "nao_testado": "⏳ não testado"}
    ).fillna(quality_view["status"])
    quality_view = quality_view.drop(columns=["modelo", "status"], errors="ignore")
    quality_view = quality_view.rename(
        columns={
            "label": "modelo",
            "size_gb": "tamanho (GB)",
            "top1": "top-1 (%)",
            "kld": "KL",
            "retencao": "retenção (%)",
            "aider": "Aider pass@1",
            "status_icon": "status",
            "obs": "observação",
        }
    )
    quality_display = format_columns(
        quality_view[
            ["modelo", "tamanho (GB)", "top-1 (%)", "KL", "retenção (%)",
             "Aider pass@1", "status", "observação"]
        ],
        {
            "tamanho (GB)": "{:.1f}",
            "top-1 (%)": "{:.1f}",
            "KL": "{:.4f}",
            "retenção (%)": "{:.1f}",
            "Aider pass@1": "{:.2f}",
        },
    )
    with st.container(border=True):
        card_title("Ficha dos modelos")
        st.dataframe(
            quality_display,
            width="stretch",
            hide_index=True,
            column_config={
                **{
                    col: st.column_config.TextColumn(alignment="right")
                    for col in ("tamanho (GB)", "top-1 (%)", "KL", "retenção (%)", "Aider pass@1")
                },
                "observação": st.column_config.TextColumn(width="large"),
            },
        )

    with st.container(border=True):
        card_title("Ranking por score composto")
        ranking = ok_summary.dropna(subset=["score"]).sort_values("score", ascending=False).copy()
        if not ranking.empty:
            fig = px.bar(
                ranking,
                x="score",
                y="label",
                orientation="h",
                color="label",
                color_discrete_map=COLOR_MAP,
                text_auto=".3f",
                labels={"score": "score (50% velocidade + 50% top-1)", "label": ""},
            )
            fig.update_traces(textposition="outside", textfont=dict(size=12, color=TEXT), cliponaxis=False)
            fig.update_yaxes(categoryorder="total ascending", showline=False, ticklabelstandoff=6)
            show(
                fig,
                height=70 + 38 * len(ranking),
                showlegend=False,
                bargap=0.35,
                margin=dict(l=8, r=48, t=8, b=8),
            )

    st.info(
        "Q3_K_XL e Q4_K_XL usam Engram Q6_K porque o MXFP8 não carrega no Abyss "
        "pré-compilado. Top-1/KL da tabela são do build stock MXFP8, com Q6_K "
        "a qualidade fica ligeiramente abaixo. O Q8_K_XL+Q6 é instável "
        "(CUDA illegal access) e não entrou nos gráficos de performance. "
        "Qwen3.8 roda no Ollama (Q8_0, 2× RTX 3090) e não tem top-1/KL medidos; "
        "a velocidade não é comparável 1:1 com o Abyss/5090, então ela aparece "
        "nos gráficos de velocidade e fica fora do score."
    )

# ---------------- Dados ----------------

with tab_data:
    st.subheader("Perguntas do benchmark")

    q_rows = []
    for qid, qlabel in QUESTION_LABELS.items():
        subset = data[data["question_id"] == qid]
        if subset.empty:
            continue
        q_rows.append(
            {
                "id": qid,
                "pergunta": qlabel,
                "categoria": subset["category"].iloc[0] if "category" in subset else "",
                "effort": subset["effort"].iloc[0] if "effort" in subset else "",
                "max_tokens": MAX_TOKENS.get(qid),
                "repetições": int(subset["rodada"].max()),
                "modelos": subset["label"].nunique(),
                "prompt": subset["question"].iloc[0],
            }
        )
    qtable = pd.DataFrame(q_rows)

    n_models = data["label"].nunique()
    n_questions = len(qtable)
    n_reps = int(qtable["repetições"].max())
    st.markdown(
        f"**{len(data)} requisições** = {n_questions} perguntas × {n_reps} repetições "
        f"× {n_models} modelos. As mesmas perguntas foram usadas em todos os modelos."
    )
    st.dataframe(
        qtable[["pergunta", "categoria", "effort", "max_tokens", "repetições", "modelos"]],
        hide_index=True,
        width="stretch",
    )
    for _, row in qtable.iterrows():
        with st.expander(
            f"{row['pergunta']} — {row['categoria']} (max_tokens={row['max_tokens']})"
        ):
            st.write(row["prompt"])
    st.divider()

    st.subheader("Tabela consolidada")
    table = summary.rename(
        columns={
            "label": "modelo",
            "decode_media": "decode médio",
            "decode_mediana": "mediana",
            "decode_quente": "a quente",
            "decode_frio": "a frio",
            "ttft_mediana": "TTFT mediana (s)",
            "prefill_mediana": "prefill mediana (tok/s)",
            "tokens": "tokens",
            "tempo_s": "tempo (s)",
            "n": "n",
            "size_gb": "tamanho (GB)",
            "top1": "top-1 (%)",
            "kld": "KL",
            "score": "score",
            "status": "status",
        }
    )
    table_cols = [
        "modelo", "tamanho (GB)", "decode médio", "mediana", "a quente",
        "a frio", "TTFT mediana (s)", "prefill mediana (tok/s)", "tokens",
        "tempo (s)", "top-1 (%)", "KL", "score", "status",
    ]
    table_display = format_columns(
        table[table_cols],
        {
            "tamanho (GB)": "{:.1f}",
            "decode médio": "{:.2f}",
            "mediana": "{:.2f}",
            "a quente": "{:.2f}",
            "a frio": "{:.2f}",
            "TTFT mediana (s)": "{:.3f}",
            "prefill mediana (tok/s)": "{:.1f}",
            "tokens": "{:.0f}",
            "tempo (s)": "{:.0f}",
            "top-1 (%)": "{:.1f}",
            "KL": "{:.4f}",
            "score": "{:.3f}",
        },
    )
    st.dataframe(
        table_display,
        width="stretch",
        hide_index=True,
        column_config={
            col: st.column_config.TextColumn(alignment="right")
            for col in table_cols
            if col not in ("modelo", "status")
        },
    )

    st.subheader("Requisições filtradas")
    show_cols = [
        "timestamp", "label", "question_id", "rodada", "decode_tps",
        "ttft_s", "prompt_tokens", "completion_tokens", "reasoning_tokens",
        "finish_reason", "answer",
    ]
    st.dataframe(
        filtered[[c for c in show_cols if c in filtered.columns]].sort_values(
            ["label", "question_id", "rodada"]
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "decode_tps": st.column_config.NumberColumn("decode (tok/s)", format="%.2f"),
            "ttft_s": st.column_config.NumberColumn("TTFT (s)", format="%.3f"),
        },
    )

    st.download_button(
        "Baixar CSV filtrado",
        icon=":material/download:",
        data=filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="abyss_bench_filtrado.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Metodologia")
    st.markdown(
        f"""
        - **Desenho:** 5 perguntas fixas × 3 repetições × {data['label'].nunique()} modelos = **{len(data)} requisições**.
        - **Perguntas:** chat curto, matemática (reasoning `high`), código, prosa longa e
          contexto + JSON (relatório de ~500 tokens). `max_tokens`: 128 / 768 / 512 / 512 / 256.
        - **Repetições:** a **1ª rodada é fria**, a **2ª/3ª usam cache de prompt**. As 5
          perguntas são as mesmas em todos os modelos, então a comparação é pareada.
        - **Sampling:** `temperature=0.0`, `top_p=1.0` (greedy/reprodutível).
        - **Métricas:** decode, TTFT, prefill, total, tokens e `finish_reason`.
        - **DeepSeek:** V4.1-Flash-1017, quantizações Unsloth Dynamic, engine Abyss v1.3.192,
          RTX 5090 32 GB + 64 GB DDR5.
        - **Qwen3.8:** 27,3B Q8_0, Ollama 0.35 em 2× RTX 3090 (48 GB), `num_ctx=8192`;
          thinking ligado só na pergunta de matemática.
        - **Decode:** DeepSeek via `timings.predicted_per_second` do Abyss; Qwen3.8 via
          `eval_count / eval_duration` do Ollama. Nenhum inclui prefill.
        - **TTFT:** tempo até o primeiro token, inclui prefill e cache.
        - **Q3/Q4:** Engram Q6_K (161,3 GB), o stock MXFP8 não carrega no Abyss.
        - **Q8:** instável (CUDA illegal access), CSV inválido, fora dos gráficos.
        - **IQ1_S:** não baixado/testado.
        """
    )
    st.caption(
        "Dados em data/*.csv e data/qualidade.csv. "
        "Fonte: bench_abyss.py (DeepSeek) e bench_ollama.py (Qwen3.8)."
    )

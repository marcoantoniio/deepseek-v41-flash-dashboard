from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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


def kpi_card(title: str, value: str, subtitle: str, accent: str = "#4F8BF9") -> str:
    return f"""
    <div style="background:linear-gradient(145deg,#161b27,#10141d);
                border:1px solid #262d3d;border-radius:16px;padding:18px 20px;height:100%;">
      <div style="color:#8b93a7;font-size:0.82rem;letter-spacing:.04em;text-transform:uppercase;">{title}</div>
      <div style="color:{accent};font-size:1.75rem;font-weight:700;line-height:1.2;margin-top:6px;">{value}</div>
      <div style="color:#aeb6c8;font-size:0.86rem;margin-top:4px;">{subtitle}</div>
    </div>
    """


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
    st.title("📊 Benchmark local de LLMs")
    st.caption("DeepSeek V4.1 Flash (Abyss) + Qwen3.8 (Ollama)")
    st.divider()

    selected_labels = st.multiselect(
        "Modelos",
        options=all_labels,
        default=all_labels,
    )
    selected_questions = st.multiselect(
        "Perguntas",
        options=all_questions,
        default=all_questions,
        format_func=lambda q: QUESTION_LABELS.get(q, q),
    )
    only_warm = st.toggle("Somente rodadas a quentes (2ª e 3ª)", value=False)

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
    <h1 style="margin-bottom:0;">Benchmark local de LLMs</h1>
    <p style="color:#8b93a7;margin-top:4px;">
      DeepSeek V4.1 Flash + Qwen3.8 · 5 perguntas × 3 rodadas
    </p>
    """,
    unsafe_allow_html=True,
)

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

total_tokens = int(filtered["completion_tokens"].sum())
total_time = float(filtered["wall_s"].sum())

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        kpi_card(
            "Mais rápido",
            fmt(fastest["decode_media"], 2, " tok/s"),
            f"{fastest['label']} · mediana {fmt(fastest['decode_mediana'], 2)}",
            "#00C2A8",
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        kpi_card(
            "Melhor qualidade",
            fmt(best_quality["top1"], 1, "% top-1"),
            f"{best_quality['label']} · KL {fmt(best_quality['kld'], 4)}",
            "#4F8BF9",
        ),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        kpi_card(
            "Melhor equilíbrio",
            fmt(best_score["score"], 3),
            f"{best_score['label']} · 50% velocidade + 50% top-1",
            "#F5A623",
        ),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        kpi_card(
            "Volume medido",
            f"{total_tokens:,}".replace(",", ".") + " tokens",
            f"{total_time:.0f} s · {len(filtered)} requisições".replace(",", "."),
            "#9B7BFF",
        ),
        unsafe_allow_html=True,
    )

st.markdown("")

# --------------------------------------------------------------------------
# Abas
# --------------------------------------------------------------------------

tab_overview, tab_questions, tab_quality, tab_data = st.tabs(
    ["Visão geral", "Por pergunta", "Qualidade × velocidade", "Dados"]
)

# ---------------- Visão geral ----------------

with tab_overview:
    left, right = st.columns([1.15, 0.85])

    with left:
        st.subheader("Decode por modelo")
        melt = summary.melt(
            id_vars=["label"],
            value_vars=["decode_media", "decode_mediana", "decode_quente", "decode_frio"],
            var_name="métrica",
            value_name="tok/s",
        )
        melt["métrica"] = melt["métrica"].map(
            {
                "decode_media": "Média",
                "decode_mediana": "Mediana",
                "decode_quente": "A quente (2ª/3ª)",
                "decode_frio": "A frio (1ª)",
            }
        )
        fig = px.bar(
            melt,
            x="label",
            y="tok/s",
            color="métrica",
            barmode="group",
            text_auto=".1f",
            color_discrete_sequence=["#4F8BF9", "#00C2A8", "#F5A623", "#EF5B5B"],
            category_orders={"label": summary["label"].tolist()},
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="tokens/s",
            xaxis_title="",
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Decode médio = tokens/s durante a geração, sem contar o tempo de leitura do prompt. "
            "A barra “A quente” é o regime estável, “A frio” é a 1ª rodada."
        )

    with right:
        st.subheader("Distribuição por modelo e rodada")
        fig = px.box(
            filtered,
            x="label",
            y="decode_tps",
            color="tipo_rodada",
            color_discrete_map={"A frio (1ª)": "#EF5B5B", "A quente (2ª/3ª)": "#00C2A8"},
            boxmode="group",
            points="all",
            category_orders={"label": summary["label"].tolist()},
            hover_data=["question_id", "rodada", "completion_tokens"],
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis_title="tokens/s",
            xaxis_title="",
        )
        fig.update_xaxes(tickangle=-25)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Cada modelo tem duas caixas: a fria (5 requisições, 1ª rodada) e a "
            "quente (10, 2ª/3ª). O boxplot agrega as 5 perguntas dentro de cada regime."
        )

    st.divider()
    st.subheader("Tamanho × velocidade × qualidade")
    scatter = ok_summary.dropna(subset=["size_gb", "top1"]).copy()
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
            color_continuous_scale="Viridis",
            size_max=42,
            labels={
                "size_gb": "tamanho (GB)",
                "decode_media": "decode médio (tok/s)",
                "top1": "top-1 (%)",
            },
        )
        fig.update_traces(textposition="top center", textfont_size=11)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Como ler: eixo X = tamanho no disco, eixo Y = decode médio, "
            "cor/tamanho da bolha = top-1. A tendência é inversa: modelos maiores "
            "e mais fiéis leem mais bytes do SSD por token. O tamanho de Q3/Q4 é "
            "o do build com Engram Q6_K."
        )
    else:
        st.info("Sem dados de qualidade para os filtros atuais.")

    st.subheader("TTFT × decode")
    st.caption(
        "TTFT = tempo até o primeiro token. O gráfico tem dois regimes: a 1ª "
        "rodada (fria, TTFT de segundos) e a 2ª/3ª (quente, TTFT de dezenas de "
        "ms). O vão entre eles é o cache de prompt, não uma falha do gráfico."
    )
    cold = filtered[~filtered["quente"]].copy()
    warm = filtered[filtered["quente"]].copy()
    cols = st.columns(2)
    groups = [
        (cold, "1ª rodada — fria"),
        (warm, "2ª/3ª rodadas — quentes"),
    ]
    for idx, (subset, title) in enumerate(groups):
        with cols[idx]:
            st.markdown(f"**{title}**")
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
                log_x=True,
            )
            show_legend = (idx == 0 and not cold.empty) or (idx == 1 and cold.empty)
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title_text="",
                showlegend=show_legend,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig, width="stretch")

# ---------------- Por pergunta ----------------

with tab_questions:
    st.subheader("Heatmap de decode médio (tok/s)")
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

    if not pivot.empty:
        fig = px.imshow(
            pivot,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale="Viridis",
            labels=dict(color="tok/s"),
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="",
            yaxis_title="",
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Decode médio por pergunta")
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
        text_auto=".1f",
        hover_name="label",
        hover_data={"tok_s": ":.2f"},
        labels={"pergunta_label": "", "tok_s": "tok/s", "label": "Modelo"},
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Motivo de término")
    finish = (
        filtered.groupby(["label", "finish_reason"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    fig = px.bar(
        finish,
        x="label",
        y="n",
        color="finish_reason",
        barmode="stack",
        color_discrete_sequence=["#00C2A8", "#EF5B5B", "#F5A623", "#8b93a7"],
        labels={"label": "", "n": "requisições", "finish_reason": "finish_reason"},
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
    )
    fig.update_xaxes(tickangle=-25)
    st.plotly_chart(fig, width="stretch")
    st.caption("`length` = bateu no teto de `max_tokens`, `stop` = terminou sozinho.")

# ---------------- Qualidade × velocidade ----------------

with tab_quality:
    st.subheader("Ficha dos modelos")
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
    st.dataframe(
        quality_view[
            ["modelo", "tamanho (GB)", "top-1 (%)", "KL", "retenção (%)",
             "Aider pass@1", "status", "observação"]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "tamanho (GB)": st.column_config.NumberColumn(format="%.1f"),
            "top-1 (%)": st.column_config.NumberColumn(format="%.1f"),
            "KL": st.column_config.NumberColumn(format="%.4f"),
            "retenção (%)": st.column_config.NumberColumn(format="%.1f"),
            "Aider pass@1": st.column_config.NumberColumn(format="%.2f"),
        },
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

    st.subheader("Ranking por score composto")
    ranking = ok_summary.dropna(subset=["score"]).sort_values("score", ascending=False).copy()
    if not ranking.empty:
        fig = px.bar(
            ranking,
            x="score",
            y="label",
            orientation="h",
            color="score",
            color_continuous_scale="Viridis",
            text_auto=".3f",
            labels={"score": "score (50% velocidade + 50% top-1)", "label": ""},
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Score é uma heurística, não substitui a escolha por objetivo (velocidade, qualidade ou disco).")

    with st.expander("Como o score, o top-1 e o KL são calculados"):
        st.markdown(
            """
            **Score composto (0–1):**
            `score = 0,5 × (decode_médio / decode_do_mais_rápido) + 0,5 × (top-1 / 100)`

            - A velocidade é normalizada pelo modelo mais rápido do filtro atual.
            - O top-1 entra como fração: 98,2% vira 0,982.
            - **0,935** = 93,5% do ideal ponderado (50% velocidade + 50% qualidade).
              Exemplo: IQ1_M = 0,5 × 1,000 + 0,5 × 0,871 = 0,9355.
            - É uma heurística, não inclui tamanho, TTFT ou acurácia de tarefa.

            **Top-1:** em cada posição do texto, o modelo escolhe o próximo token
            mais provável. O top-1 é a fração de posições em que a escolha do quant
            coincide com a do modelo original. 98,2% = 982 de 1.000 posições.
            É fidelidade ao original, não “98,2% de acertos” em tarefas.

            **KL:** divergência entre a distribuição de probabilidades do quant e a
            do original. 0 = idênticas, 0,009 é muito próximo. Não é porcentagem,
            é uma medida relativa (quanto menor, melhor). Compare com 0,203 do
            IQ2_XXS ou 0,457 do IQ1_S.
            """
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
    st.dataframe(
        table[
            ["modelo", "tamanho (GB)", "decode médio", "mediana", "a quente",
             "a frio", "TTFT mediana (s)", "prefill mediana (tok/s)", "tokens",
             "tempo (s)", "top-1 (%)", "KL", "score", "status"]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "tamanho (GB)": st.column_config.NumberColumn(format="%.1f"),
            "decode médio": st.column_config.NumberColumn(format="%.2f"),
            "mediana": st.column_config.NumberColumn(format="%.2f"),
            "a quente": st.column_config.NumberColumn(format="%.2f"),
            "a frio": st.column_config.NumberColumn(format="%.2f"),
            "TTFT mediana (s)": st.column_config.NumberColumn(format="%.3f"),
            "prefill mediana (tok/s)": st.column_config.NumberColumn(format="%.1f"),
            "top-1 (%)": st.column_config.NumberColumn(format="%.1f"),
            "KL": st.column_config.NumberColumn(format="%.4f"),
            "score": st.column_config.NumberColumn(format="%.3f"),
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
        "⬇️ Baixar CSV filtrado",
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

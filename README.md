# Benchmark local de LLMs

Dashboard analítico em Streamlit para comparar:

- **DeepSeek-V4.1-Flash-1017** em quants Unsloth no **Abyss** (RTX 5090 32 GB + 64 GB DDR5);
- **Qwen3.8** 27,3B Q8_0 no **Ollama** (2× RTX 3090, 48 GB).

## O que tem

- 8 benchmarks válidos (5 perguntas × 3 rodadas por modelo).
- Decode médio/mediano, rodadas a quente e a frio.
- TTFT, prefill, tokens, tempo e `finish_reason`.
- Qualidade (top-1, KL, retenção) e tamanho por build.
- Heatmap por pergunta, dispersão tamanho × velocidade × qualidade e ranking.
- Filtros por modelo/pergunta e download do CSV filtrado.

## Rodar

```bash
cd deepseek-v41-flash-dashboard
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Abra `http://localhost:8501`.

## Cópia local no HD

O projeto também está em:

```
/run/media/marcovalerio/HD/deepseek-v41-dashboard
```

Repo: `https://github.com/marcoantoniio/deepseek-v41-flash-dashboard`

## Dados

- `data/iq1_m.csv`, `iq2_xxs.csv`, `q2_k_xl.csv`, `iq3_xxs.csv`, `iq3_s.csv`,
  `q3_k_xl_q6.csv`, `q4_k_xl_q6.csv`: DeepSeek, 15 linhas cada.
- `data/qwen38_ollama.csv`: Qwen3.8 no Ollama, 15 linhas.
- `data/qualidade.csv`: tamanho, top-1, KL, retenção, Aider e status.

## Observações

- **Q3_K_XL + Q6** e **Q4_K_XL + Q6** usam Engram Q6_K porque o MXFP8 não
  carrega no Abyss pré-compilado. Os números de top-1/KL são do stock MXFP8;
  com Q6_K a qualidade fica ligeiramente abaixo.
- **Q8_K_XL + Q6** não é estável (CUDA illegal access); o CSV é inválido e
  não entra nos gráficos.
- **IQ1_S** não foi baixado/testado.
- **Qwen3.8** roda no Ollama em 2× RTX 3090 (Q8_0, `num_ctx=8192`), com
  thinking ligado só na pergunta de matemática. Não tem top-1/KL medidos;
  a velocidade não é comparável 1:1 com o Abyss/5090.
- O decode do DeepSeek vem de `timings.predicted_per_second` do Abyss;
  o do Qwen3.8 vem de `eval_count / eval_duration` do Ollama. Nenhum inclui prefill.

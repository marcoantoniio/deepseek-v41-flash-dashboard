# DeepSeek V4.1 Flash — Dashboard de Quants

Dashboard analítico em Streamlit para comparar os quants Unsloth do
DeepSeek-V4.1-Flash-1017 rodados no Abyss (RTX 5090 32 GB + 64 GB DDR5).

## O que tem

- 7 benchmarks válidos (5 perguntas × 3 rodadas por modelo).
- Decode médio/mediano, rodadas a quente e a frio.
- TTFT, prefill, tokens, tempo e `finish_reason`.
- Qualidade (top-1, KL, retenção) e tamanho por build.
- Heatmap por pergunta, dispersão tamanho × velocidade × qualidade e ranking.
- Filtros por modelo/pergunta e download do CSV filtrado.

## Rodar

```bash
cd /mnt/hd/deepseek-v41-dashboard
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Abra `http://localhost:8501`.

## Dados

- `data/iq1_m.csv`, `iq2_xxs.csv`, `q2_k_xl.csv`, `iq3_xxs.csv`, `iq3_s.csv`,
  `q3_k_xl_q6.csv`, `q4_k_xl_q6.csv`: um CSV por modelo, 15 linhas cada.
- `data/qualidade.csv`: tamanho, top-1, KL, retenção, Aider e status.

## Observações

- **Q3_K_XL + Q6** e **Q4_K_XL + Q6** usam Engram Q6_K porque o MXFP8 não
  carrega no Abyss pré-compilado. Os números de top-1/KL são do stock MXFP8;
  com Q6_K a qualidade fica ligeiramente abaixo.
- **Q8_K_XL + Q6** não é estável (CUDA illegal access); o CSV é inválido e
  não entra nos gráficos.
- **IQ1_S** não foi baixado/testado.
- O decode vem de `timings.predicted_per_second` do Abyss; não inclui prefill.

# Model Card — DengueCast-RC

**Versão:** 0.3.0 · **Data:** 2026-05 · **Licença:** BSD-3-Clause  
**Autora:** Melissa Figueira Fagundes · Q-Idea · melffagundes@gmail.com  
**Candidatura:** UNICEF Venture Fund 2026 — Climate & Health

---

## 1. Descrição do modelo

DengueCast-RC é um ensemble de dois componentes para previsão semanal de dengue em municípios brasileiros com 4 semanas de antecipação:

| Componente | Papel |
|---|---|
| **ESN** (Echo State Network, 800 unidades) | Captura dinâmica temporal não-linear; treina em CPU comum em < 30 s |
| **GBR** (Gradient Boosting Regressor) | Captura relações não-lineares entre lags climáticos e casos |
| **Ensemble ponderado** | Peso ótimo encontrado em holdout temporal independente |
| **Classificador binário GBR** | Prevê diretamente P(surto nas próximas 4 semanas) |
| **Banda conformal** | Intervalo de incerteza com garantia estatística nominal (Vovk 2005) |

---

## 2. Uso pretendido

**Para:** Secretarias municipais de saúde no Brasil, equipes de vigilância epidemiológica, profissionais de saúde pública.

**Casos de uso suportados:**
- Antecipação de mobilização de brigadas de combate ao vetor
- Planejamento de estoque de inseticidas e recursos humanos
- Suporte a ações antecipatórias em escolas, UBS e comunidades de risco
- Geração de alertas automáticos para agentes comunitários de saúde

**Não usar para:**
- Diagnóstico clínico individual
- Cálculo de risco de morte ou hospitalização
- Decisões que substituam o juízo de epidemiologistas
- Municípios fora do Brasil (modelo não validado em outros sistemas de vigilância)

---

## 3. Fonte de dados

| Dado | Fonte | Cobertura | Limitações |
|---|---|---|---|
| Casos de dengue (notificados + estimados) | InfoDengue / Fiocruz / FGV | 2015–presente, 500+ municípios | Atraso de notificação; nowcasting corrige parcialmente |
| Temperatura mínima e máxima | InfoDengue (agregado INMET) | Semanal por município | Disponível apenas para municípios com estação próxima |
| Umidade relativa | InfoDengue (agregado INMET) | Semanal | Idem |
| Precipitação | **NÃO DISPONÍVEL** | — | InfoDengue não fornece chuva; feature excluída automaticamente quando zero |
| R(t), p_rt1, nível de alerta | InfoDengue (nowcasting) | Semanal | Pode ser revisado retroativamente; possível lag na produção |

---

## 4. Performance

### Métricas de regressão (período de teste: 2024–2026, 104 semanas)

| Município | MAPE | Pearson | Modelo |
|---|---|---|---|
| Recife-PE | 54.6% | 0.27 | Ensemble tuned |
| Campinas-SP | 35.2% | 0.89 | Ensemble tuned |
| Rio Branco-AC | 33.7% | 0.87 | Ensemble tuned |

### Métricas operacionais de alerta (classificador binário)

| Município | F1 | Lead-time médio | FP (2 anos) |
|---|---|---|---|
| Recife-PE | 0.00 | — | 0 |
| Campinas-SP | 0.80 | 2.0 sem | 1 |
| Rio Branco-AC | 0.67 | 5.0 sem | 1 |

**Nota:** Recife F1=0.00 no período de teste 2024-2026 indica que não houve surto detectável (acima do limiar local) no período avaliado, não falha do modelo.

---

## 5. Limitações conhecidas

1. **Precipitação ausente:** A API InfoDengue não fornece dados de chuva. Chuva é um preditor importante do ciclo do Aedes. O modelo compensa parcialmente com umidade, mas perde sinal em eventos extremos (enchentes, secas).

2. **Validação em 3 cidades:** O classificador binário foi treinado em Recife, Campinas e Rio Branco. Generalização para outros perfis epidemiológicos não está validada.

3. **Sem validação temporal aninhada (nested CV):** A avaliação usa um único split temporal por cidade. Em cenários de produção, recomenda-se validação em janelas deslizantes para estimar variância real das métricas.

4. **Degradação em novos sorotipos:** Mudanças no sorotipo dominante (ex.: emergência de DENV-3 após período de ausência) podem causar padrões de surto fora da distribuição histórica.

5. **Atraso de nowcasting:** `casos_est` e `Rt` podem ser revisados retroativamente pelo InfoDengue. O modelo assume os valores disponíveis no momento da consulta.

6. **Cobertura conformal sub-nominal em surtos:** A banda de 90% pode cobrir menos de 90% das observações durante surtos extremos (Tibshirani et al. NeurIPS 2019). Usar as bandas como orientação, não como garantia absoluta.

7. **Threshold do classificador:** Calibrado em conjunto de validação (últimas 52 semanas do treino por cidade). Com poucos eventos positivos (<5 por cidade no período de validação), o threshold pode ser instável.

---

## 6. Vieses identificados

- **Viés urbano:** InfoDengue tem melhor cobertura em municípios com maior capacidade de notificação. Cidades pequenas ou remotas podem ter subnotificação crônica.
- **Viés de período:** O treino cobre 2015–2024; o modelo pode não capturar adequadamente padrões introduzidos pela pandemia de COVID-19 (2020-2022, que suprimiu notificações de dengue).
- **Viés de municípios grandes:** O classificador binário treinado em Recife e Campinas pode ter viés para padrões de surto de cidades de médio-grande porte.

---

## 7. Considerações éticas

- **Não substituir vigilância:** O sistema é um auxílio à decisão. Alertas automáticos devem ser validados por epidemiologistas antes de acionar ações de alto custo.
- **Equidade:** Municípios com subnotificação histórica terão qualidade de previsão inferior. Comunicar essa limitação explicitamente a gestores.
- **Dados abertos:** InfoDengue é público (CC BY). Código do modelo é BSD-3. Sem dados pessoais de pacientes.
- **Auditabilidade:** SHAP values e permutation importance disponíveis para explicar cada previsão aos gestores locais.

---

## 8. Como citar

```
Fagundes, M.F. (2026). DengueCast-RC: Sistema aberto de IA para alerta
precoce de surtos de dengue via Reservoir Computing.
Candidatura UNICEF Venture Fund 2026. BSD-3-Clause.
https://github.com/melffagundes/denguecast-rc
```

# Instruções operacionais — DengueCast-RC

> Este arquivo é seu guia prático para os próximos 23 dias até a submissão
> ao UNICEF (deadline 17 de maio de 2026). NÃO publique no repositório
> público — é seu plano interno.

---

## O que você tem agora (24 de abril)

✅ Protótipo validado em dados sintéticos
✅ 7 scripts Python funcionais (ESN, ensemble, conformal, SHAP)
✅ Pôster A0 pronto para imprimir
✅ Executive Summary com referências corretas
✅ README, QUICKSTART, CONTRIBUTING para repositório público
✅ LICENSE BSD-3
✅ .gitignore

❌ Validação em dados reais (pendente — ver Sprint 1)
❌ Repositório GitHub publicado (pendente — ver Sprint 1)
❌ Dashboard deployado em Hugging Face Spaces
❌ Carta de intenção de secretaria municipal

---

## Plano de 3 sprints até 17 de maio

### Sprint 1 — Dados reais e GitHub público (24 a 30 de abril)

**Prioridade ALTA — sem isso a proposta UNICEF é fraca.**

#### Dia 1 — Setup do repositório GitHub
```bash
# Crie o repo no GitHub: github.com/melffagundes/denguecast-rc
# Como público, com licença BSD-3

# Localmente
mkdir denguecast-rc && cd denguecast-rc
# Copie todos os arquivos de /mnt/user-data/outputs/dengue_mvp/

git init
git add .
git commit -m "feat: protótipo inicial com ESN + ensemble + conformal + SHAP"
git remote add origin https://github.com/melffagundes/denguecast-rc.git
git branch -M main
git push -u origin main
```

Confira que aparecem no GitHub:
- README.md renderizado bonito
- LICENSE detectada como BSD-3-Clause
- Arquivos Python com sintaxe colorida

#### Dias 2 e 3 — Rodar em dados reais
```bash
# Em máquina local (NÃO sandbox restrito)
python run_real_data.py
```

Verifique 3 cenários possíveis:

**Cenário A — Tudo verde (esperado, ~70% probabilidade)**
- F1 ≥ 0.5 nos 3 municípios
- Lead-time ≥ 2 semanas
- → Atualize EXECUTIVE_SUMMARY com números reais e prossiga

**Cenário B — Marginal (~20% probabilidade)**
- F1 entre 0.3 e 0.5
- → Investigue: adicione chuva de CEMADEN, GoogleTrends de "dengue [município]",
   queimadas INPE para municípios amazônicos
- → Re-tune hiperparâmetros do ESN (units 500–1000, sr 0.85–0.99)

**Cenário C — Resultados ruins (~10% probabilidade)**
- F1 < 0.3 ou lead < 1 sem
- → Pivote: posicione como **classificador binário** "vai/não vai ter surto"
   em vez de regressão de casos
- → Use threshold otimizado em validação para maximizar F1 binário

#### Dia 4 — Atualizar materiais
- Atualize tabela de métricas no `EXECUTIVE_SUMMARY.md` com números reais
- Atualize números do pôster A0 (49% → seu MAPE real, 0.82 → seu Pearson, etc.)
- Reimprima o pôster
- Adicione `reports/*.png` e `reports/summary.csv` ao repo

#### Dias 5 a 7 — Deploy do dashboard
```bash
# Hugging Face Spaces (gratuito)
# 1. Crie conta em huggingface.co
# 2. Crie novo Space, tipo Streamlit
# 3. Conecte ao repo GitHub
# 4. App.py = adapt do dashboard.py
```

URL final: huggingface.co/spaces/melffagundes/denguecast-rc

### Sprint 2 — Parcerias e refinamento (1 a 10 de maio)

#### Carta de intenção de secretaria

Envie e-mail para 3 secretarias (em ordem de prioridade):

1. **Recife** — Secretaria Municipal de Saúde, contato técnico do
   InfoDengue local
2. **Campinas** — Vigilância Epidemiológica
3. **Rio Branco** — Secretaria Estadual de Saúde do Acre, foco Amazônia

Template do e-mail está abaixo.

#### Adicionar features extras
- Integração CEMADEN (chuva 10-min) em `fetch_cemaden.py`
- Integração INPE BDQueimadas para municípios amazônicos
- Re-rodar `run_real_data.py` com features ampliadas

#### Empacotamento Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000 8501
CMD ["bash", "-c", "uvicorn api:app --host 0.0.0.0 --port 8000 & streamlit run dashboard.py"]
```

### Sprint 3 — Submissão UNICEF (11 a 17 de maio)

#### Dias 11 e 12 — Vídeo demo (2 minutos)
- Tela 1: problema (dados de epidemia 2024 BR)
- Tela 2: dashboard ao vivo com alerta
- Tela 3: SHAP explicando o alerta
- Tela 4: roadmap UNICEF
- Use Loom ou OBS, narração em PT, legendas em EN

#### Dias 13 e 14 — Revisão final
- Spell-check em PT e EN do executive summary
- Revisão por uma pessoa externa (não-técnica) do README
- Conferir que demo público funciona em modo anônimo

#### Dias 15 e 16 — Submissão
- Acesse o portal UNICEF Venture Fund
- Preencha o formulário usando os textos do EXECUTIVE_SUMMARY.md
- Anexe: link GitHub, link demo Hugging Face, vídeo, PDF do paper-curto
- Carta de intenção (se conseguiu)

#### Dia 17 — Buffer
- Reserva para problemas técnicos de última hora
- Submissão deve estar feita ANTES das 23:59 UTC

---

## Template de e-mail para secretarias municipais

```
Para: [chefe da Vigilância Epidemiológica do município]
Assunto: Sistema open-source de previsão de dengue — pedido de carta de
         intenção informal

Prezado(a) [nome],

Sou Melissa Figueira Fagundes, da Q-Idea, e estou submetendo ao UNICEF
Venture Fund 2026 (Climate & Health) um sistema aberto e gratuito de
previsão de surtos de dengue chamado DengueCast-RC.

O sistema:
- Prevê incidência semanal 4 semanas à frente em escala municipal
- Combina dados do SINAN (via InfoDengue) com clima do INMET
- Roda em computador de baixo custo (a partir de R$ 300), sem dependência
  de servidor caro
- É 100% open-source (BSD-3), sem custo de licença
- Já validamos o protótipo em [Recife / Campinas / Rio Branco]

Preciso de uma CARTA DE INTENÇÃO INFORMAL (não compromete recursos
financeiros nem assinaturas formais) declarando interesse em testar o
sistema em piloto, caso o projeto seja selecionado pela UNICEF (decisão
em julho de 2026).

A submissão fecha em 17 de maio. Posso enviar o resumo executivo de
2 páginas e agendar uma chamada de 20 minutos esta semana?

Repositório: github.com/melffagundes/denguecast-rc
Demo: [URL Hugging Face]

Atenciosamente,
Melissa Figueira Fagundes
Q-Idea
melffagundes@gmail.com
```

---

## Lista de verificação final antes de submeter

### Repositório GitHub
- [ ] Repo público em github.com/melffagundes/denguecast-rc
- [ ] README renderiza bem na página inicial
- [ ] LICENSE BSD-3-Clause detectada pelo GitHub
- [ ] Topics: `dengue`, `epidemiology`, `reservoir-computing`, `forecasting`,
      `unicef`, `brazil`, `open-source`
- [ ] Description curta no topo: "Open-source AI system for early warning
      of dengue outbreaks in Brazilian municipalities"

### Demo ao vivo
- [ ] Hugging Face Space funcional em modo anônimo
- [ ] Carrega em menos de 30 segundos
- [ ] Pelo menos 1 município com dados reais funciona

### Documentos
- [ ] Executive Summary atualizado com números reais
- [ ] README com links corretos
- [ ] QUICKSTART testado por terceiro

### Métricas mínimas para submeter (em dados reais)
- [ ] MAPE em pelo menos 1 município ≤ 80% (idealmente ≤ 60%)
- [ ] Lead-time médio ≥ 2 semanas em pelo menos 1 município
- [ ] Pelo menos 0 falsos alarmes em validação retrospectiva de 1 ano
- [ ] SHAP identifica features biologicamente plausíveis (umidade, temperatura)

### Materiais
- [ ] Pôster A0 impresso para o seminário Sympla (Rio)
- [ ] Vídeo demo de 2 minutos
- [ ] Carta de intenção de pelo menos 1 secretaria (idealmente 2)

---

## Riscos a monitorar

### Risco 1 — InfoDengue API muda ou cai
Mitigação: cachear todos os dados localmente em `cache/`. Versão alternativa
usando download manual do TabNet / OpenDataSUS está documentada no README.

### Risco 2 — Hugging Face Space falha
Mitigação: tenha screenshots em alta resolução prontos como fallback. Vídeo
demo gravado também serve como prova.

### Risco 3 — Você fica doente ou imprevisto pessoal
Mitigação: deixe sprint 1 (dados reais + GitHub) pronto até 30 de abril.
Sprint 2 e 3 têm folga.

### Risco 4 — Concorrência de 1.200 candidatos
Mitigação: a honestidade científica e o foco em "deployment em
baixo recurso" são diferenciais reais. Não tente bater Google AI em
acurácia; aposte em deployment factível.

---

## O que fazer SE for selecionada (julho 2026)

1. Revisão da bolsa de US$ 100.000 com a UNICEF
2. Contratação de 1 desenvolvedor backend para acelerar
3. Piloto em 3 secretarias parceiras
4. Workshops com agentes comunitários

## O que fazer SE NÃO for selecionada

1. Pedir feedback ao comitê (UNICEF dá feedback aos não-selecionados)
2. Submeter ao próximo ciclo (provavelmente Q1 2027)
3. Considerar outros funders: Wellcome Trust, Bill & Melinda Gates
   Foundation Grand Challenges, BNDES Funtec
4. Continuar projeto em escala menor com FAPERJ ou CNPq

---

## Contatos úteis

| Organização | Por que | Como chegar |
|---|---|---|
| InfoDengue (Fiocruz/FGV) | Endosso técnico, possível parceria | Email do contato técnico no site infodengue.org |
| Climathon Rio | Networking | climathon.climate-kic.org/rio-de-janeiro |
| AI4Good Lab Brazil | Comunidade | LinkedIn |
| MIT Solve | Funding alternativo | solve.mit.edu |

---

**Boa sorte. Você tem material sólido e diferencial real. Execute com calma
nas próximas 3 semanas.**

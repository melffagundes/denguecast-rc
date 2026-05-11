# Como contribuir com o DengueCast-RC

Obrigado pelo interesse. O projeto é open-source (BSD-3) e contribuições
são bem-vindas em qualquer escala.

## Antes de começar

1. **Leia o `README.md`** para entender a arquitetura e decisões técnicas
2. **Reproduza o protótipo localmente** seguindo o `QUICKSTART.md`
3. **Abra uma issue** descrevendo a contribuição antes de codar — evita
   retrabalho se a proposta não se alinha com o roadmap

## Tipos de contribuição valorizados

### Validação científica
- Validação em municípios diferentes dos atuais (Recife, Campinas, Rio Branco)
- Comparação com modelos publicados (LSTM, SARIMA, InfoDengue alert)
- Reprodução em outros países do Sul Global

### Código
- Otimização de performance da ESN (mantendo CPU-only)
- Novos módulos de feature engineering
- Integração com APIs adicionais (CEMADEN, INPE BDQueimadas, MonitorAr)
- Tradução do dashboard para línguas indígenas e crioulo

### Documentação
- Tradução do README para inglês e espanhol
- Tutoriais em Jupyter notebooks
- Vídeos curtos (2 min) demonstrando uso

### Operação
- Empacotamento Raspberry Pi (image SD card pronta)
- Deployment em municípios reais (precisamos de parceiros institucionais)
- Integração com sistemas CIEVS de notificação rápida

## Princípios do projeto

Mantenha estes princípios ao contribuir:

1. **CPU-only**: não introduza dependências GPU. O projeto roda em
   computador de baixo custo
2. **Open-source com BSD-3**: novas dependências devem ser compatíveis
   (BSD, MIT, Apache 2.0). Evite GPL e AGPL exceto onde já existe (ex:
   reservoirpy)
3. **Auditabilidade**: novos componentes preditivos devem ter pelo menos
   um método de explicação (SHAP, importância, ablação)
4. **Honestidade científica**: documente limitações claramente. Não esconda
   números ruins
5. **Reproducibilidade**: scripts devem rodar end-to-end sem intervenção
   manual

## Fluxo de contribuição

```bash
# 1. Fork o repositório no GitHub

# 2. Clone seu fork
git clone https://github.com/SEU-USUARIO/denguecast-rc.git
cd denguecast-rc

# 3. Crie branch para sua feature
git checkout -b feature/descricao-curta

# 4. Faça suas alterações
# ... código ...

# 5. Teste localmente
python esn_forecast.py
python ensemble.py
python explainability.py

# 6. Commit com mensagem descritiva
git add .
git commit -m "feat: adiciona suporte a chikungunya"

# 7. Push e abra PR
git push origin feature/descricao-curta
```

## Padrão de mensagens de commit

Seguimos [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` nova funcionalidade
- `fix:` correção de bug
- `docs:` documentação
- `refactor:` reescrita sem mudança de comportamento
- `test:` adição ou correção de testes
- `chore:` manutenção (deps, CI, etc.)

Exemplos:
```
feat: adiciona integração com CEMADEN para chuva 10-min
fix: corrige overflow no cálculo de SHAP em séries > 1000 semanas
docs: traduz README para espanhol
```

## Estilo de código

- **Python 3.10+**, PEP 8
- Docstrings em português ou inglês (consistente dentro de cada módulo)
- Type hints onde fizer sentido
- Funções pequenas, uma responsabilidade cada
- Sem dependências adicionais não justificadas

## Revisão de PRs

Os mantenedores irão:

1. Verificar que o código roda end-to-end
2. Conferir que testes (quando existirem) passam
3. Avaliar se a documentação foi atualizada
4. Solicitar mudanças construtivamente

Tempo médio de revisão: até 7 dias.

## Conduta

Seja respeitoso. Críticas são sobre código e decisões técnicas, não sobre
pessoas. O projeto se alinha ao
[Contributor Covenant](https://www.contributor-covenant.org/).

## Reconhecimento

Contribuições significativas serão creditadas no `README.md` e em papers
futuros.

## Perguntas?

Abra uma issue ou contate **melffagundes@gmail.com**.

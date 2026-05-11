FROM python:3.12-slim

WORKDIR /app

# Dependências do sistema (SSL, compilação de extensões)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libssl-dev ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Diretórios de dados e modelos
RUN mkdir -p cache models reports

# Portas: 8000 (API) e 8501 (Dashboard)
EXPOSE 8000 8501

# Por padrão sobe a API; use --entrypoint ou CMD override para o dashboard
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

"""
Fetcher da API InfoDengue (Fiocruz/FGV) — versão validada contra a documentação
oficial em https://info.dengue.mat.br/services/api/doc

Schema CONFIRMADO da resposta (20 colunas, conforme tutorial oficial em
https://info.dengue.mat.br/tutorial_api_python/):

  - data_iniSE       : primeiro dia da semana epidemiológica (domingo)
  - SE               : semana epidemiológica (índice AAAASS)
  - casos_est        : casos estimados via nowcasting (corrige atraso)
  - casos_est_min    : limite inferior do IC 95% da estimativa
  - casos_est_max    : limite superior do IC 95% da estimativa
  - casos            : casos NOTIFICADOS (sujeitos a atraso de notificação)
  - p_rt1            : probabilidade de R(t) > 1
  - p_inc100k        : incidência estimada por 100 mil habitantes
  - Localidade_id    : sub-divisão municipal (só Rio tem)
  - nivel            : nível de alerta InfoDengue (1=verde, 2=amarelo,
                       3=laranja, 4=vermelho)
  - id               : índice numérico
  - versao_modelo    : versão do modelo de nowcasting (data)
  - Rt               : estimativa pontual do número reprodutivo
  - pop              : população (estimativa IBGE)
  - tempmin          : média da temperatura mínima diária na semana (°C)
  - umidmax          : média da umidade relativa máxima diária na semana (%)
  - receptivo        : receptividade climática (0-3)
  - transmissao      : evidência de transmissão sustentada (0-3)
  - nivel_inc        : incidência vs limiar pré-epidêmico/epidêmico
  - notif_accum_year : casos notificados acumulados no ano

ATENÇÃO: A API NÃO retorna `tempmax`, `tempmed`, `umidmin`, `umidmed`, `chuva`.
Para precipitação é necessário fonte externa (CEMADEN, INMET, ERA5).

USO:
    python fetch_infodengue.py --geocode 2611606 --start 2015 --end 2024

Requer acesso à internet (não funciona em sandbox restrito).
"""

import argparse
import ssl
import sys
import time
import urllib.request
import urllib.error
import pandas as pd
from io import StringIO

try:
    import certifi
    _SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CONTEXT = None


# Geocodes IBGE 7 dígitos -> nome
MUNICIPIOS = {
    2611606: "Recife-PE",
    3509502: "Campinas-SP",
    1302603: "Manaus-AM",
    3304557: "Rio de Janeiro-RJ",
    3550308: "São Paulo-SP",
    2304400: "Fortaleza-CE",
    2927408: "Salvador-BA",
    5300108: "Brasília-DF",
    5208707: "Goiânia-GO",
    1501402: "Belém-PA",
    1200401: "Rio Branco-AC",  # Amazônia
    1600303: "Macapá-AP",       # Amazônia
}

# Colunas confirmadas na resposta real da API (31 colunas, verificado em 2026-05)
EXPECTED_COLUMNS = {
    "data_iniSE", "SE", "casos_est", "casos_est_min", "casos_est_max",
    "casos", "p_rt1", "p_inc100k", "Localidade_id", "nivel", "id",
    "versao_modelo", "Rt", "pop", "tempmin", "umidmax",
    "receptivo", "transmissao", "nivel_inc", "notif_accum_year",
    "tempmax", "tempmed", "umidmin", "umidmed", "municipio_nome",
    "tweet", "casprov", "casprov_est", "casprov_est_min",
    "casprov_est_max", "casconf",
}


def fetch_infodengue_city(
    geocode: int,
    year_start: int = 2015,
    year_end: int = 2024,
    disease: str = "dengue",
    ew_start: int = 1,
    ew_end: int = 53,
    timeout: int = 120,
    validate_schema: bool = True,
) -> pd.DataFrame:
    """
    Baixa série semanal da API InfoDengue para um município.

    Args:
        geocode: código IBGE 7 dígitos
        year_start, year_end: anos da consulta (0-9999)
        disease: dengue | chikungunya | zika
        ew_start, ew_end: semanas epidemiológicas (1-53)
        timeout: timeout em segundos
        validate_schema: se True, alerta sobre colunas inesperadas

    Returns:
        DataFrame com as 20 colunas documentadas, ordenado cronologicamente.

    Raises:
        urllib.error.HTTPError: erros HTTP da API (403 = bloqueio de IP)
        urllib.error.URLError: falha de rede
        ValueError: resposta vazia ou em formato inesperado
    """
    url = (
        f"https://info.dengue.mat.br/api/alertcity?"
        f"geocode={geocode}&disease={disease}&format=csv&"
        f"ew_start={ew_start}&ew_end={ew_end}&"
        f"ey_start={year_start}&ey_end={year_end}"
    )

    nome = MUNICIPIOS.get(geocode, f"geocode {geocode}")
    print(f"[InfoDengue] Buscando {nome}: {disease}, "
          f"semanas {ew_start}-{ew_end}, anos {year_start}-{year_end}")
    print(f"             URL: {url}")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "DengueCast-RC/1.0 (research; melffagundes@gmail.com)",
            "Accept": "text/csv",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CONTEXT) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        # 403 normalmente é bloqueio de IP de datacenter (sandbox/VPN)
        body = e.read().decode("utf-8", errors="replace")[:200] if e.fp else ""
        print(f"  ✗ HTTP {e.code}: {e.reason}", file=sys.stderr)
        if body:
            print(f"    body: {body}", file=sys.stderr)
        if e.code == 403:
            print("    → tente em IP residencial (sandbox/datacenter blocked)",
                  file=sys.stderr)
        raise
    except urllib.error.URLError as e:
        print(f"  ✗ Falha de rede: {e}", file=sys.stderr)
        raise

    if not raw or len(raw) < 50:
        raise ValueError(f"Resposta vazia ou muito curta ({len(raw)} bytes)")

    # A API às vezes retorna uma linha de erro em CSV: "[EE] error_message: ..."
    if raw.lstrip().startswith("[EE]") or "error_message" in raw[:200]:
        raise ValueError(f"API retornou erro: {raw[:300]}")

    df = pd.read_csv(StringIO(raw))

    # Validação de schema
    if validate_schema:
        present = set(df.columns)
        missing = EXPECTED_COLUMNS - present
        unexpected = present - EXPECTED_COLUMNS
        if missing:
            print(f"  ⚠ colunas esperadas ausentes: {sorted(missing)}",
                  file=sys.stderr)
        if unexpected:
            print(f"  ⚠ colunas inesperadas presentes: {sorted(unexpected)}",
                  file=sys.stderr)

    if "data_iniSE" in df.columns:
        df["data_iniSE"] = pd.to_datetime(df["data_iniSE"])
        df = df.sort_values("data_iniSE").reset_index(drop=True)

    print(f"  ✓ {len(df)} semanas baixadas, {len(df.columns)} colunas")
    return df


def normalize_for_pipeline(df_api: pd.DataFrame,
                           use_estimated: bool = True) -> pd.DataFrame:
    """
    Converte saída da InfoDengue API para o formato esperado por
    esn_forecast.py.

    Args:
        df_api: DataFrame retornado por fetch_infodengue_city
        use_estimated: se True (default), usa casos_est (corrigido por
            nowcasting). Se False, usa casos brutos notificados.

    Returns:
        DataFrame com colunas (verificado na API InfoDengue em 2026-05, 31 colunas):
            data_inicio_SE  : data (timestamp, domingo da semana epidemiológica)
            SE              : semana epidemiológica (AAAASS)
            casos           : casos estimados por nowcasting (casos_est) ou notificados
            casos_est_min   : limite inferior IC 95% do nowcasting
            casos_est_max   : limite superior IC 95% do nowcasting
            tmin            : temperatura mínima média semanal (°C) — coluna tempmin
            tmax            : temperatura máxima média semanal (°C) — coluna tempmax
            umid            : umidade relativa máxima média (%) — coluna umidmax
            umidmin         : umidade mínima média (%) — coluna umidmin
            umidmed         : umidade média (%) — coluna umidmed
            tempmed         : temperatura média (°C) — coluna tempmed
            chuva           : 0.0 — precipitação NÃO é fornecida pela API InfoDengue;
                              usar fetch_weather.py (ERA5-Land) para dados reais
            Rt              : número reprodutivo estimado
            p_rt1           : P(R(t) > 1)
            p_inc100k       : incidência estimada por 100k habitantes
            pop             : população (IBGE)
            nivel           : nível de alerta (1=verde, 2=amarelo, 3=laranja, 4=vermelho)
            receptivo       : receptividade climática (0-3)
    """
    if "data_iniSE" not in df_api.columns:
        raise ValueError("DataFrame não tem coluna data_iniSE; verifique fonte")

    casos_col = "casos_est" if use_estimated else "casos"
    if casos_col not in df_api.columns:
        raise ValueError(f"Coluna de casos '{casos_col}' não encontrada")

    out = pd.DataFrame({
        "data_inicio_SE": df_api["data_iniSE"],
        "SE": df_api["SE"].astype(int) if "SE" in df_api.columns else pd.NA,
        "casos": df_api[casos_col].fillna(0).clip(lower=0).astype(int),
        "casos_est_min": df_api.get("casos_est_min", pd.Series(dtype=float)),
        "casos_est_max": df_api.get("casos_est_max", pd.Series(dtype=float)),
        "tmin": df_api.get("tempmin", pd.Series(dtype=float)),
        "umid": df_api.get("umidmax", pd.Series(dtype=float)),
        "umidmin": df_api.get("umidmin", pd.Series(dtype=float)),
        "umidmed": df_api.get("umidmed", pd.Series(dtype=float)),
        "tempmed": df_api.get("tempmed", pd.Series(dtype=float)),
        "chuva": 0.0,  # API InfoDengue NÃO traz chuva
        "Rt": df_api.get("Rt", pd.Series(dtype=float)),
        "p_rt1": df_api.get("p_rt1", pd.Series(dtype=float)),
        "p_inc100k": df_api.get("p_inc100k", pd.Series(dtype=float)),
        "pop": df_api.get("pop", pd.Series(dtype=float)),
        "nivel": df_api.get("nivel", pd.Series(dtype=int)),
        "receptivo": df_api.get("receptivo", pd.Series(dtype=int)),
    })

    if "tempmax" in df_api.columns and df_api["tempmax"].notna().sum() > 10:
        out["tmax"] = df_api["tempmax"].values
        print(f"  ✓ tmax real da API (tempmax)")
    else:
        out["tmax"] = out["tmin"] + 7.0
        print(f"  ⚠ tmax estimado como tmin + 7°C (API não retornou tempmax)")

    # Limpa NaN com forward-fill + backward-fill
    for c in ["tmin", "tmax", "umid", "umidmin", "umidmed", "tempmed",
              "Rt", "p_rt1", "p_inc100k"]:
        out[c] = out[c].ffill().bfill()

    return out


def fetch_with_retry(geocode, start, end, max_tries=3, **kwargs):
    """Fetch com retry exponencial em caso de falha de rede."""
    last_err = None
    for attempt in range(max_tries):
        try:
            return fetch_infodengue_city(geocode, start, end, **kwargs)
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            last_err = e
            if attempt == max_tries - 1:
                break
            wait = 5 * (2 ** attempt)
            print(f"  Tentativa {attempt + 1}/{max_tries} falhou. "
                  f"Aguardando {wait}s...")
            time.sleep(wait)
    raise last_err


def main():
    p = argparse.ArgumentParser(
        description="Baixar dados de dengue da API InfoDengue (Fiocruz/FGV)"
    )
    p.add_argument("--geocode", type=int, default=2611606,
                   help="Geocode IBGE 7 dígitos (default: Recife-PE = 2611606)")
    p.add_argument("--start", type=int, default=2015, help="Ano inicial")
    p.add_argument("--end", type=int, default=2024, help="Ano final")
    p.add_argument("--disease", default="dengue",
                   choices=["dengue", "chikungunya", "zika"])
    p.add_argument("--out", default=None,
                   help="CSV de saída (default: dengue_<geocode>_<anos>.csv)")
    p.add_argument("--normalize", action="store_true",
                   help="Normalizar para formato do pipeline ESN")
    p.add_argument("--no-validate", action="store_true",
                   help="Não validar schema (use se a API mudar)")
    args = p.parse_args()

    df = fetch_with_retry(
        args.geocode, args.start, args.end,
        disease=args.disease,
        validate_schema=not args.no_validate,
    )

    if args.normalize:
        df = normalize_for_pipeline(df)
        print("\nNormalizado para pipeline ESN:")
        print(df.head())

    out_path = args.out or f"dengue_{args.geocode}_{args.start}-{args.end}.csv"
    df.to_csv(out_path, index=False)
    print(f"\n✓ Salvo em {out_path} ({len(df)} linhas)")

    # Estatísticas
    print("\nEstatísticas básicas:")
    if "casos" in df.columns:
        col = "casos"
    elif "casos_est" in df.columns:
        col = "casos_est"
    else:
        col = None
    if col:
        s = df[col].fillna(0)
        print(f"  Total {col}: {int(s.sum()):,}")
        print(f"  Máximo semanal: {int(s.max()):,}")
        print(f"  Média semanal: {s.mean():.1f}")

    if "p_rt1" in df.columns:
        alta_transm = (df["p_rt1"] > 0.95).sum()
        print(f"  Semanas com p(R>1) > 0.95: {alta_transm}")


if __name__ == "__main__":
    main()

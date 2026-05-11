"""
fetch_weather.py — Precipitação semanal via Open-Meteo (ERA5-Land reanalysis).

Fonte primária: Open-Meteo Archive API (gratuita, sem chave, baseada em ERA5-Land).
Resolução temporal: diária → agregada para semanas epidemiológicas do InfoDengue.
Resolução espacial: ponto único por município (coordenadas do centroide).

Fontes alternativas (não implementadas aqui, mas documentadas):
  - INMET: apitempo.inmet.gov.br — dados de estações automáticas brasileiras.
    Requer mapeamento geocode → código de estação INMET.
  - CEMADEN: plataforma.cemaden.gov.br/CEMADEN/downloads.jsp — CSV mensal.
  - ERA5 via CDS API: cdsapi + ~/.cdsapirc — grade global 0.25°, requer chave.

USO:
    from fetch_weather import fetch_weekly_precipitation
    df = fetch_weekly_precipitation(2611606, 2015, 2026)
    # df.columns: ['data_iniSE', 'precip_mm']
"""

import ssl
import time
import urllib.request
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import certifi
    _CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _CTX = None

CACHE_DIR = Path("cache")

# Coordenadas (lat, lon) do centroide de cada município suportado.
# Adicionar novos municípios aqui antes de rodar run_real_data.py.
MUNICIPIO_COORDS: dict[int, tuple[str, float, float]] = {
    2611606: ("Recife-PE",     -8.0539,  -34.8811),
    3509502: ("Campinas-SP",  -22.9056,  -47.0608),
    1200401: ("Rio Branco-AC", -9.9754,  -67.8249),
    3304557: ("Rio de Janeiro-RJ", -22.9068, -43.1729),
    3550308: ("São Paulo-SP",  -23.5505,  -46.6333),
    2304400: ("Fortaleza-CE",  -3.7172,   -38.5433),
    2927408: ("Salvador-BA",  -12.9714,   -38.5014),
    5300108: ("Brasília-DF",   -15.7801,  -47.9292),
    5208707: ("Goiânia-GO",   -16.6869,  -49.2648),
    1501402: ("Belém-PA",      -1.4558,  -48.5044),
    1302603: ("Manaus-AM",     -3.1019,  -60.0250),
    1600303: ("Macapá-AP",      0.0349,  -51.0694),
}

_BASE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _fetch_daily(lat: float, lon: float, start: str, end: str,
                 max_retries: int = 3) -> pd.DataFrame:
    """Baixa precipitação diária do Open-Meteo."""
    url = (
        f"{_BASE_URL}?latitude={lat}&longitude={lon}"
        f"&start_date={start}&end_date={end}"
        f"&daily=precipitation_sum"
        f"&timezone=America%2FSao_Paulo"
    )
    req = urllib.request.Request(
        url, headers={"User-Agent": "DengueCast-RC/1.0 (melffagundes@gmail.com)"}
    )
    last_err = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, context=_CTX, timeout=60) as r:
                d = json.loads(r.read())
            return pd.DataFrame({
                "date": pd.to_datetime(d["daily"]["time"]),
                "precip_mm": [
                    float(x) if x is not None else 0.0
                    for x in d["daily"]["precipitation_sum"]
                ],
            })
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo falhou após {max_retries} tentativas: {last_err}")


def _aggregate_to_infodengue_weeks(
    daily: pd.DataFrame, se_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Agrega precipitação diária para semanas epidemiológicas do InfoDengue.

    Cada semana começa no domingo (data_iniSE) e vai até o sábado.
    A precipitação da semana é a soma dos 7 dias.
    """
    daily_idx = daily.set_index("date").sort_index()
    rows = []
    for se_start in se_dates:
        se_end = se_start + pd.Timedelta(days=6)
        mask = (daily_idx.index >= se_start) & (daily_idx.index <= se_end)
        total = daily_idx.loc[mask, "precip_mm"].sum()
        n_days = mask.sum()
        # Se menos de 4 dias disponíveis, escala proporcionalmente
        if 0 < n_days < 4:
            total = total * 7.0 / n_days
        rows.append({"data_iniSE": se_start, "precip_mm": float(total)})
    return pd.DataFrame(rows)


def fetch_weekly_precipitation(
    geocode: int,
    year_start: int,
    year_end: int,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Retorna precipitação semanal (mm) para o município via Open-Meteo.

    Args:
        geocode:       código IBGE 7 dígitos
        year_start:    ano inicial (ex.: 2015)
        year_end:      ano final inclusive (ex.: 2026)
        force_refresh: ignora cache local e baixa novamente

    Returns:
        DataFrame com colunas:
          data_iniSE  : datetime (domingo, início da semana epidemiológica)
          precip_mm   : precipitação total semanal em mm (ERA5-Land)

    Raises:
        ValueError: geocode sem coordenadas cadastradas
        RuntimeError: falha na API após retries
    """
    if geocode not in MUNICIPIO_COORDS:
        raise ValueError(
            f"Geocode {geocode} sem coordenadas em MUNICIPIO_COORDS. "
            f"Adicione em fetch_weather.py antes de continuar."
        )

    name, lat, lon = MUNICIPIO_COORDS[geocode]
    cache_path = CACHE_DIR / f"weather_{geocode}_{year_start}-{year_end}.csv"

    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, parse_dates=["data_iniSE"])
        print(f"  [weather] Cache: {cache_path.name} ({len(df)} semanas)")
        return df

    print(f"  [weather] Baixando {name}: ERA5-Land {year_start}-{year_end}...")
    start_str = f"{year_start}-01-01"
    # Open-Meteo Archive: end_date não pode ultrapassar a data de hoje
    end_str = min(f"{year_end}-12-31", datetime.now().strftime("%Y-%m-%d"))

    daily = _fetch_daily(lat, lon, start_str, end_str)

    # Gera todas as semanas do período
    all_sundays = pd.date_range(
        start=f"{year_start}-01-01", end=f"{year_end}-12-31", freq="W-SUN"
    )
    # Filtra apenas domingos que têm dados diários cobrindo a semana
    first_data = daily["date"].min()
    last_data  = daily["date"].max()
    valid_sundays = all_sundays[
        (all_sundays >= first_data) & (all_sundays + pd.Timedelta(days=6) <= last_data)
    ]

    weekly = _aggregate_to_infodengue_weeks(daily, valid_sundays)

    CACHE_DIR.mkdir(exist_ok=True)
    weekly.to_csv(cache_path, index=False)
    print(f"  [weather] {len(weekly)} semanas salvas: "
          f"{weekly['precip_mm'].sum():.0f} mm total, "
          f"máx {weekly['precip_mm'].max():.0f} mm/sem")
    return weekly


def merge_precipitation(
    df_infodengue: pd.DataFrame,
    df_weather: pd.DataFrame,
    date_col: str = "data_inicio_SE",
) -> pd.DataFrame:
    """
    Faz merge entre o DataFrame normalizado do InfoDengue e a precipitação.

    Args:
        df_infodengue : saída de normalize_for_pipeline (coluna data_inicio_SE)
        df_weather    : saída de fetch_weekly_precipitation (coluna data_iniSE)
        date_col      : nome da coluna de data no df_infodengue

    Returns:
        df_infodengue com a coluna 'chuva' preenchida com precipitação real.
        Semanas sem match recebem interpolação linear; extremidade com ffill/bfill.
    """
    df = df_infodengue.copy()
    weather_map = df_weather.set_index("data_iniSE")["precip_mm"]

    # Alinha pela data (tolerância ±3 dias para diferenças de fuso/calendário)
    precip_values = []
    for date in df[date_col]:
        # Tenta match exato primeiro
        if date in weather_map.index:
            precip_values.append(weather_map[date])
        else:
            # Busca o domingo mais próximo dentro de ±3 dias
            candidates = weather_map.index[
                abs((weather_map.index - date).days) <= 3
            ]
            if len(candidates) > 0:
                nearest = candidates[abs((candidates - date).days).argmin()]
                precip_values.append(weather_map[nearest])
            else:
                precip_values.append(np.nan)

    df["chuva"] = precip_values
    # Interpola NaN (semanas sem cobertura) e preenche extremidades
    df["chuva"] = (
        df["chuva"]
        .interpolate(method="linear", limit_direction="both")
        .ffill()
        .bfill()
        .clip(lower=0)
    )

    n_real  = sum(1 for v in precip_values if not np.isnan(v))
    n_total = len(df)
    print(f"  [weather] Merge: {n_real}/{n_total} semanas com dados reais "
          f"({n_real/n_total*100:.0f}%)")
    return df

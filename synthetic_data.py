"""
Gerador de série temporal sintética calibrada para imitar o perfil da dengue
em município brasileiro de grande porte (baseado em perfis publicados de
Recife/Fortaleza/Campinas 2015-2024).

Propriedades-alvo:
- Sazonalidade anual forte (pico jan-abr, vale jul-out)
- Surtos multiplicativos a cada 3-5 anos (reflete introdução de novos sorotipos)
- Acoplamento com temperatura com lag 4-8 semanas
- Acoplamento com chuva com lag 2-4 semanas (Aedes precisa de criadouros)
- Ruído de notificação (negativo para baixo, limitado por zero)

NÃO substitui dados reais — serve para validar o pipeline RC e provar que a
arquitetura funciona. Em produção, este módulo é substituído por
`fetch_infodengue.py` que consome a API real.
"""

import numpy as np
import pandas as pd


def generate_synthetic_dengue_series(
    n_years: int = 10,
    start_year: int = 2015,
    base_cases: float = 50.0,
    outbreak_years: tuple = (2016, 2019, 2022, 2024),
    seed: int = 42,
) -> pd.DataFrame:
    """
    Retorna DataFrame com colunas:
        SE (ano-semana ISO formato AAAASS, ex 202513)
        data_inicio_SE (date)
        casos (int, nº de casos notificados na semana)
        tmin (float, °C mínima média semanal)
        tmax (float, °C máxima média semanal)
        umid (float, umidade relativa média semanal %)
        chuva (float, mm acumulado semanal)
    """
    rng = np.random.default_rng(seed)
    n_weeks = n_years * 52

    # --- clima sintético com sazonalidade invertida (chuva no verão) ---
    t = np.arange(n_weeks)
    phase = 2 * np.pi * t / 52

    # Temperatura: pico em jan-fev (semana 4-8), mínimo em jul (semana 28)
    tmin = 22.0 + 4.0 * np.cos(phase - 2 * np.pi * 6 / 52) + rng.normal(0, 1.0, n_weeks)
    tmax = 31.0 + 3.5 * np.cos(phase - 2 * np.pi * 6 / 52) + rng.normal(0, 1.2, n_weeks)

    # Umidade: mais alta no verão chuvoso
    umid = 75.0 + 8.0 * np.cos(phase - 2 * np.pi * 6 / 52) + rng.normal(0, 3.0, n_weeks)
    umid = np.clip(umid, 40, 98)

    # Chuva: forte sazonalidade, intermitente (muitos zeros)
    rain_prob = 0.3 + 0.5 * (np.cos(phase - 2 * np.pi * 6 / 52) + 1) / 2
    chuva = np.where(
        rng.random(n_weeks) < rain_prob,
        rng.gamma(shape=2.0, scale=15.0, size=n_weeks),
        0.0,
    )

    # --- epidemiologia: R(t) função de clima com lag ---
    # lag de 4 semanas em tmin, 3 semanas em chuva
    def lag(x, k):
        y = np.roll(x, k)
        y[:k] = x[:k].mean()
        return y

    tmin_lag = lag(tmin, 4)
    chuva_lag = lag(chuva, 3)

    # R(t) aumenta com tmin > 22°C e chuva moderada
    R = (
        1.0
        + 0.08 * (tmin_lag - 22.0)
        + 0.005 * np.clip(chuva_lag, 0, 60)
        - 0.002 * np.clip(chuva_lag - 60, 0, None)  # chuva muito forte arrasta larvas
    )

    # fator de surto multiplicativo em anos específicos
    outbreak_multiplier = np.ones(n_weeks)
    for yr in outbreak_years:
        idx = (yr - start_year) * 52
        if 0 <= idx < n_weeks:
            # surto dura ~20 semanas em torno do pico sazonal
            bump = np.exp(-((t - (idx + 10)) ** 2) / (2 * 10 ** 2))
            outbreak_multiplier += 4.0 * bump

    # integra casos semana a semana com AR(1)-like crítico
    casos = np.zeros(n_weeks)
    casos[0] = base_cases
    for i in range(1, n_weeks):
        expected = casos[i - 1] * R[i] * outbreak_multiplier[i] * 0.3 + base_cases * 0.7
        # ruído Poisson + componente sazonal
        casos[i] = max(0, rng.poisson(max(expected, 1)))

    # saturação realista (nº de casos notificados não explode infinitamente)
    casos = np.clip(casos, 0, 5000)

    # monta índice de semana epidemiológica
    start = pd.Timestamp(f"{start_year}-01-05")  # primeira segunda-feira útil
    data_inicio_SE = pd.date_range(start=start, periods=n_weeks, freq="7D")

    df = pd.DataFrame({
        "data_inicio_SE": data_inicio_SE,
        "SE": [int(d.strftime("%G%V")) for d in data_inicio_SE],
        "casos": casos.astype(int),
        "tmin": tmin,
        "tmax": tmax,
        "umid": umid,
        "chuva": chuva,
    })
    return df


if __name__ == "__main__":
    df = generate_synthetic_dengue_series(n_years=10, start_year=2015)
    print(df.head(10))
    print("\n--- Resumo ---")
    print(df.describe().round(2))
    print(f"\nTotal de semanas: {len(df)}")
    print(f"Total de casos: {df['casos'].sum():,}")
    print(f"Pico máximo: {df['casos'].max()}")
    df.to_csv("synthetic_dengue_municipality.csv", index=False)
    print("\nSalvo em synthetic_dengue_municipality.csv")

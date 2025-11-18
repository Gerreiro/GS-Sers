"""
Dependências:
- numpy
- pandas
- matplotlib

"""

import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========== CONFIGURAÇÕES (ajuste conforme necessário) ===========
DAYS = 30
START_DATE = datetime(2025, 10, 1)
PRICE_PER_KWH = 1.0          # R$/kWh (ajuste para sua tarifa real)
EMISSION_FACTOR = 0.1        # kgCO2 / kWh (ajuste conforme inventário)
PV_CAPACITY_KW = 8.0        # kW pico instalado
PV_SELF_CONSUMP = 0.6       # fração de geração consumida localmente (apenas informativo)
BATTERY_KWH = 10.0          # kWh de bateria (não modelada dinamicamente aqui)
OUTPUT_DIR = './output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Seed para reprodutibilidade
rng = np.random.default_rng(42)

# =========== GERAÇÃO DO PERFIL HORÁRIO ===========
hours = DAYS * 24
hours_index = [START_DATE + timedelta(hours=i) for i in range(hours)]
df = pd.DataFrame(index=hours_index)
df.index.name = 'timestamp'

# 1) Iluminação (kW) - ligada no expediente 08:00-18:00
df['lighting_kw'] = [ (2.0 + 0.3*rng.normal()) if 8 <= t.hour < 18 else 0.05 for t in df.index ]

# 2) HVAC (kW) - maior no expediente, pequena sazonalidade e ruído
df['hvac_kw'] = [ (3.0 + 0.5*np.sin(t.timetuple().tm_yday/365*2*np.pi) + 0.4*rng.normal()) if 7 <= t.hour < 19 else 0.2 for t in df.index ]

# 3) Plug loads (kW) - computadores, impressoras 07:00-19:00
df['plugs_kw'] = [ (1.8 + 0.4*rng.normal()) if 7 <= t.hour < 19 else 0.1 for t in df.index ]

# 4) Standby (kW) - equipamentos sempre ligados
df['standby_kw'] = 0.3 + 0.02*rng.normal(size=hours)

# 5) Cargas flexíveis (kW) - podem ser deslocadas para janela PV
# assumimos um padrão base e reduzimos à noite
df['flex_kw'] = [ (1.0 + 0.2*rng.normal()) for _ in df.index ]
mask_night = (pd.Index(df.index).hour >= 20) | (pd.Index(df.index).hour < 6)
df.loc[mask_night, 'flex_kw'] *= 0.4

# Demanda total horária (kW)
df['demand_kw'] = df[['lighting_kw','hvac_kw','plugs_kw','standby_kw','flex_kw']].sum(axis=1)

# =========== GERAÇÃO PV SIMPLIFICADA ===========
# Curva senoidal diária com pico ao meio-dia e variação por nuvens

def pv_generation_for_hour(dt, capacity, rng_local):
    hour = dt.hour + dt.minute/60
    if hour < 6 or hour > 18:
        return 0.0
    # leve sazonalidade
    day_factor = 0.9 + 0.1*np.cos(dt.timetuple().tm_yday/365*2*np.pi)
    gen = capacity * day_factor * max(0, np.sin((hour-6)/12*np.pi))
    # variabilidade por nuvens
    gen *= (0.85 + 0.3*rng_local.random())
    return gen

pv_vals = [pv_generation_for_hour(t, PV_CAPACITY_KW, rng) for t in df.index]
df['pv_gen_kw'] = pv_vals

# =========== BALANCEAMENTO (sem bateria) ===========
df['net_grid_kw_no_batt'] = (df['demand_kw'] - df['pv_gen_kw']).clip(lower=0.0)
df['curta_excess_kw_no_batt'] = (df['pv_gen_kw'] - df['demand_kw']).clip(lower=0.0)

# =========== OTIMIZAÇÃO 1: Auto-standby (redução de standby fora do expediente) ===========
df_opt = df.copy()
mask_afterhours = (df_opt.index.hour >= 18) | (df_opt.index.hour < 7)
# reduz standby para 30% do atual fora do expediente
df_opt.loc[mask_afterhours, 'standby_kw'] *= 0.3
# recalcula demanda e balanceamento
df_opt['demand_kw'] = df_opt[['lighting_kw','hvac_kw','plugs_kw','standby_kw','flex_kw']].sum(axis=1)
df_opt['net_grid_kw_no_batt'] = (df_opt['demand_kw'] - df_opt['pv_gen_kw']).clip(lower=0.0)
df_opt['curta_excess_kw_no_batt'] = (df_opt['pv_gen_kw'] - df_opt['demand_kw']).clip(lower=0.0)

# =========== OTIMIZAÇÃO 2: Shift de cargas flexíveis
# desloca parte da energia flexível de horas fora de janela PV para janela PV (09:00-15:00)
df_shift = df_opt.copy()
mask_pv_window = (df_shift.index.hour >= 9) & (df_shift.index.hour < 15)
source_mask = ((df_shift.index.hour >= 0) & (df_shift.index.hour < 6)) | ((df_shift.index.hour >= 18) & (df_shift.index.hour < 24))
# quantidade total deslocável (70% das cargas flexíveis nas horas fonte)
shift_ratio = 0.7
available_to_shift = shift_ratio * df_shift.loc[source_mask, 'flex_kw'].sum()
pv_window_hours = df_shift.loc[mask_pv_window].shape[0]
if pv_window_hours > 0:
    add_per_hour = available_to_shift / pv_window_hours
    # reduz proporcionalmente nas horas fonte
    total_source = df_shift.loc[source_mask, 'flex_kw'].sum()
    if total_source > 0:
        reduction_factor = (shift_ratio * df_shift.loc[source_mask, 'flex_kw']) / df_shift.loc[source_mask, 'flex_kw'].sum()
        df_shift.loc[source_mask, 'flex_kw'] *= (1 - shift_ratio)
    # adiciona energia deslocada uniformemente na janela PV
    df_shift.loc[mask_pv_window, 'flex_kw'] += add_per_hour

# recalcula demanda e balanceamento
df_shift['demand_kw'] = df_shift[['lighting_kw','hvac_kw','plugs_kw','standby_kw','flex_kw']].sum(axis=1)
df_shift['net_grid_kw_no_batt'] = (df_shift['demand_kw'] - df_shift['pv_gen_kw']).clip(lower=0.0)
df_shift['curta_excess_kw_no_batt'] = (df_shift['pv_gen_kw'] - df_shift['demand_kw']).clip(lower=0.0)

# =========== RESUMO E MÉTRICAS ===========
summary = {}
for name, table in [('Baseline', df), ('After_AutoStandby', df_opt), ('After_ShiftFlex', df_shift)]:
    total_kwh = table['demand_kw'].sum()
    grid_kwh = table['net_grid_kw_no_batt'].sum()
    pv_gen_kwh = table['pv_gen_kw'].sum()
    curtailed_kwh = table['curta_excess_kw_no_batt'].sum()
    standby_kwh = table['standby_kw'].sum()
    flex_kwh = table['flex_kw'].sum()
    summary[name] = {
        'total_kwh': total_kwh,
        'grid_kwh': grid_kwh,
        'pv_gen_kwh': pv_gen_kwh,
        'curtailed_kwh': curtailed_kwh,
        'standby_kwh': standby_kwh,
        'flex_kwh': flex_kwh,
        'cost_R$': grid_kwh * PRICE_PER_KWH,
        'co2_kg': grid_kwh * EMISSION_FACTOR
    }

summary_df = pd.DataFrame(summary).T
summary_df = summary_df[['total_kwh','grid_kwh','pv_gen_kwh','curtailed_kwh','standby_kwh','flex_kwh','cost_R$','co2_kg']]
summary_df = summary_df.round(2)

# ganhos
baseline_grid = summary['Baseline']['grid_kwh']
auto_grid = summary['After_AutoStandby']['grid_kwh']
shift_grid = summary['After_ShiftFlex']['grid_kwh']

gain_auto_kwh = baseline_grid - auto_grid
gain_shift_kwh = baseline_grid - shift_grid
gain_auto_pct = gain_auto_kwh / baseline_grid * 100 if baseline_grid else 0
gain_shift_pct = gain_shift_kwh / baseline_grid * 100 if baseline_grid else 0

# =========== SALVA CSV (cenário otimizado) ===========
out_csv = os.path.join(OUTPUT_DIR, 'consumo_energia_simulado_optimizado.csv')
df_shift.to_csv(out_csv, index=True)

# =========== PLOTS ===========
plt.figure(figsize=(10,4))
# soma diária aproximada (kWh por dia)
pd.Series(df['demand_kw'].values, index=df.index).resample('D').sum().plot(label='Baseline total kWh/day')
pd.Series(df_shift['demand_kw'].values, index=df_shift.index).resample('D').sum().plot(label='Optimized total kWh/day (standby+shift)')
plt.ylabel('kWh por dia (aprox)')
plt.legend()
plt.tight_layout()
plt.show()

# perfil horário médio
daily_profile = pd.DataFrame({
    'baseline_avg_kw': df['demand_kw'].groupby(df.index.hour).mean(),
    'optimized_avg_kw': df_shift['demand_kw'].groupby(df_shift.index.hour).mean(),
    'pv_avg_kw': df['pv_gen_kw'].groupby(df.index.hour).mean()
})

plt.figure(figsize=(10,4))
daily_profile.plot()
plt.ylabel('kW (média horária)')
plt.title('Perfil horário médio ({} dias)'.format(DAYS))
plt.tight_layout()
plt.show()


# =========== INFORMAÇÕES PARA O USUÁRIO ===========
print('\nCSV salvo em:', out_csv)
print('Ganho Auto-Standby: {:.2f} kWh ({:.2f} %)'.format(gain_auto_kwh, gain_auto_pct))
print('Ganho Shift-Flex: {:.2f} kWh ({:.2f} %)'.format(gain_shift_kwh, gain_shift_pct))
print('\nAjuste as variáveis no topo do arquivo (PRICE_PER_KWH, PV_CAPACITY_KW, EMISSION_FACTOR, START_DATE) e rode novamente para resultados personalizados.')


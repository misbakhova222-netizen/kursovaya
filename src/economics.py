"""Экономика по методике из задания (раздел 5). Запуск: python src/economics.py
ВАЖНО: цены в configs/economics.yaml — ПРИМЕР из методички. Замените на свои (с источником и датой), числа в отчёте возьмите из reports/economics_*.csv"""
import itertools, yaml
import pandas as pd
from pathlib import Path

c = yaml.safe_load(open("configs/economics.yaml"))


def calc(p):
    capex = sum(p["capex"].values())
    dep = capex / p["life_years"]
    el = p["power_kw"] * p["hours_per_year"] * p["tariff_rub_kwh"]
    maint = capex * p["maintenance_share"]
    staff = p["fte"] * p["salary_month"] * 12 * (1 + p["social_rate"])
    opex = dep + el + maint + staff + p["internet_backup"] + p["cloud_local"]
    tco = capex + p["horizon_years"] * opex
    c_inf = (opex + p["train_cost"]) / p["queries_per_year"]
    q_star = opex / (p["api_price_rub"] - p["var_cost_local"])
    return {"CAPEX": capex, "OPEX_year": opex, "TCO": tco, "C_inf_rub": c_inf, "Q_breakeven": q_star,
            "amortization": dep, "electricity": el, "maintenance": maint, "staff": staff}


base = calc(c)
print("БАЗОВЫЙ СЦЕНАРИЙ"); [print(f"  {k}: {v:,.2f}") for k, v in base.items()]
rows = []
def scen(name, mod):
    p = yaml.safe_load(open("configs/economics.yaml")); mod(p); r = calc(p); r["scenario"] = name; rows.append(r)
for k in (0.5, 1, 2): scen(f"нагрузка x{k}", lambda p, k=k: p.update(queries_per_year=p["queries_per_year"] * k))
for k in (0.7, 1.3): scen(f"тариф э/э x{k}", lambda p, k=k: p.update(tariff_rub_kwh=p["tariff_rub_kwh"] * k))
for k in (0.7, 1.3): scen(f"сопровождение x{k}", lambda p, k=k: p.update(salary_month=p["salary_month"] * k))
for k in (0.7, 1.3): scen(f"цена API x{k}", lambda p, k=k: p.update(api_price_rub=p["api_price_rub"] * k))
for y in (2, 3, 5): scen(f"срок службы {y} г.", lambda p, y=y: p.update(life_years=y))
sens = pd.DataFrame(rows)[["scenario", "CAPEX", "OPEX_year", "TCO", "C_inf_rub", "Q_breakeven"]]
Path("reports").mkdir(exist_ok=True)
sens.to_csv("reports/economics_sensitivity.csv", index=False, float_format="%.2f")
pd.DataFrame([base]).T.rename(columns={0: "value"}).to_csv("reports/economics_base.csv", float_format="%.2f")
print(sens.round(2).to_string(index=False))
# экономический эффект (учебный сценарий): снижение ошибки прогноза -> меньше потерь
e = c["effect"]
loss_before = e["annual_sales_rub"] * e["loss_share_per_wape_pp"] * e["wape_before_pp"]
loss_after = e["annual_sales_rub"] * e["loss_share_per_wape_pp"] * e["wape_after_pp"]
d_profit = loss_before - loss_after
print(f"\nΔProfit/год = {d_profit:,.0f} руб.; Окупаемость = {base['CAPEX'] / (d_profit - base['OPEX_year']):.2f} лет" if d_profit > base["OPEX_year"]
      else f"\nΔProfit/год = {d_profit:,.0f} руб. < OPEX: при таких допущениях проект не окупается — это тоже корректный вывод")

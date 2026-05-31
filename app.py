"""
共享单车出行与绿色生活方式 —— 数据挖掘分析系统
Flask + ECharts Web 应用
运行: python app.py → http://localhost:5000
"""

import csv
import os
import random
from collections import defaultdict
from flask import Flask, jsonify, send_from_directory

app = Flask(__name__)

# ── 路径 ──────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "bike+sharing+dataset")
STATIC = os.path.join(BASE, "static")

# ── 常量 ──────────────────────────────────────────────
SEASON = {"1": "春", "2": "夏", "3": "秋", "4": "冬"}
WEATHER = {"1": "晴/少云", "2": "雾/阴", "3": "小雪/雨", "4": "大雨/冰雹"}
AVG_KM = 3.5
CAR_CO2 = 120       # g/km
BUS_CO2 = 80        # g/km
TREE_CO2 = 22000    # g/year


# ── 工具函数 ──────────────────────────────────────────
def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fl(v, d=0.0):
    try: return float(v)
    except: return d


def it(v, d=0):
    try: return int(v)
    except: return d


day = load("day.csv")
hour = load("hour.csv")


# ── 任务一：工作日 vs 节假日 ─────────────────────────
def task1():
    wd, nwd = [], []
    for r in day:
        (wd if r["workingday"] == "1" else nwd).append(it(r["cnt"]))

    hw, hn = defaultdict(list), defaultdict(list)
    hwr, hnr = defaultdict(list), defaultdict(list)
    hwc, hnc = defaultdict(list), defaultdict(list)
    for r in hour:
        h = it(r["hr"])
        c, reg, cas = it(r["cnt"]), it(r["registered"]), it(r["casual"])
        if r["workingday"] == "1":
            hw[h].append(c); hwr[h].append(reg); hwc[h].append(cas)
        else:
            hn[h].append(c); hnr[h].append(reg); hnc[h].append(cas)

    avg = lambda d: [round(sum(d[h]) / len(d[h]), 1) if d[h] else 0 for h in range(24)]

    return {
        "workday_mean": round(sum(wd) / len(wd)),
        "nonworkday_mean": round(sum(nwd) / len(nwd)),
        "workday_count": len(wd),
        "nonworkday_count": len(nwd),
        "hours": list(range(24)),
        "hourly_cnt_work": avg(hw), "hourly_cnt_nonwork": avg(hn),
        "hourly_reg_work": avg(hwr), "hourly_reg_nonwork": avg(hnr),
        "hourly_cas_work": avg(hwc), "hourly_cas_nonwork": avg(hnc),
    }


# ── 任务二：回归分析 ─────────────────────────────────
def task2():
    fields = ["temp", "atemp", "hum", "windspeed", "weathersit", "season", "cnt"]
    D = {f: [fl(r[f]) for r in day] for f in fields}
    n = len(day)

    def corr(x, y):
        mx, my = sum(x) / n, sum(y) / n
        num = sum((a - mx) * (b - my) for a, b in zip(x, y))
        dx = sum((a - mx) ** 2 for a in x) ** .5
        dy = sum((b - my) ** 2 for b in y) ** .5
        return round(num / (dx * dy), 3) if dx * dy > 0 else 0

    mat = [[corr(D[f1], D[f2]) for f2 in fields] for f1 in fields]
    scatter = [[round(fl(r["temp"]) * 41, 1), it(r["cnt"])] for r in day]

    wc = defaultdict(list)
    for r in day:
        wc[WEATHER.get(r["weathersit"], "?")].append(it(r["cnt"]))
    sc = defaultdict(list)
    for r in day:
        sc[SEASON.get(r["season"], "?")].append(it(r["cnt"]))

    return {
        "corr_matrix": mat,
        "corr_labels": ["温度", "体感温度", "湿度", "风速", "天气", "季节", "骑行量"],
        "temp_scatter": scatter,
        "weather_labels": list(wc.keys()),
        "weather_means": [round(sum(v) / len(v)) for v in wc.values()],
        "season_labels": ["春", "夏", "秋", "冬"],
        "season_means": [round(sum(sc[s]) / len(sc[s])) for s in ["春", "夏", "秋", "冬"]],
    }


# ── 任务三：聚类分析 ─────────────────────────────────
def task3():
    def profiles(day_dict):
        out = {}
        for d, hrs in day_dict.items():
            t = sum(hrs.values())
            if t > 0:
                out[d] = [hrs.get(h, 0) / t for h in range(24)]
        return out

    cas_d, reg_d = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for r in hour:
        d, h = r["dteday"], it(r["hr"])
        cas_d[d][h] += it(r["casual"])
        reg_d[d][h] += it(r["registered"])

    cas_p, reg_p = profiles(cas_d), profiles(reg_d)

    random.seed(42)

    def kmeans(data, k=3, iters=20):
        vecs = list(data.values())
        n, dim = len(vecs), len(vecs[0])
        centers = [vecs[i][:] for i in random.sample(range(n), k)]

        for _ in range(iters):
            cl = [[] for _ in range(k)]
            for i, v in enumerate(vecs):
                ds = [sum((v[j] - c[j]) ** 2 for j in range(dim)) ** .5 for c in centers]
                cl[ds.index(min(ds))].append(i)
            centers = [
                [sum(vecs[i][j] for i in c) / len(c) for j in range(dim)] if c else [0] * dim
                for c in cl
            ]

        labels = []
        for v in vecs:
            ds = [sum((v[j] - c[j]) ** 2 for j in range(dim)) ** .5 for c in centers]
            labels.append(ds.index(min(ds)))

        return centers, [labels.count(i) for i in range(k)]

    cc, cs = kmeans(cas_p, 3)
    rc, rs = kmeans(reg_p, 3)

    return {
        "hours": list(range(24)),
        "casual_centers": [[round(x, 4) for x in c] for c in cc],
        "casual_sizes": cs,
        "registered_centers": [[round(x, 4) for x in c] for c in rc],
        "registered_sizes": rs,
    }


# ── 任务四：碳减排估算 ───────────────────────────────
def task4():
    total = sum(it(r["cnt"]) for r in day)
    co2_car = total * AVG_KM * CAR_CO2 / 1000
    co2_bus = total * AVG_KM * BUS_CO2 / 1000

    m_cnt, m_co2 = defaultdict(int), defaultdict(float)
    s_co2 = defaultdict(float)
    for r in day:
        mo = r["dteday"][:7]
        c = it(r["cnt"])
        m_cnt[mo] += c
        m_co2[mo] += c * AVG_KM * CAR_CO2 / 1000
        s_co2[SEASON.get(r["season"], "?")] += c * AVG_KM * CAR_CO2 / 1000

    months = sorted(m_cnt)

    return {
        "total_trips": total,
        "co2_car_ton": round(co2_car / 1000, 1),
        "co2_bus_ton": round(co2_bus / 1000, 1),
        "trees_car": round(co2_car / (TREE_CO2 / 1000)),
        "months": months,
        "monthly_trips": [m_cnt[m] for m in months],
        "monthly_co2": [round(m_co2[m], 1) for m in months],
        "season_labels": ["春", "夏", "秋", "冬"],
        "season_co2": [round(s_co2[s], 1) for s in ["春", "夏", "秋", "冬"]],
    }


# ── 预计算 ───────────────────────────────────────────
T1, T2, T3, T4 = task1(), task2(), task3(), task4()


# ── 路由 ─────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.route("/api/t1")
def api1(): return jsonify(T1)


@app.route("/api/t2")
def api2(): return jsonify(T2)


@app.route("/api/t3")
def api3(): return jsonify(T3)


@app.route("/api/t4")
def api4(): return jsonify(T4)


if __name__ == "__main__":
    print("\n  共享单车数据挖掘分析系统")
    print("  http://localhost:5000\n")
    app.run(debug=False, host="0.0.0.0", port=5000)

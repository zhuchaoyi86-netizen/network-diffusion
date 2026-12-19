#!/usr/bin/env python3
"""
sis.py —— 阶段四/五：SIS 模型实现与三组仿真实验

模型（与课程方案一致）：
- 状态：S（非活跃）/ I（活跃）。
- 非活跃节点 i 在 t 时刻有 m_i(t) 个活跃邻居，则以概率 1-(1-β)^{m_i(t)} 变为活跃；
- 活跃节点以概率 γ 恢复为非活跃；
- 同步更新：先按旧状态算出全部节点的下一状态，再统一写入（不边算边覆盖）。
- 每个时间步记录活跃节点数 I(t) 与活跃比例 ρ(t)=I(t)/N。
- 末期平均活跃比例 = 最后 50 个时间步的平均 ρ（T=200）。
- 传播消失：连续 10 个时间步无活跃节点。由于“0 个活跃节点”是吸收态，
  一旦 I(t)=0 就永远不会恢复，因此本实现把首次出现 I(t)=0 之后全部记为 0，
  并记录 extinct_step（首次为 0 的时间步）；这与“连续 10 步为 0”等价。
- 初始活跃节点：I0=40，从网络节点中无放回随机抽取（固定种子可复现）。

实验：
- 实验一：固定 γ=0.20，扫描 β=0.01..0.20（步长 0.01），真实 LCC，每组 50 次；
- 实验二：固定 β=实验一选出的代表值，扫描 γ=0.05..0.50（步长 0.05），真实 LCC，每组 50 次；
- 实验三：固定 β=代表值、γ=0.20，真实 LCC 与 ER 随机网络对照，各 50 次。
  其中 ER 网络每次重复都用随机种子重新生成一个（N=2407，p=<k>/(N-1)），
  这样 50 次重复同时覆盖了初始节点与 ER 网络结构的随机性。

输出（results/tables/）：
- exp1_runs.csv / exp1_summary.csv / exp1_curves.csv
- exp2_runs.csv / exp2_summary.csv / exp2_curves.csv
- exp3_runs.csv / exp3_summary.csv / exp3_curves.csv
- sis_single_run.csv（--single 模式的单次仿真示例）
- config/sis_params.json（参数设置与随机种子说明）
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
CONFIG_DIR = BASE_DIR / "config"

# ---------------- 全局参数（方案第六节） ----------------
SEED = 20261203          # 主随机种子
I0 = 40                  # 初始活跃节点数
T_STEPS = 200            # 仿真步数
R = 50                   # 每组重复次数
GAMMA_FIXED = 0.20       # 实验一固定的恢复概率
BETAS = [round(0.01 * i, 2) for i in range(1, 21)]   # 0.01..0.20
GAMMAS = [round(0.05 * i, 2) for i in range(1, 11)]  # 0.05..0.50
FINAL_WINDOW = 50        # 末期平均取最后 50 步


# ---------------- 网络与模型 ----------------
def load_real_lcc() -> tuple[np.ndarray, int]:
    """读取阶段三 edges.csv 中位于最大连通分量内的边，返回 (edges, n)。"""
    with (DATA_DIR / "edges.csv").open(encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    node_idx: dict[int, int] = {}
    pairs: list[tuple[int, int]] = []
    for r in rows:
        if r["in_lcc"] != "1":
            continue
        a, b = int(r["user_a"]), int(r["user_b"])
        for u in (a, b):
            if u not in node_idx:
                node_idx[u] = len(node_idx)
        pairs.append((node_idx[a], node_idx[b]))
    edges = np.array(pairs, dtype=np.int32)
    return edges, len(node_idx)


def gen_er(n: int, p: float, seed: int) -> np.ndarray:
    """生成 ER 随机网络（简单无向图）：任意两点以概率 p 连边。"""
    rng = np.random.default_rng(seed)
    mask = np.triu(rng.random((n, n)) < p, 1)
    eu, ev = np.nonzero(mask)
    return np.column_stack([eu, ev]).astype(np.int32)


def largest_component_share(n: int, edges: np.ndarray) -> float:
    """用并查集计算最大连通分量节点占比（用于描述 ER 网络的碎片化程度）。"""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[ru] = rv
    from collections import Counter
    sizes = Counter(find(i) for i in range(n))
    return max(sizes.values()) / n if sizes else 0.0


def sis_run(
    n: int,
    edges: np.ndarray,
    beta: float,
    gamma: float,
    i0: int,
    t_steps: int,
    seed: int,
    *, initial=None,
):
    """执行一次 SIS 仿真。

    返回：
        counts: 长度 T 的数组，counts[t] = I(t)（传播消失后保持 0）
        extinct_step: 首次出现 I(t)=0 的时间步；未消失为 -1
    """
    if not (0 <= beta <= 1 and 0 <= gamma <= 1):
        raise ValueError("beta and gamma must be probabilities in [0, 1]")
    if n < 1 or not 0 <= i0 <= n or t_steps < 1:
        raise ValueError("Require n >= 1, 0 <= i0 <= n and t_steps >= 1")
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=np.int8)
    if initial is None:
        initial = rng.choice(n, size=i0, replace=False)
    else:
        initial = np.asarray(initial)
        if (initial.shape != (i0,) or initial.dtype.kind not in "iu"
                or np.unique(initial).size != i0 or np.any(initial < 0) or np.any(initial >= n)):
            raise ValueError("Expected i0 distinct node indices in [0, n)")
    state[initial] = 1

    eu, ev = edges[:, 0], edges[:, 1]
    counts = np.zeros(t_steps, dtype=np.int32)
    extinct_step = -1

    for t in range(t_steps):
        counts[t] = int(state.sum())
        if counts[t] == 0:          # 吸收态：之后永远为 0
            extinct_step = t
            break

        infected = state.astype(bool)
        # 每个节点的活跃邻居数：从两端分别累计
        n_inf = np.bincount(eu[infected[ev]], minlength=n) + \
                np.bincount(ev[infected[eu]], minlength=n)
        p_inf = 1.0 - (1.0 - beta) ** n_inf

        # 同步更新：先算新状态，再整体赋值
        new_state = state.copy()
        new_state[(state == 0) & (rng.random(n) < p_inf)] = 1
        new_state[(state == 1) & (rng.random(n) < gamma)] = 0
        state = new_state

    return counts, extinct_step


# ---------------- 结果记录 ----------------
def _write_runs(path: Path, runs: list[dict], base_cols: list[str]) -> None:
    """把逐时间步仿真结果写成 CSV（每次仿真每个时间步一行）。"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(base_cols + ["timestep", "infected_count", "infected_ratio", "extinction_flag"])
        for run in runs:
            counts = run["counts"]
            for t, c in enumerate(counts):
                w.writerow([run.get(k, "") for k in base_cols] +
                           [t, int(c), f"{c / run['n']:.6f}", int(run["extinct_step"] >= 0)])


def _curve_table(runs_by_group: dict, groups: list) -> list[dict]:
    """按参数组聚合多次重复的曲线（均值/标准差）。"""
    out = []
    for g in groups:
        arr = np.array([r["counts"] for r in runs_by_group[g]])
        mean_curve = arr.mean(axis=0)
        sd_curve = arr.std(axis=0, ddof=1)
        for t in range(T_STEPS):
            out.append({"group": g, "timestep": t,
                        "mean_ratio": mean_curve[t] / runs_by_group[g][0]["n"],
                        "sd_ratio": sd_curve[t] / runs_by_group[g][0]["n"]})
    return out


def _summary_rows(runs: list[dict], keys: list[str]) -> list[dict]:
    """按参数组聚合末期指标。"""
    by = defaultdict(list)
    for r in runs:
        by[tuple(r[k] for k in keys)].append(r)
    rows = []
    for g, rs in sorted(by.items()):
        finals = np.array([r["final_mean"] for r in rs])
        peaks = np.array([r["peak"] for r in rs])
        ext = np.array([r["extinct_step"] >= 0 for r in rs])
        row = {k: v for k, v in zip(keys, g)}
        row.update({
            "replicates": len(rs),
            "end_mean": float(finals.mean()),
            "end_sd": float(finals.std(ddof=1)),
            "end_min": float(finals.min()),
            "end_max": float(finals.max()),
            "peak_mean": float(peaks.mean()),
            "extinction_rate": float(ext.mean()),
        })
        rows.append(row)
    return rows


# ---------------- 三组实验 ----------------
def run_exp1(edges_lcc: np.ndarray, n: int) -> list[dict]:
    runs = []
    for bi, beta in enumerate(BETAS, 1):
        for rep in range(R):
            seed = SEED + 10_000 + bi * 100 + rep
            counts, extinct = sis_run(n, edges_lcc, beta, GAMMA_FIXED, I0, T_STEPS, seed)
            runs.append(dict(beta=beta, replicate=rep, seed=seed, n=n, beta_value=beta,
                             counts=counts, extinct_step=extinct,
                             final_mean=float(counts[-FINAL_WINDOW:].mean() / n),
                             peak=float(counts.max() / n)))
        print(f"  实验一 β={beta:.2f} 完成")
    return runs


def run_exp2(edges_lcc: np.ndarray, n: int, beta_rep: float) -> list[dict]:
    runs = []
    for gi, gamma in enumerate(GAMMAS, 1):
        for rep in range(R):
            seed = SEED + 100_000 + gi * 100 + rep
            counts, extinct = sis_run(n, edges_lcc, beta_rep, gamma, I0, T_STEPS, seed)
            runs.append(dict(beta=beta_rep, gamma=gamma, replicate=rep, seed=seed, n=n,
                             counts=counts, extinct_step=extinct,
                             final_mean=float(counts[-FINAL_WINDOW:].mean() / n),
                             peak=float(counts.max() / n)))
        print(f"  实验二 γ={gamma:.2f} 完成")
    return runs


def run_exp3(edges_lcc: np.ndarray, n: int, beta_rep: float, p_er: float) -> list[dict]:
    runs = []
    for rep in range(R):
        # 真实网络 LCC
        seed_real = SEED + 300_000 + rep
        counts, extinct = sis_run(n, edges_lcc, beta_rep, GAMMA_FIXED, I0, T_STEPS, seed_real)
        runs.append(dict(network_type="real_lcc", beta=beta_rep, gamma=GAMMA_FIXED,
                         replicate=rep, seed=seed_real, n=n, counts=counts,
                         extinct_step=extinct,
                         final_mean=float(counts[-FINAL_WINDOW:].mean() / n),
                         peak=float(counts.max() / n)))
        # ER 随机网络（每重复重新生成）
        seed_net = SEED + 400_000 + rep
        er_edges = gen_er(n, p_er, seed_net)
        seed_sim = SEED + 500_000 + rep
        counts, extinct = sis_run(n, er_edges, beta_rep, GAMMA_FIXED, I0, T_STEPS, seed_sim)
        runs.append(dict(network_type="er", beta=beta_rep, gamma=GAMMA_FIXED,
                         replicate=rep, seed=seed_sim, n=n, counts=counts,
                         extinct_step=extinct,
                         final_mean=float(counts[-FINAL_WINDOW:].mean() / n),
                         peak=float(counts.max() / n),
                         er_edges=int(len(er_edges)),
                         er_lcc_share=largest_component_share(n, er_edges)))
        print(f"  实验三 重复 {rep + 1}/{R} 完成")
    return runs


def choose_beta_rep(summary: list[dict]) -> tuple[float, str]:
    """从实验一结果中选取实验二的代表性 β。

    规则：在末期活跃比例处于 (0.05, 0.95) 的 β 中，选最接近 0.50 的一个
    （既有非零持续传播，又没有让网络迅速接近全部活跃）。
    """
    cand = [r for r in summary if 0.05 < r["end_mean"] < 0.95]
    pool = cand if cand else summary
    best = min(pool, key=lambda r: abs(r["end_mean"] - 0.50))
    reason = (f"实验一中 β={best['beta']:.2f} 的末期平均活跃比例 {best['end_mean']:.3f} "
              f"最接近 0.50（非零持续传播、未迅速全活跃）")
    return best["beta"], reason


# ---------------- 主流程 ----------------
def save_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true", help="只运行单次仿真示例（阶段四演示）")
    ap.add_argument("--beta-single", type=float, default=0.15)
    ap.add_argument("--gamma-single", type=float, default=0.20)
    args = ap.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    edges_lcc, n = load_real_lcc()
    p_er = 2 * len(edges_lcc) / (n * (n - 1))
    print(f"真实 LCC：N={n}，M={len(edges_lcc)}，<k>={2 * len(edges_lcc) / n:.4f}，"
          f"ER 参数 p=<k>/(N-1)={p_er:.9f}")

    # 阶段四：单次仿真示例
    if args.single:
        seed = SEED + 999
        counts, extinct = sis_run(n, edges_lcc, args.beta_single, args.gamma_single, I0, T_STEPS, seed)
        rows = [{"timestep": t, "infected_count": int(c), "infected_ratio": f"{c / n:.6f}"}
                for t, c in enumerate(counts)]
        save_csv(TABLES_DIR / "sis_single_run.csv", rows,
                 ["timestep", "infected_count", "infected_ratio"])
        print(f"单次仿真：β={args.beta_single}, γ={args.gamma_single}, seed={seed}, "
              f"末期平均活跃比例={counts[-FINAL_WINDOW:].mean() / n:.4f}, "
              f"传播消失={'是' if extinct >= 0 else '否'}")
        return

    # 阶段五：三组实验
    t0 = time.time()
    print("实验一：β 扫描（固定 γ=0.20）…")
    exp1 = run_exp1(edges_lcc, n)
    exp1_summary = _summary_rows(exp1, ["beta"])
    save_csv(TABLES_DIR / "exp1_summary.csv", exp1_summary,
             ["beta", "replicates", "end_mean", "end_sd", "end_min", "end_max",
              "peak_mean", "extinction_rate"])

    beta_rep, reason = choose_beta_rep(exp1_summary)
    print(f"实验二代表性 β = {beta_rep:.2f}（{reason}）")

    print("实验二：γ 扫描（固定 β=代表值）…")
    exp2 = run_exp2(edges_lcc, n, beta_rep)
    exp2_summary = _summary_rows(exp2, ["beta", "gamma"])
    save_csv(TABLES_DIR / "exp2_summary.csv", exp2_summary,
             ["beta", "gamma", "replicates", "end_mean", "end_sd", "end_min", "end_max",
              "peak_mean", "extinction_rate"])

    print("实验三：真实 LCC vs ER 网络…")
    exp3 = run_exp3(edges_lcc, n, beta_rep, p_er)
    exp3_summary = _summary_rows(exp3, ["network_type", "beta", "gamma"])
    save_csv(TABLES_DIR / "exp3_summary.csv", exp3_summary,
             ["network_type", "beta", "gamma", "replicates", "end_mean", "end_sd",
              "end_min", "end_max", "peak_mean", "extinction_rate"])

    # 逐时间步数据（便于复现与作图）
    _write_runs(TABLES_DIR / "exp1_runs.csv", exp1, ["beta"])
    _write_runs(TABLES_DIR / "exp2_runs.csv", exp2, ["beta", "gamma"])
    _write_runs(TABLES_DIR / "exp3_runs.csv", exp3, ["network_type", "beta", "gamma"])

    # 聚合曲线（均值/标准差）
    for name, runs, key, groups in [
        ("exp1_curves.csv", exp1, "beta", BETAS),
        ("exp2_curves.csv", exp2, "gamma", GAMMAS),
        ("exp3_curves.csv", exp3, "network_type", ["real_lcc", "er"]),
    ]:
        grouped = defaultdict(list)
        for r in runs:
            grouped[r[key]].append(r)
        rows = _curve_table(grouped, groups)
        save_csv(TABLES_DIR / name, rows, ["group", "timestep", "mean_ratio", "sd_ratio"])

    # 参数设置文件
    config = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "network_real": {"type": "real_lcc", "N": n, "M": len(edges_lcc),
                         "avg_degree": 2 * len(edges_lcc) / n},
        "network_er": {"type": "ER", "N": n, "p": p_er,
                       "note": "每次重复重新生成一个 ER 网络"},
        "I0": I0, "T": T_STEPS, "repetitions": R, "final_window": FINAL_WINDOW,
        "experiment1": {"fixed_gamma": GAMMA_FIXED, "beta_grid": BETAS},
        "experiment2": {"fixed_beta": beta_rep, "beta_choice_reason": reason,
                        "gamma_grid": GAMMAS},
        "experiment3": {"beta": beta_rep, "gamma": GAMMA_FIXED,
                        "networks": ["real_lcc", "er"]},
        "extinction_rule": "首次 I(t)=0 后保持 0（等价于连续 10 步无活跃节点；0 为吸收态）",
    }
    (CONFIG_DIR / "sis_params.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"全部完成，用时 {time.time() - t0:.1f} 秒。")
    print(f"代表性 β={beta_rep:.2f}；结果见 results/tables/ 与 config/sis_params.json")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
运行前：
1. 安装依赖：pip install numpy matplotlib
2. 将 0_new_facebook.txt 放在本脚本同目录
3. 运行：python protection.py
"""

import numpy as np
import matplotlib.pyplot as plt

# ===================== 参数设置 =====================
FILE = "0_new_facebook.txt"

BETA = 0.1          # 基准感染率
GAMMA = 8.5         # 恢复率；若原意是 8.5%，请改为 0.085
IO = 10             # 初始感染人数
MAX_TICK = 200      # 最大步数
ALPHA = 0.5         # 原文 alpha=e.5，这里按 0.5 处理；若为 e^-0.5 请修改
ETA = 8.8           # 防护有效性；代码中会截断 W_i<=1
N_RUNS = 30         # 多次仿真次数
BASE_SEED = 20240501

# 恢复概率模式：
# "prob": 每步恢复概率 = min(1, GAMMA)
# "exp" : 每步恢复概率 = 1 - exp(-GAMMA)
# 注意：GAMMA=8.5 时 "prob" 会截断为 1，即每步旧感染者全部恢复。
# 如果原意是 gamma=0.085 或 8.5%，请修改 GAMMA。
RECOVERY_MODE = "prob"

# ===================== 读取网络 =====================
def load_graph(path):
    """读取边列表文件，返回邻接表 adj，节点编号重映射为 0..N-1。"""
    id_map = {}
    edges = []

    def get_id(x):
        if x not in id_map:
            id_map[x] = len(id_map)
        return id_map[x]

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line = line.replace(",", " ")
            parts = line.split()
            if len(parts) < 2:
                continue
            u = get_id(parts[0])
            v = get_id(parts[1])
            if u != v:
                edges.append((u, v))

    n = len(id_map)
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    return [list(s) for s in adj]


# ===================== 计算易感者平均有效感染率 =====================
def avg_beta_for_susceptibles(state, adj, deg, beta, alpha, eta, protection):
    """
    对当前所有易感者 S 计算 beta_i(t)，并取平均。
    protection=False 时返回 beta，即无防护恒为 0.1。
    """
    S_idx = np.flatnonzero(state == 0)
    if S_idx.size == 0:
        return 0.0

    if not protection:
        return float(beta)

    n = state.size
    I_count = int(np.sum(state == 1))
    vals = np.empty(S_idx.size, dtype=float)

    for k, i in enumerate(S_idx):
        n_inf = 0
        for j in adj[i]:
            if state[j] == 1:
                n_inf += 1

        P_i = alpha * (n_inf / deg[i]) + (1.0 - alpha) * (I_count / n)
        W_i = min(1.0, eta * P_i)
        vals[k] = beta * max(0.0, 1.0 - W_i)

    return float(vals.mean())


def recovery_probability(gamma, mode):
    if mode == "exp":
        return 1.0 - np.exp(-gamma)
    return min(1.0, max(0.0, gamma))


# ===================== 单次仿真 =====================
def simulate(adj, protection, seed):
    """
    protection=False：无防护，所有易感者 beta_i = BETA
    protection=True ：自我防护，beta_i 动态下降
    返回：
        I_series: 每个 tick 当前感染人数
        beta_series: 每个 tick 易感者平均有效感染率
    """
    rng = np.random.default_rng(seed)
    n = len(adj)

    deg = np.array([len(a) for a in adj], dtype=float)
    deg[deg == 0] = 1.0

    # 状态：0=S, 1=I, 2=R
    state = np.zeros(n, dtype=np.int8)

    init_infected = rng.choice(n, size=min(IO, n), replace=False)
    state[init_infected] = 1

    I_series = np.zeros(MAX_TICK + 1, dtype=float)
    beta_series = np.full(MAX_TICK + 1, np.nan, dtype=float)

    # tick 0
    I_series[0] = float(np.sum(state == 1))
    beta_series[0] = avg_beta_for_susceptibles(
        state, adj, deg, BETA, ALPHA, ETA, protection
    )

    rp = recovery_probability(GAMMA, RECOVERY_MODE)

    for t in range(1, MAX_TICK + 1):
        # 若网络中没有感染者，提前结束
        if not np.any(state == 1):
            I_series[t:] = 0.0
            beta_series[t:] = np.nan
            break

        S_idx = np.flatnonzero(state == 0)
        I_count = int(np.sum(state == 1))
        betas = np.zeros(n, dtype=float)

        # 计算每个易感者当前动态传染率
        if protection:
            for i in S_idx:
                n_inf = 0
                for j in adj[i]:
                    if state[j] == 1:
                        n_inf += 1

                P_i = ALPHA * (n_inf / deg[i]) + (1.0 - ALPHA) * (I_count / n)
                W_i = min(1.0, ETA * P_i)
                betas[i] = BETA * max(0.0, 1.0 - W_i)
        else:
            betas[S_idx] = BETA

        # 记录当前时间步易感者平均有效感染率
        if S_idx.size > 0:
            beta_series[t] = float(betas[S_idx].mean())
        else:
            beta_series[t] = 0.0

        # 传播：对每个易感者，按感染邻居数计算被感染概率
        new_infected = []
        for i in S_idx:
            n_inf = 0
            for j in adj[i]:
                if state[j] == 1:
                    n_inf += 1

            if n_inf == 0:
                continue

            bi = betas[i]
            if bi <= 0:
                continue

            # 每条 S-I 边独立以 bi 传播
            p_inf = 1.0 - (1.0 - bi) ** n_inf
            if rng.random() < p_inf:
                new_infected.append(i)

        # 恢复旧感染者
        old_I = np.flatnonzero(state == 1)
        if rp > 0 and old_I.size > 0:
            recovered = old_I[rng.random(old_I.size) < rp]
            state[recovered] = 2

        # 新感染者加入；新感染者在下一 tick 才参与恢复
        if new_infected:
            state[np.array(new_infected, dtype=int)] = 1

        I_series[t] = float(np.sum(state == 1))

    return I_series, beta_series


# ===================== 多次仿真 =====================
def run_ensemble(adj, protection, n_runs):
    I_mat = np.zeros((n_runs, MAX_TICK + 1), dtype=float)
    beta_mat = np.full((n_runs, MAX_TICK + 1), np.nan, dtype=float)

    for r in range(n_runs):
        I_series, beta_series = simulate(adj, protection, BASE_SEED + r)
        I_mat[r, :] = I_series
        beta_mat[r, :] = beta_series

    return I_mat, beta_mat


# ===================== 主程序：画两幅图 =====================
def main():
    adj = load_graph(FILE)
    print("网络规模：N =", len(adj), "，E =", sum(len(a) for a in adj) // 2)

    t = np.arange(MAX_TICK + 1)

    # ---------- 图1.1：单次疫情爆发时序对比 ----------
    # 为公平对比，无防护和自我防护使用相同随机种子
    I_no, _ = simulate(adj, protection=False, seed=BASE_SEED)
    I_pro, _ = simulate(adj, protection=True, seed=BASE_SEED)

    plt.figure(figsize=(8, 5))
    plt.plot(t, I_no, "r-", linewidth=2, label="无防护")
    plt.plot(t, I_pro, "b--", linewidth=2, label="自我防护")
    plt.xlabel("tick")
    plt.ylabel("当前感染人数 I(t)")
    plt.title("单次疫情爆发时序对比")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("图1.1_单次时序对比.png", dpi=300)
    plt.close()

    # ---------- 图1.2：全网易感人群平均有效感染率对比 ----------
    # 无防护时 beta(t) 恒为 BETA=0.1
    # 自我防护时做 N_RUNS 次仿真后取平均
    _, beta_pro_mat = run_ensemble(adj, protection=True, n_runs=N_RUNS)

    with np.errstate(invalid="ignore"):
        beta_pro_mean = np.nanmean(beta_pro_mat, axis=0)

    plt.figure(figsize=(8, 5))
    plt.plot(t, np.full_like(t, BETA, dtype=float), "r-", linewidth=2, label="无防护")
    plt.plot(t, beta_pro_mean, "b--", linewidth=2, label=f"自我防护（{N_RUNS}次平均）")
    plt.xlabel("tick")
    plt.ylabel("易感者平均有效感染率 β(t)")
    plt.title("全网易感人群平均有效感染率对比")
    plt.ylim(0, 0.12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("图1.2_平均有效感染率对比.png", dpi=300)
    plt.close()

    print("已输出：")
    print("  图1.1_单次时序对比.png")
    print("  图1.2_平均有效感染率对比.png")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""单位 × 倍数 + 负极：从 ±1 推出“半周长”。
单位：一刀，把每个点标成 +1 或 -1（两极）。
倍数：数刀。线 u-v 的代价 = 切开它的刀数（取平均）。
负极：边 i-j 的值 = s_i*s_j；-1 表示这条边被切断。
守恒：沿闭环一圈，所有边的值相乘 = +1，所以 -1 一定成对出现。
"""
import math, sys, numpy as np
from scipy.spatial import ConvexHull
rng = np.random.default_rng(1223); ok = []
def say(n, c, d): ok.append(c); print(("PASS " if c else "FAIL ") + n + "\n     " + d)

def cuts(metric, N=3600):
    if metric == "L1":                      # 只有横竖两种刀（64x64 网格的横竖定位）
        return [np.array([1.0, 0]), np.array([0, 1.0])], 2.0   # 横竖两刀相加，不是平均
    th = (np.arange(N) + .5) * math.pi / N
    return [np.array([math.cos(t), math.sin(t)]) for t in th], math.pi / 2

def price(pts, edges, metric, rule):
    dirs, norm = cuts(metric); tot = 0.0
    for n in dirs:
        pr = sorted(set(round(float(n @ p), 12) for p in pts))
        for lo, hi in zip(pr, pr[1:]):
            s = [1 if n @ p < (lo + hi) / 2 else -1 for p in pts]       # 单位：两极
            neg = sum(s[i] * s[j] < 0 for i, j in edges)                # 负极的边
            loop = math.prod(s[i] * s[j] for i, j in edges)
            assert rule != "loop" or loop == 1                           # 守恒
            tot += (hi - lo) * (neg if rule == "count" else (1 if neg else 0))
    return tot / len(dirs) * norm

def cyc(k): return [(i, (i + 1) % k) for i in range(k)]
def L(p, q, m): return math.dist(p, q) if m == "L2" else abs(p[0]-q[0]) + abs(p[1]-q[1])

for m in ("L2", "L1"):
    worst = 0; cnt = set()
    for _ in range(5):
        P = [rng.uniform(-3, 3, 2) for _ in range(3)]
        per = sum(L(P[i], P[j], m) for i, j in cyc(3))
        w = price(P, cyc(3), m, "count"); g = price(P, cyc(3), m, "loop")
        worst = max(worst, abs(w - per), abs(g - per / 2))
    say(f"{m}: 三条独立线 = 周长；共享一个比特 = 负极边数/2 = 半周长", worst < 1e-4, f"最大误差 {worst:.1e}")

# 每一刀负极边只可能是 0 或 2（成对），从不 1 或 3
seen = set()
for _ in range(2000):
    s = rng.choice([-1, 1], 3); seen.add(sum(s[i]*s[j] < 0 for i, j in cyc(3)))
say("闭环守恒：三角形上负极边数只取 {0,2}", seen == {0, 2}, f"2000 次随机两极标号，见到 {sorted(seen)}")

# 多点：凸包一圈，内部点不贡献
for m in ("L2", "L1"):
    P = [rng.uniform(-3, 3, 2) for _ in range(9)]
    h = ConvexHull(np.array(P)).vertices; H = [P[i] for i in h]
    per = sum(L(H[i], H[(i+1) % len(H)], m) for i in range(len(H)))
    g = price(P, [(h[i], h[(i+1) % len(h)]) for i in range(len(h))], m, "loop")
    say(f"{m}: 9 个点共享一个比特 = 凸包一圈负极边数/2 = 凸包半周长", abs(g - per/2) < 1e-4, f"{g:.4f} vs {per/2:.4f}")

# 负控 1：环不闭合（a-b-c 一条链），守恒不成立，“除以 2”必须失效
seen = set()
for _ in range(2000):
    s = rng.choice([-1, 1], 3); seen.add(sum(s[i]*s[j] < 0 for i, j in [(0,1),(1,2)]))
P = [np.array([0., 0]), np.array([4., 0]), np.array([1., 3])]
chain = price(P, [(0,1),(1,2)], "L2", "count") / 2; true = price(P, cyc(3), "L2", "loop")
say("负控1 开链：负极边数出现 1，链长/2 不等于共享比特代价（必须对不上）",
    1 in seen and abs(chain - true) > 1e-3, f"负极边数见到 {sorted(seen)}；链长/2={chain:.4f}，共享比特={true:.4f}")

# 负控 2：横竖距离过不了四点不等式（这一层才分出欧氏/曼哈顿）
sq = [(0,0),(1,0),(1,1),(0,1)]
f = lambda d: d(sq[0],sq[2])**2 + d(sq[1],sq[3])**2 <= sum(d(sq[i],sq[(i+1)%4])**2 for i in range(4)) + 1e-9
say("负控2 四点不等式：L1 必须不过、L2 必须过", (not f(lambda p,q: L(p,q,"L1"))) and f(math.dist), "单位正方形 L1: 8>4；L2: 4<=4")
print(f"\n{sum(ok)}/{len(ok)}"); sys.exit(0 if all(ok) else 1)

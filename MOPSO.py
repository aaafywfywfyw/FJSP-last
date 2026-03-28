# 粒子群


import numpy as np
import random
import math
from copy import deepcopy
from encode_data_Layout import generate_layout, create_position, calculate_logistics
from metrics_utils import normalize_pareto_minmax, compute_igd_normalized_pareto

class MOPSO:
    def __init__(self, parm_pso, parm_fj, machine_num):
        """
        多目标粒子群优化算法 (MOPSO)
        parm_pso: [迭代次数, 粒子数, 惯性权重w, 个体学习因子c1, 群体学习因子c2]
        parm_fj: [fj对象, [work, Tmachinetime]]
        """
        self.max_iter = parm_pso[0]
        self.popsize = parm_pso[1]
        self.w = parm_pso[2]
        self.c1 = parm_pso[3]
        self.c2 = parm_pso[4]

        self.fj = parm_fj[0]
        self.work = parm_fj[1][0]
        self.Tmachinetime = parm_fj[1][1]
        self.machine_num = machine_num

        # 粒子速度
        self.vmax = 4
        self.vmin = -4

    # ================= 工具函数 =================
    def evaluate(self, jobs, machines, times, logs):
        objs = np.zeros((len(jobs), 3))
        for i in range(len(jobs)):
            Cmax, Ttotal, dev, _, _ = self.fj.calculate(jobs[i], machines[i], times[i], logs[i])
            objs[i] = [Cmax, Ttotal, dev]
        return objs

    def fast_nondominated_sort(self, objs):
        S = [[] for _ in range(len(objs))]
        n = [0] * len(objs)
        rank = [-1] * len(objs)
        fronts = [[]]

        for p in range(len(objs)):
            for q in range(len(objs)):
                if np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q]):
                    S[p].append(q)
                elif np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p]):
                    n[p] += 1
            if n[p] == 0:
                rank[p] = 0
                fronts[0].append(p)

        i = 0
        while fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in S[p]:
                    n[q] -= 1
                    if n[q] == 0:
                        rank[q] = i + 1
                        next_front.append(q)
            i += 1
            fronts.append(next_front)
        if not fronts[-1]:
            fronts.pop()
        return fronts, rank

    def calculate_spacing(self,pareto_obj):
        pareto_obj = np.asarray(pareto_obj, dtype=float)
        if pareto_obj.size == 0:
            return 0.0
        pareto_obj = np.unique(pareto_obj, axis=0)
        N = len(pareto_obj)  # 解的数量
        if N <= 1:
            return 0.0
        pareto_obj = normalize_pareto_minmax(pareto_obj)
        distances = np.zeros(N)  # 存储每个解到其他解的最小距离
        # 计算每个解的最小欧几里得距离
        for i in range(N):
            diffs = np.linalg.norm(pareto_obj[i] - pareto_obj, axis=1)  # 计算所有解与第i个解的距离
            diffs[i] = np.inf  # 排除解自己与自己的距离
            distances[i] = np.min(diffs)  # 记录最小距离

        mean_distance = np.mean(distances)  # 计算最小距离的平均值
        # 计算标准差（SP）
        SP = np.sqrt(np.sum((distances - mean_distance) ** 2) / (N - 1))
        return SP

    def hypervolume(self, PF):
        """
        计算超体积 (HV) 的安全近似值（最小化问题）。

        说明：
        - 为避免 SciPy/Qhull 在部分环境下触发段错误，这里不用 ConvexHull。
        - 改用 Monte Carlo 在参考立方体中采样估计并集体积。
        """
        PF = np.asarray(PF, dtype=float)
        if PF.size == 0:
            return 0.0

        n, m = PF.shape
        if n == 1:
            min_vals = PF[0]
            max_vals = PF[0]
        else:
            min_vals = np.min(PF, axis=0)
            max_vals = np.max(PF, axis=0)

        normalized_PF = (PF - min_vals) / (max_vals - min_vals + 1e-9)
        reference_point = np.ones(m) * 1.2
        shifted_PF = reference_point - normalized_PF

        if shifted_PF.shape[0] == 1:
            return float(np.prod(shifted_PF[0]))

        samples = 20000
        rng = np.random.default_rng()
        U = rng.random((samples, m)) * reference_point
        dominated = np.zeros(samples, dtype=bool)
        for q in shifted_PF:
            dominated |= np.all(U <= q, axis=1)
            if dominated.all():
                break
        return float(np.prod(reference_point) * np.mean(dominated))

    # ================= 主流程 =================
    def ga_total(self):
        # 初始化粒子群
        pop_jobs, pop_m, pop_t, pop_lay, pop_log = [], [], [], [], []
        velocity = []  # 速度矩阵（同机器编码维度）

        for i in range(self.popsize):
            job, m, t = self.fj.creat()
            lay, size = generate_layout(self.machine_num)
            pos = create_position(lay, size)
            log = calculate_logistics(pos, self.machine_num)

            pop_jobs.append(job)
            pop_m.append(m)
            pop_t.append(t)
            pop_lay.append(lay)
            pop_log.append(log)

            velocity.append(np.zeros(len(m)))

        # 个体最优 & 全局档案
        objs = self.evaluate(pop_jobs, pop_m, pop_t, pop_log)
        pbest_m = deepcopy(pop_m)
        pbest_objs = deepcopy(objs)
        archive_objs = deepcopy(objs)
        archive_solutions = [(pop_jobs[i], pop_m[i], pop_t[i], pop_lay[i], pop_log[i]) for i in range(self.popsize)]

        for it in range(self.max_iter):
            objs = self.evaluate(pop_jobs, pop_m, pop_t, pop_log)
            fronts, rank = self.fast_nondominated_sort(objs)
            best_front = fronts[0]
            archive_objs = objs[best_front]
            archive_solutions = [(pop_jobs[i], pop_m[i], pop_t[i], pop_lay[i], pop_log[i]) for i in best_front]

            # 粒子更新
            for i in range(self.popsize):
                # 选择领导者（从帕累托前沿随机抽取）
                leader_idx = random.choice(best_front)
                leader_m = pop_m[leader_idx]

                # 更新速度（连续形式）
                vel = (
                    self.w * velocity[i]
                    + self.c1 * np.random.rand(len(pop_m[i])) * (np.array(pbest_m[i]) - np.array(pop_m[i]))
                    + self.c2 * np.random.rand(len(pop_m[i])) * (np.array(leader_m) - np.array(pop_m[i]))
                )

                vel = np.clip(vel, self.vmin, self.vmax)
                velocity[i] = vel

                # 更新机器编码
                new_m = np.array(pop_m[i]) + vel
                new_m = np.clip(new_m, 0, self.machine_num - 1)
                pop_m[i] = np.round(new_m).astype(int).tolist()

                # 随机扰动布局
                lay, size = generate_layout(self.machine_num)
                pos = create_position(lay, size)
                log = calculate_logistics(pos, self.machine_num)
                pop_lay[i] = lay
                pop_log[i] = log

            # 更新个体最优
            objs_new = self.evaluate(pop_jobs, pop_m, pop_t, pop_log)
            for i in range(self.popsize):
                if np.all(objs_new[i] <= pbest_objs[i]) and np.any(objs_new[i] < pbest_objs[i]):
                    pbest_objs[i] = objs_new[i]
                    pbest_m[i] = deepcopy(pop_m[i])
        N = len(archive_objs)
        SP = self.calculate_spacing(archive_objs)
        HV = self.hypervolume(archive_objs)
        IGD = compute_igd_normalized_pareto(archive_objs)

        return objs, archive_objs, N, SP, HV, IGD

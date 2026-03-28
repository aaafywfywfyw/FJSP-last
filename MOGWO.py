# 灰狼


import numpy as np
import random
import math
from copy import deepcopy
from encode_data_Layout import generate_layout, create_position, calculate_logistics
from metrics_utils import normalize_pareto_minmax, compute_igd_normalized_pareto

class MOGWO:
    def __init__(self, parm_gwo, parm_fj, machine_num):
        """
        多目标灰狼优化 (MOGWO)
        parm_gwo: [迭代次数, 群体规模, a_start(通常2.0)]
        parm_fj: [fj对象, [work, Tmachinetime]]
        """
        self.max_iter = parm_gwo[0]
        self.popsize = parm_gwo[1]
        self.a_start = parm_gwo[2] if len(parm_gwo) > 2 else 2.0

        self.fj = parm_fj[0]
        self.work = parm_fj[1][0]
        self.Tmachinetime = parm_fj[1][1]
        self.machine_num = machine_num

    # ---------------- 工具函数 ----------------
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

    # ---------------- 主流程 ----------------
    def ga_total(self):
        dim = len(self.work)  # 每个解的维度（任务数）
        # 用连续位置表示机器分配（real-valued），初始化位置与速度
        positions = [None] * self.popsize
        machines_int = [None] * self.popsize
        jobs_list = [None] * self.popsize
        times_list = [None] * self.popsize
        lays = [None] * self.popsize
        logs = [None] * self.popsize

        # 初始化狼群（位置随机在 [0, machine_num)）
        for i in range(self.popsize):
            job, machine, machinetime = self.fj.creat()
            # 初始化位置以当前机器编码为中心，或随机实数化
            pos = np.array(machine, dtype=float) + np.random.uniform(-0.5, 0.5, size=dim)
            pos = np.clip(pos, 0, self.machine_num - 1)
            positions[i] = pos
            machines_int[i] = np.round(pos).astype(int).tolist()
            jobs_list[i] = job
            times_list[i] = machinetime
            lay, size = generate_layout(self.machine_num)
            posp = create_position(lay, size)
            log = calculate_logistics(posp, self.machine_num)
            lays[i] = lay
            logs[i] = log

        # 评估初代
        objs = self.evaluate(jobs_list, machines_int, times_list, logs)
        fronts, _ = self.fast_nondominated_sort(objs)
        archive_idx = fronts[0]
        archive_objs = objs[archive_idx].copy()
        archive_solutions = [(jobs_list[i], machines_int[i], times_list[i], lays[i], logs[i]) for i in archive_idx]

        # 记录alpha/beta/delta（用当前最优三个）
        def get_alpha_beta_delta(objs_arr, indices):
            # 选前三个非支配解（按某个度量排序，比如 Cmax）
            if len(indices) == 0:
                return None, None, None
            sorted_idx = sorted(indices, key=lambda i: objs_arr[i][0])  # 按 Cmax 排序作为简单策略
            alpha_idx = sorted_idx[0]
            beta_idx = sorted_idx[1] if len(sorted_idx) > 1 else alpha_idx
            delta_idx = sorted_idx[2] if len(sorted_idx) > 2 else beta_idx
            return objs_arr[alpha_idx], objs_arr[beta_idx], objs_arr[delta_idx]

        # 主循环
        for it in range(self.max_iter):
            a = self.a_start * (1 - it / max(1, self.max_iter - 1))  # 线性递减 a 从 a_start 到 0

            # 从档案中选择 alpha/beta/delta 的机器向量（如果档案太少，使用当前群体最优）
            if len(archive_solutions) >= 3:
                # archive_solutions 存的是元组 (job,machine,time,lay,log)
                # 取前三个作为 alpha/beta/delta（按档案目标排序）
                archive_objs_full = archive_objs
                sorted_ids = np.argsort(archive_objs_full[:, 0])  # 按 Cmax 排序
                alpha_m = archive_solutions[sorted_ids[0]][1]
                beta_m = archive_solutions[sorted_ids[1]][1] if len(sorted_ids) > 1 else alpha_m
                delta_m = archive_solutions[sorted_ids[2]][1] if len(sorted_ids) > 2 else beta_m
                alpha_pos = np.array(alpha_m, dtype=float)
                beta_pos = np.array(beta_m, dtype=float)
                delta_pos = np.array(delta_m, dtype=float)
            else:
                # 用当前种群中的最好三个（按objs排序）
                sorted_pop = np.argsort(objs[:, 0])
                alpha_pos = np.array(machines_int[sorted_pop[0]], dtype=float)
                beta_pos = np.array(machines_int[sorted_pop[1]] if len(sorted_pop) > 1 else machines_int[sorted_pop[0]], dtype=float)
                delta_pos = np.array(machines_int[sorted_pop[2]] if len(sorted_pop) > 2 else machines_int[sorted_pop[1]] if len(sorted_pop) > 1 else machines_int[sorted_pop[0]], dtype=float)

            # 更新每只狼的位置
            for i in range(self.popsize):
                X = positions[i]
                # GWO 三向量更新
                r1 = np.random.rand(dim)
                r2 = np.random.rand(dim)
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = np.abs(C1 * alpha_pos - X)
                X1 = alpha_pos - A1 * D_alpha

                r1 = np.random.rand(dim)
                r2 = np.random.rand(dim)
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = np.abs(C2 * beta_pos - X)
                X2 = beta_pos - A2 * D_beta

                r1 = np.random.rand(dim)
                r2 = np.random.rand(dim)
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = np.abs(C3 * delta_pos - X)
                X3 = delta_pos - A3 * D_delta

                X_new = (X1 + X2 + X3) / 3.0
                # 增加少量扰动以促进多样性
                X_new += np.random.normal(0, 0.1, size=dim)
                X_new = np.clip(X_new, 0, self.machine_num - 1)
                positions[i] = X_new
                machines_int[i] = np.round(X_new).astype(int).tolist()

                # 每代随机更新布局以获得对应的 logistics
                lay, size = generate_layout(self.machine_num)
                posp = create_position(lay, size)
                log = calculate_logistics(posp, self.machine_num)
                lays[i] = lay
                logs[i] = log

                # jobs / times 保持原始（你可在此加入扰动）
                # jobs_list[i] 和 times_list[i] 原先在初始化时有值

            # 评估新一代
            objs = self.evaluate(jobs_list, machines_int, times_list, logs)
            fronts, _ = self.fast_nondominated_sort(objs)
            best_idx = fronts[0]
            # 更新档案（合并并去重）
            if len(archive_objs) == 0:
                archive_objs = objs[best_idx].copy()
                archive_solutions = [(jobs_list[i], machines_int[i], times_list[i], lays[i], logs[i]) for i in best_idx]
            else:
                combined_objs = np.vstack((archive_objs, objs))
                fronts_comb, _ = self.fast_nondominated_sort(combined_objs)
                archive_objs = combined_objs[fronts_comb[0]]
                # 简单重建 archive_solutions：从 archive + 当前解中抽取对应索引（这里保持简单，不做复杂索引映射）
                # 为保持一致性，重新生成对应 solutions 容器（长度与 archive_objs 对齐）
                # 先构建 combined_solutions
                combined_solutions = []
                # archive_solutions 对应 archive_objs 原始片段；放在 combined 前段
                for s in archive_solutions:
                    combined_solutions.append(s)
                for i in range(len(objs)):
                    combined_solutions.append((jobs_list[i], machines_int[i], times_list[i], lays[i], logs[i]))
                # 按 fronts_comb[0] 索引抽取
                archive_solutions = [combined_solutions[idx] for idx in fronts_comb[0]]


        N = len(archive_objs)
        SP = self.calculate_spacing(archive_objs)
        HV = self.hypervolume(archive_objs)
        IGD = compute_igd_normalized_pareto(archive_objs)

        return objs, archive_objs, N, SP, HV, IGD

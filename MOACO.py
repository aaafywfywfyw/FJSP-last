import numpy as np
import random
import math
from copy import deepcopy
from encode_data_Layout import generate_layout, create_position, calculate_logistics
from metrics_utils import normalize_pareto_minmax, compute_igd_normalized_pareto
# 蚁群
class MOACO:
    def __init__(self, parm_aco, parm_fj, machine_num):
        """
        多目标蚁群优化算法 (MOACO)
        parm_aco: [迭代次数, 蚂蚁数量, 信息素重要性alpha, 启发式重要性beta, 信息素挥发系数rho]
        parm_fj: [fj对象, [work, Tmachinetime]]
        """
        self.max_iter = parm_aco[0]
        self.ant_num = parm_aco[1]
        self.alpha = parm_aco[2]
        self.beta = parm_aco[3]
        self.rho = parm_aco[4]

        self.fj = parm_fj[0]
        self.work = parm_fj[1][0]
        self.Tmachinetime = parm_fj[1][1]
        self.machine_num = machine_num

        # 初始化信息素矩阵（任务 × 机器）
        self.pheromone = np.ones((len(self.work), self.machine_num))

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
        # 去重，避免重复点导致最小距离为 0 或 inf->nan
        pareto_obj = np.unique(pareto_obj, axis=0)
        N = len(pareto_obj)  # 解的数量
        if N <= 1:
            return 0.0
        # 按维 min-max 归一化后再算距离，避免 Cmax/T/dev 量纲差异主导 SP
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
        - 旧版本用 SciPy/Qhull (ConvexHull) 估体积；在部分环境会段错误或不可用。
        - 这里改为 Monte Carlo 估计：在参考立方体中采样，估计被 PF 支配区域的体积分数。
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
        pareto_archive = []
        pareto_objs = []
        objs = []

        for it in range(self.max_iter):
            all_jobs, all_m, all_t, all_lay, all_log = [], [], [], [], []

            for k in range(self.ant_num):
                # ----- 构建解（基于概率选择机器） -----
                job_seq, machine_seq, time_seq = self.fj.creat()

                for i in range(len(job_seq)):
                    prob = self.pheromone[i, :] ** self.alpha
                    prob /= np.sum(prob)
                    selected_machine = np.random.choice(range(self.machine_num), p=prob)
                    machine_seq[i] = selected_machine

                # ----- 随机生成布局 -----
                lay, size = generate_layout(self.machine_num)
                pos = create_position(lay, size)
                log = calculate_logistics(pos, self.machine_num)

                all_jobs.append(job_seq)
                all_m.append(machine_seq)
                all_t.append(time_seq)
                all_lay.append(lay)
                all_log.append(log)

            # ----- 评价适应度 -----
            objs = self.evaluate(all_jobs, all_m, all_t, all_log)
            fronts, rank = self.fast_nondominated_sort(objs)

            # ----- 信息素更新（基于帕累托前沿） -----
            self.pheromone *= (1 - self.rho)
            best_idx = fronts[0]
            for idx in best_idx:
                for j in range(len(all_jobs[idx])):
                    mach = all_m[idx][j]
                    self.pheromone[j, mach] += 1 / (1 + np.mean(objs[idx]))

            # ----- 更新帕累托存档 -----
            if len(pareto_objs) == 0:
                pareto_objs = objs[fronts[0]]
                pareto_archive = [(all_jobs[i], all_m[i], all_t[i]) for i in fronts[0]]
            else:
                combined_objs = np.vstack((pareto_objs, objs))
                fronts_new, _ = self.fast_nondominated_sort(combined_objs)
                pareto_objs = combined_objs[fronts_new[0]]

                # 去重、精简
                _, unique_idx = np.unique(pareto_objs, axis=0, return_index=True)
                pareto_objs = pareto_objs[unique_idx]




        N = len(pareto_objs)
        SP = self.calculate_spacing(pareto_objs)
        HV = self.hypervolume(pareto_objs)
        IGD = compute_igd_normalized_pareto(pareto_objs)

        return objs, pareto_objs, N, SP, HV, IGD

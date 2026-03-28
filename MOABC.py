import math
import numpy as np
from metrics_utils import normalize_pareto_minmax, compute_igd_normalized_pareto
import random
from encode_data_Layout import generate_layout, create_position, calculate_logistics
from copy import deepcopy


class MOABC:
    def __init__(self, parm_abc, parm_fj, machine_num, limit=50):
        self.max_cycle = parm_abc[0]     # 最大迭代次数
        self.popsize = parm_abc[1]       # 蜂群规模
        self.fj = parm_fj[0]
        self.work = parm_fj[1][0]        # 初始工序编码
        self.Tmachinetime = parm_fj[1][1]
        self.machine_num = machine_num
        self.limit = limit               # 放弃条件（scout 阶段用）
        self.trial = np.zeros(self.popsize)  # 每个食物源的尝试次数

    # ===============================================================
    #           多目标辅助函数（与NSGA-II相同）
    # ===============================================================
    def evaluate_individuals(self, work_j, work_m, work_t, work_log):
        objs = np.zeros((len(work_j), 3), dtype=float)
        for idx in range(len(work_j)):
            job = work_j[idx]
            machine = work_m[idx]
            machinetime = work_t[idx]
            log = work_log[idx]
            C_finish, T_total, dev, _, _ = self.fj.calculate(job, machine, machinetime, log)
            objs[idx] = [C_finish, T_total, dev]
        return objs

    def fast_nondominated_sort(self,objectives):
        S = [[] for _ in range(len(objectives))]  # 存放被支配的个体
        fronts = [[]]  # 第一个前沿
        dominates = [0] * len(objectives)  # 每个个体被支配的次数
        rank = [-1] * len(objectives)  # 存储每个个体的前沿层（rank）

        for p in range(len(objectives)):
            for q in range(len(objectives)):
                if p == q:
                    continue
                if np.all(objectives[p] <= objectives[q]) and np.any(objectives[p] < objectives[q]):
                    S[p].append(q)
                elif np.all(objectives[q] <= objectives[p]) and np.any(objectives[q] < objectives[p]):
                    dominates[p] += 1
            if dominates[p] == 0:
                    fronts[0].append(p)  # 如果没有被支配，加入第一前沿
            # 对其他的前沿层进行排序
        i = 1
        while len(fronts[i-1]) > 0:  # 如果当前前沿不为空
            next_front = []  # 下一个前沿
            for p in fronts[i-1]:  # 遍历当前前沿的个体
                rank[p] = i  # 当前个体的rank为当前前沿层的索引
                for q in S[p]:  # p 支配的个体
                    dominates[q] -= 1
                    # 如果 q 不再被任何个体支配，加入下一个前沿
                    if dominates[q] == 0:
                        next_front.append(q)
            i += 1
            fronts.append(next_front)  # 添加新的前沿层

        # 删除空的前沿层
        if len(fronts) > 0 and len(fronts[-1]) == 0:
            fronts.pop()

        return fronts,rank


    def calculate_crowding_distance(self, objectives, fronts):
        dist = {}
        M = objectives.shape[1]
        for layer in fronts:
            front_objs = objectives[layer]
            for m in range(M):
                vals = front_objs[:, m]
                sorted_idx = np.argsort(vals)
                fmin, fmax = vals[sorted_idx[0]], vals[sorted_idx[-1]]
                dist[layer[sorted_idx[0]]] = float('inf')
                dist[layer[sorted_idx[-1]]] = float('inf')
                if fmax == fmin:
                    continue
                for k in range(1, len(sorted_idx) - 1):
                    idx = layer[sorted_idx[k]]
                    prev_val, next_val = vals[sorted_idx[k - 1]], vals[sorted_idx[k + 1]]
                    dist[idx] = dist.get(idx, 0) + (next_val - prev_val) / (fmax - fmin)
        return dist

    def calculate_fitness(self, ranks, crowd, eps=1e-6):
        fitness = np.zeros(len(ranks))
        for i in range(len(ranks)):
            fitness[i] = 1 / (ranks[i] + 1 / (crowd.get(i, 1e-6) + eps))
        return fitness

    def roulette_selection(self, fitness):
        prob = fitness / np.sum(fitness)
        return np.random.choice(len(fitness), size=1, p=prob)[0]

    def calculate_spacing(self, PF):
        PF = np.asarray(PF, dtype=float)
        if PF.size == 0:
            return 0.0
        PF = np.unique(PF, axis=0)
        N = len(PF)
        if N <= 1:
            return 0.0
        PF = normalize_pareto_minmax(PF)
        distances = np.zeros(N)
        for i in range(N):
            diff = np.linalg.norm(PF[i] - PF, axis=1)
            diff[i] = np.inf
            distances[i] = np.min(diff)
        mean_d = np.mean(distances)
        SP = np.sqrt(np.sum((distances - mean_d) ** 2) / (N - 1))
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

    # ===============================================================
    #                 蜂群算法主要流程
    # ===============================================================
    def generate_food_source(self):
        job, machine, machinetime = self.fj.creat()
        layout, size = generate_layout(self.machine_num)
        pos = create_position(layout, size)
        log = calculate_logistics(pos, self.machine_num)
        return job, machine, machinetime, layout, pos, log

    def neighbor_food_source(self, j, m, t, lay):
        """ 生成邻域解（局部扰动）"""
        new_j, new_m, new_t, new_lay = np.copy(j), np.copy(m), np.copy(t), np.copy(lay)
        # 简单变异
        idx1, idx2 = np.random.choice(len(new_j), 2, replace=False)
        new_j[idx1], new_j[idx2] = new_j[idx2], new_j[idx1]
        # 改变一个工序的机器分配
        r = random.randint(0, len(new_m) - 1)
        P = self.Tmachinetime[r]
        n_machine = [P[j] for j in range(0, len(P), 2)]
        n_time = [P[j] for j in range(1, len(P), 2)]
        new_choice = random.randint(0, len(n_machine) - 1)
        new_m[r] = n_machine[new_choice]
        new_t[r] = n_time[new_choice]
        # 布局扰动
        idx1, idx2 = np.random.choice(len(new_lay), 2, replace=False)
        new_lay[idx1], new_lay[idx2] = new_lay[idx2], new_lay[idx1]
        return new_j, new_m, new_t, new_lay

    # ===============================================================
    #                 主算法流程
    # ===============================================================
    def ga_total(self):
        size = int(math.ceil(math.sqrt(self.machine_num + 1)))
        square = int(math.pow(size, 2))

        # 初始化食物源群体
        work_j, work_m, work_t, work_lay, work_pos, work_log = \
            [], [], [], [], [], []

        for i in range(self.popsize):
            j, m, t, lay, pos, log = self.generate_food_source()
            work_j.append(j)
            work_m.append(m)
            work_t.append(t)
            work_lay.append(lay)
            work_pos.append(pos)
            work_log.append(log)

        objs = self.evaluate_individuals(work_j, work_m, work_t, work_log)
        fronts, ranks = self.fast_nondominated_sort(objs)
        crowd = self.calculate_crowding_distance(objs, fronts)
        fitness = self.calculate_fitness(ranks, crowd)

        # ====== 迭代过程 ======
        for cycle in range(self.max_cycle):
            # -------- 雇佣蜂阶段 --------
            for i in range(self.popsize):
                new_j, new_m, new_t, new_lay = self.neighbor_food_source(
                    work_j[i], work_m[i], work_t[i], work_lay[i]
                )
                pos = create_position(new_lay, size)
                log = calculate_logistics(pos, self.machine_num)
                new_obj = self.evaluate_individuals([new_j], [new_m], [new_t], [log])[0]

                if np.any(new_obj < objs[i]):  # Pareto改进
                    work_j[i], work_m[i], work_t[i], work_lay[i] = new_j, new_m, new_t, new_lay
                    work_log[i] = log
                    objs[i] = new_obj
                    self.trial[i] = 0
                else:
                    self.trial[i] += 1

            # -------- 观察蜂阶段 --------
            fronts, ranks = self.fast_nondominated_sort(objs)
            crowd = self.calculate_crowding_distance(objs, fronts)
            fitness = self.calculate_fitness(ranks, crowd)

            for i in range(self.popsize):
                partner = self.roulette_selection(fitness)
                new_j, new_m, new_t, new_lay = self.neighbor_food_source(
                    work_j[partner], work_m[partner], work_t[partner], work_lay[partner]
                )
                pos = create_position(new_lay, size)
                log = calculate_logistics(pos, self.machine_num)
                new_obj = self.evaluate_individuals([new_j], [new_m], [new_t], [log])[0]

                if np.any(new_obj < objs[partner]):
                    work_j[partner], work_m[partner], work_t[partner], work_lay[partner] = new_j, new_m, new_t, new_lay
                    work_log[partner] = log
                    objs[partner] = new_obj
                    self.trial[partner] = 0
                else:
                    self.trial[partner] += 1

            # -------- 侦察蜂阶段 --------
            for i in range(self.popsize):
                if self.trial[i] > self.limit:
                    j, m, t, lay, pos, log = self.generate_food_source()
                    work_j[i], work_m[i], work_t[i], work_lay[i], work_log[i] = j, m, t, lay, log
                    objs[i] = self.evaluate_individuals([j], [m], [t], [log])[0]
                    self.trial[i] = 0

        # ====== 结束 ======
        fronts, _ = self.fast_nondominated_sort(objs)
        pareto_front = fronts[0]
        pareto_obj = objs[pareto_front]
        N = len(pareto_obj)
        SP = self.calculate_spacing(pareto_obj)
        HV = self.hypervolume(pareto_obj)
        IGD = compute_igd_normalized_pareto(pareto_obj)

        print(f"非支配解数量: {len(pareto_obj)}")
        print(f"Spacing: {SP:.4f}")
        print(f"Hypervolume: {HV:.4f}")

        return objs, pareto_obj, N, SP, HV, IGD

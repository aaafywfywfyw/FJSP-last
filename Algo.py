"""
Algo — 表格方法（论文记为 E3）：异步协同进化（多时间尺度）

- 进化机制：异步协同进化（Asynchronous Cooperative Coevolution）
- 编码：FLP / FJSP 分侧表示（布局子种群 + 调度子种群，索引对齐组合为完整解）
- 更新：异步更新（period_layout / period_schedule 控制布局与调度交叉变异的触发频率）
- 时间尺度：多时间尺度（通过不同进化周期刻画）

实现与 F1.py 一致，对应论文方法 E3。
"""
from __future__ import annotations

import csv
import math
import numpy as np
import random
from encode_data_Layout import generate_layout
from encode_data_Layout import create_position
from encode_data_Layout import calculate_logistics
from draw_layout import draw_layout
from copy import deepcopy
from metrics_utils import normalize_pareto_minmax, compute_igd_normalized_pareto

# 超体积 HV：在 Pareto 集按维 min-max 归一化后的目标空间中使用的参考点（三目标固定为 1.1）
HV_REFERENCE_POINT = np.array([1.1, 1.1, 1.1], dtype=float)


def _dump_pareto_fronts_objectives(
    obj: np.ndarray,
    fronts: list,
    csv_path: str | None = None,
    print_stdout: bool = True,
) -> None:
    """
    输出各非支配前沿中每个个体在最终种群中的下标及三维目标真实值 (Cmax, T_total, dev)。
    csv_path 非空时写入 CSV；print_stdout 为 True 时在终端打印各前沿每个解的三目标（不打印各层个体数摘要）。
    """
    obj = np.asarray(obj, dtype=float)
    rows = []
    for fi, front in enumerate(fronts):
        for idx in front:
            ii = int(idx)
            rows.append(
                (
                    fi,
                    ii,
                    float(obj[ii, 0]),
                    float(obj[ii, 1]),
                    float(obj[ii, 2]),
                )
            )
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                ["front_rank", "individual_index", "Cmax", "T_total", "dev"]
            )
            w.writerows(rows)
        print(f"[Algo] 各前沿目标真实值已写入: {csv_path}")
    if print_stdout:
        for fi, front in enumerate(fronts):
            print(f"[Algo] 前沿 {fi}")
            for idx in front:
                ii = int(idx)
                print(
                    f"  individual_index={ii}  "
                    f"Cmax={obj[ii, 0]}  T_total={obj[ii, 1]}  dev={obj[ii, 2]}"
                )


class Algo():
    def __init__(
        self,
        parm_ga,
        parm_fj,
        machine_num,
        tabu_tenure=10,
        *,
        period_layout: int = 1,
        period_schedule: int = 1,
        tabu_inner_max: int = 5,
    ):
        self.generation = parm_ga[0]
        self.popsize = parm_ga[1]
        self.Pcmax = parm_ga[2]
        self.Pcmin = parm_ga[3]
        self.Pmmax = parm_ga[4]
        self.Pmmin = parm_ga[5]
        self.fj = parm_fj[0]
        self.work = parm_fj[1][0]  # 初始顺序工序编码
        self.Tmachinetime = parm_fj[1][1]  # 工序加工情况
        self.tabu_tenure = tabu_tenure
        self.machine_num = machine_num
        self.migration_interval = 10
        # 异步周期：每 period_layout 代触发布局交叉/变异；每 period_schedule 代触发调度交叉/变异（gen 从 0 计）
        self.period_layout = max(1, int(period_layout))
        self.period_schedule = max(1, int(period_schedule))
        # 每代在「达到周期」时，对第一前沿最多做禁忌搜索的个体数（控制耗时）
        self.tabu_inner_max = max(0, int(tabu_inner_max))

    def _tabu_improve_at_index(
        self,
        ii: int,
        work_j,
        work_m,
        work_t,
        work_lay,
        work_log,
        answer,
        size: int,
    ) -> None:
        """对种群索引 ii 的完整个体做禁忌搜索，并写回 work_*、work_log、answer。"""
        j, m, t, lay, _, _, _ = self.tabu_search(
            np.asarray(work_j[ii], dtype=int),
            np.asarray(work_m[ii], dtype=int),
            np.asarray(work_t[ii], dtype=int),
            np.asarray(work_log[ii], dtype=int),
            np.asarray(work_lay[ii], dtype=int),
        )
        work_j[ii] = np.asarray(j, dtype=int)
        work_m[ii] = np.asarray(m, dtype=int)
        work_t[ii] = np.asarray(t, dtype=int)
        work_lay[ii] = np.asarray(lay, dtype=int)
        pos = create_position(work_lay[ii], size)
        log = calculate_logistics(pos, self.fj.machine_num)
        work_log[ii] = np.asarray(log, dtype=int)
        C_finish, T_total, dev, _, _ = self.fj.calculate(
            work_j[ii], work_m[ii], work_t[ii], work_log[ii]
        )
        answer[ii][0] = C_finish
        answer[ii][1] = T_total
        answer[ii][2] = dev

    # ------------- 你原有的 neighborhood_search / tabu_search / 交叉变异等方法 (保持不变) -------------
    def neighborhood_search(self, best_j, best_m, best_t, best_lay):
        machine_type = random.choice(
            ["single_random_machine", "single_min_machine", "multi_random_machine", "multi_min_machine"])
        neighbor_m = np.copy(best_m)
        neighbor_t = np.copy(best_t)
        if machine_type == "single_random_machine":
            r = np.random.randint(0, len(neighbor_m), 1)[0]
            P = self.Tmachinetime[r]
            n_machine = [P[j] for j in range(0, len(P), 2)]
            n_time = [P[j] for j in range(1, len(P), 2)]
            m = best_m[r]
            candidate_machines = [(n_m, n_t) for n_m, n_t in zip(n_machine, n_time) if n_m != m]
            if candidate_machines:
                new_m, new_t = random.choice(candidate_machines)
                neighbor_m[r] = new_m
                neighbor_t[r] = new_t
        elif machine_type == "single_min_machine":
            r = np.random.randint(0, len(neighbor_m), 1)[0]
            P = self.Tmachinetime[r]
            n_machine = [P[j] for j in range(0, len(P), 2)]
            n_time = [P[j] for j in range(1, len(P), 2)]
            m = best_m[r]
            candidate_machines = [(n_m, n_t) for n_m, n_t in zip(n_machine, n_time) if n_m != m]
            if candidate_machines:
                new_m, new_t = min(candidate_machines, key=lambda x: x[1])
                neighbor_m[r] = new_m
                neighbor_t[r] = new_t
        elif machine_type == "multi_random_machine":
            nm = len(neighbor_m)
            if nm > 1:
                k = 2 if nm == 2 else np.random.randint(2, nm)
                indices = np.random.choice(nm, size=k, replace=False)
            else:
                indices = []
            for r in indices:
                P = self.Tmachinetime[r]
                n_machine = [P[j] for j in range(0, len(P), 2)]
                n_time = [P[j] for j in range(1, len(P), 2)]
                m = best_m[r]
                candidate_machines = [(n_m, n_t) for n_m, n_t in zip(n_machine, n_time) if n_m != m]
                if candidate_machines:
                    new_m, new_t = random.choice(candidate_machines)
                    neighbor_m[r] = new_m
                    neighbor_t[r] = new_t
        elif machine_type == "multi_min_machine":
            nm = len(neighbor_m)
            if nm > 1:
                k = 2 if nm == 2 else np.random.randint(2, nm)
                indices = np.random.choice(nm, size=k, replace=False)
            else:
                indices = []
            for r in indices:
                P = self.Tmachinetime[r]
                n_machine = [P[j] for j in range(0, len(P), 2)]
                n_time = [P[j] for j in range(1, len(P), 2)]
                m = best_m[r]
                candidate_machines = [(n_m, n_t) for n_m, n_t in zip(n_machine, n_time) if n_m != m]
                if candidate_machines:
                    new_m, new_t = min(candidate_machines, key=lambda x: x[1])
                    neighbor_m[r] = new_m
                    neighbor_t[r] = new_t

        job_type = random.choice(["insert_job", "exchange_job"])
        neighbor_j = np.copy(best_j)
        if job_type == "insert_job":
            i = random.randint(0, len(neighbor_j) - 1)
            element = neighbor_j[i]
            neighbor_j = np.delete(neighbor_j, i)
            j = random.randint(0, len(neighbor_j))
            neighbor_j = np.insert(neighbor_j, j, element)
        elif job_type == "exchange_job":
            idx1, idx2 = random.sample(range(len(neighbor_j)), 2)
            neighbor_j[idx1], neighbor_j[idx2] = neighbor_j[idx2], neighbor_j[idx1]

        lay_type = random.choice(["insert_lay", "exchange_lay"])
        neighbor_lay = np.copy(best_lay)
        if lay_type == "insert_lay":
            i = random.randint(0, len(neighbor_lay) - 1)
            element = neighbor_lay[i]
            neighbor_lay = np.delete(neighbor_lay, i)
            j = random.randint(0, len(neighbor_lay))
            neighbor_lay = np.insert(neighbor_lay, j, element)
        elif lay_type == "exchange_lay":
            idx1, idx2 = random.sample(range(len(neighbor_lay)), 2)
            neighbor_lay[idx1], neighbor_lay[idx2] = neighbor_lay[idx2], neighbor_lay[idx1]

        return neighbor_j, neighbor_m, neighbor_t, neighbor_lay

    def tabu_search(self, best_j, best_m, best_t, best_log, best_lay):
        tabu_list = []
        best_C_finish, best_T_total ,best_dev, _, _ = self.fj.calculate(best_j, best_m, best_t, best_log)
        for iter in range(200):
            neighbor_j, neighbor_m, neighbor_t, neighbor_lay = self.neighborhood_search(best_j, best_m, best_t, best_lay)
            _, size = generate_layout(self.machine_num)
            neighbor_pos = create_position(neighbor_lay, size)
            neighbor_log = calculate_logistics(neighbor_pos, self.machine_num)
            neighbor_C_finish, neighbor_T_total, neighbor_dev, _ ,_= self.fj.calculate(neighbor_j, neighbor_m, neighbor_t, neighbor_log)
            key = (tuple(neighbor_j.tolist()), tuple(neighbor_m.tolist()), tuple(neighbor_t.tolist()))
            old_key = (tuple(best_j.tolist()), tuple(best_m.tolist()), tuple(best_t.tolist()))
            if (
                neighbor_C_finish < best_C_finish
                or neighbor_T_total < best_T_total
                or neighbor_dev < best_dev
            ) and key not in tabu_list:
                tabu_list.append(old_key)
                best_j = neighbor_j
                best_m = neighbor_m
                best_t = neighbor_t
                best_lay = neighbor_lay
                best_pos = neighbor_pos
                best_C_finish = neighbor_C_finish
                best_T_total = neighbor_T_total
                best_dev = neighbor_dev
                tabu_list.append(key)
                if len(tabu_list) > self.tabu_tenure:
                    tabu_list.pop(0)
        return best_j, best_m, best_t, best_lay, best_C_finish, best_T_total, best_dev
#OS
    def ipox(self, a, b):
        num = list(set(a))
        index = np.random.randint(0, len(num), 1)[0]
        job_set1 = num[:index + 1]
        job_set2 = num[index + 1:]
        a1, b1 = [], []
        c1, c2 = [], []
        for i in range(len(a)):
            aa = a[i]
            bb = b[i]
            if aa in job_set1:
                a1.append(aa)
                c2.append(aa)
            else:
                a1.append(-1)
            if bb in job_set2:
                b1.append(bb)
                c1.append(bb)
            else:
                b1.append(-1)
        for j in range(len(a)):
            aa = a1[j]
            bb = b1[j]
            if aa == -1:
                a1[j] = c1[0]
                del c1[0]
            if bb == -1:
                b1[j] = c2[0]
                del c2[0]
        return a1, b1

#MS
    def uniform_cross(self, a, b, c, d):
        crossover_mask = np.random.randint(0, 2, len(a))
        a_new = [a[i] if crossover_mask[i] == 0 else b[i] for i in range(len(a))]
        b_new = [b[i] if crossover_mask[i] == 0 else a[i] for i in range(len(b))]
        c_new = [c[i] if crossover_mask[i] == 0 else d[i] for i in range(len(c))]
        d_new = [d[i] if crossover_mask[i] == 0 else c[i] for i in range(len(d))]
        a = a_new
        b = b_new
        c = c_new
        d = d_new
        return a, b, c, d
#LS
    def ls_cycle_cross(self, a, b):
        a = np.array(a)
        b = np.array(b)
        a1 = a.ravel()
        b1 = b.ravel()
        a_new = ["*"] * len(a1)
        b_new = ["*"] * len(b1)
        visited_a1 = [False] * len(a1)
        i = 0
        while visited_a1[i] == False:
            if not visited_a1[i]:
                start_a = a1[i]
                start_b = b1[i]
                a_new[i] = start_b
                b_new[i] = start_a
                visited_a1[i] = True
                next_a_idx = np.where(a1 == start_b)[0][0]
                i = next_a_idx
            else:
                i += 1
            if i >= len(a1):
                break
        for i in range(len(a1)):
            if a_new[i] == "*":
                a_new[i] = a1[i]
            if b_new[i] == "*":
                b_new[i] = b1[i]
        return a_new, b_new

#LS\OS
    def right_mul(self, a):
        loc = random.sample(range(len(a)), 2)
        loc.sort()
        aa = a[loc[0]:loc[1]]
        a1 = aa[:-1]
        a1 = np.insert(a1, 0, aa[-1])
        a[loc[0]:loc[1]] = a1
        return a
#MS
    def random_mul(self, machine, machine_time):
        n = len(machine)
        if n <= 1:
            return machine, machine_time
        k = 2 if n == 2 else np.random.randint(2, n)
        indices = np.random.choice(n, size=k, replace=False)
        for r in indices:
            P = self.Tmachinetime[r]
            n_machine = [P[j] for j in range(0, len(P), 2)]
            n_time = [P[j] for j in range(1, len(P), 2)]
            m = machine[r]
            candidate_machines = [(n_m, n_t) for n_m, n_t in zip(n_machine, n_time) if n_m != m]
            if candidate_machines:
                new_m, new_t = random.choice(candidate_machines)
                machine[r] = new_m
                machine_time[r] = new_t
        return machine, machine_time

    # def rand_choose(self, p):
    #     x = np.random.rand()
    #     q = 0
    #     for i, px in enumerate(p):
    #         q += px
    #         if x <= q:
    #             break
    #     return i

    def replace_non_numeric(self, max):
        if isinstance(max, list):
            return [self.replace_non_numeric(x) for x in max]
        else:
            return -1 if max == '*' else max

    # ------------- 新增的多目标辅助方法（用于在 ga_total 中执行 NSGA-II） -------------
    def evaluate_individuals(self, work_j, work_m, work_t, work_log):
        """
        输入：数组形式的个体列表（与原来数据结构兼容）
        返回：numpy (N,3) 每一行 [Cmax, T_total, load_std]
        """
        objs = np.zeros((len(work_j),3), dtype=float)
        for idx in range(len(work_j)):
            job = work_j[idx]
            machine = work_m[idx]
            machinetime = work_t[idx]
            log = work_log[idx]
            C_finish,  T_total, dev, _, _ = self.fj.calculate(job, machine, machinetime, log)
            objs[idx, 0] = float(C_finish)
            objs[idx, 1] = float(T_total)
            objs[idx, 2] = float(dev)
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
        """
        objectives: numpy (N, M)
        front: list of indices
        返回 dict index->distance
        """
        dist = {}  # 存储个体的拥挤度
        M = objectives.shape[1]  # 目标维度数
        # 遍历所有前沿层
        for layer in fronts:
            # if len(layer) == 0:
            #     continue  # 如果当前前沿层为空，跳过
            # 获取当前前沿层的目标值
            front_objs = objectives[layer]

            for m in range(M):
                vals = front_objs[:, m]
                sorted_local = np.argsort(vals)
                fmin = vals[sorted_local[0]]
                fmax = vals[sorted_local[-1]]
                dist[layer[sorted_local[0]]] = float('inf')
                dist[layer[sorted_local[-1]]] = float('inf')
                # dist[tuple(fronts[sorted_local[0]])] = float('inf')
                # dist[tuple(fronts[sorted_local[-1]])] = float('inf')

                if fmax == fmin:
                    continue
                for k in range(1, len(sorted_local) - 1):
                    idx_k = layer[sorted_local[k]]
                    prev_val = vals[sorted_local[k - 1]]
                    next_val = vals[sorted_local[k + 1]]
                    # dist[idx_k] += (next_val - prev_val) / (fmax - fmin)
                    # 计算拥挤度
                    dist[idx_k] = dist.get(idx_k, 0.0) + (next_val - prev_val) / (fmax - fmin)

        return dist



    def calculate_fitness(self, ranks, crowd, epsilon=1e-6):
        """
        计算每个个体的适应度 f_i = 1 / (rank_i + 1 / (CD_i + epsilon))
        """
        N = len(ranks)
        fitness = np.zeros(N)
        for i in range(N):
            rank_i = ranks[i]
            CD_i = crowd.get(i, 0.0)  # 获取拥挤度，默认值为 0
            fitness[i] = 1 / (rank_i + 1 / (CD_i + epsilon))
        return fitness

    def roulette_wheel_selection(self, fitness):
        """
        轮盘赌选择，根据适应度选择个体。
        返回选择的个体索引。
        """
        total_fitness = np.sum(fitness)
        selection_probs = fitness / total_fitness  # 计算选择概率
        selected_indices = np.random.choice(len(fitness),self.popsize,p=selection_probs,replace=False)
        return selected_indices

    def nsga2_environmental_selection(self, objectives, fronts, popsize):
        """
        标准 NSGA-II 环境选择（Deb 2002）：
        合并种群按非支配前沿逐层接收；最后一层若超出容量，按拥挤度从大到小截断。
        """
        chosen = []
        for F in fronts:
            if not F:
                continue
            if len(chosen) + len(F) <= popsize:
                chosen.extend(F)
            else:
                remain = popsize - len(chosen)
                cd = self.calculate_crowding_distance(objectives, [F])
                sorted_f = sorted(
                    F,
                    key=lambda ix: (cd.get(ix, 0.0), ix),
                    reverse=True,
                )
                chosen.extend(sorted_f[:remain])
                break
        if len(chosen) < popsize:
            n_tot = len(objectives)
            extra = [i for i in range(n_tot) if i not in set(chosen)]
            for i in extra:
                if len(chosen) >= popsize:
                    break
                chosen.append(i)
        return chosen[:popsize]

    # def elite_selection(self, fitness, elite_fraction=0.1):
    #     """
    #     精英选择，选择适应度最好的前 10% 个体。
    #     """
    #     # 按适应度排序
    #     sorted_indices = np.argsort(fitness)[::-1]  # 从高到低排序
    #     elite_size = int(self.popsize * elite_fraction)
    #     elite_indices = sorted_indices[:elite_size]
    #     return elite_indices
    #
    # def mixed_selection(self,ranks, crowd, epsilon=1e-6, elite_fraction=0.1):
    #     """
    #     混合选择策略：轮盘赌选择 + 精英选择。
    #     返回选择的个体索引。
    #     """
    #     # 1. 计算适应度
    #     fitness = self.calculate_fitness(ranks, crowd, epsilon)
    #
    #     # 2. 轮盘赌选择
    #     selected_by_roulette = self.roulette_wheel_selection(fitness)
    #
    #     # 3. 精英选择
    #     elite_indices = self.elite_selection(fitness, elite_fraction)
    #
    #     # 4. 按适应度对选中的个体进行排序（按从低到高的顺序）
    #     sorted_selected_indices = sorted(selected_by_roulette, key=lambda i: fitness[i])
    #
    #     # 5. 替换适应度排名靠后的个体
    #     # 我们将精英个体替换掉轮盘赌选择中的适应度最差的个体
    #     for i in range(len(elite_indices)):
    #         # 替换轮盘赌选择中适应度最差的个体
    #         sorted_selected_indices[i] = elite_indices[i]
    #
    #     return sorted_selected_indices

    def calculate_spacing(self,pareto_obj):
        pareto_obj = np.asarray(pareto_obj, dtype=float)
        if pareto_obj.size == 0:
            return 0.0
        pareto_obj = np.unique(pareto_obj, axis=0)
        N = len(pareto_obj)
        if N <= 1:
            return 0.0
        pareto_obj = normalize_pareto_minmax(pareto_obj)
        distances = np.zeros(N)
        for i in range(N):
            diffs = np.linalg.norm(pareto_obj[i] - pareto_obj, axis=1)
            diffs[i] = np.inf
            distances[i] = np.min(diffs)
        mean_distance = np.mean(distances)
        SP = np.sqrt(np.sum((distances - mean_distance) ** 2) / (N - 1))
        return float(SP)


    def hypervolume(self, PF):
        """
        计算超体积 (HV) 的安全近似值（最小化问题）。

        说明：
        - 旧实现依赖 SciPy/Qhull (ConvexHull)；在部分环境会导入失败或段错误。
        - 这里改为 Monte Carlo 估计：在参考立方体中采样，估计被 PF 支配区域的体积分数。
        - 归一化后参考点为 HV_REFERENCE_POINT（默认 (1.1, 1.1, 1.1)）；目标维数 m≠3 时每维仍为 1.1。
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
        reference_point = (
            HV_REFERENCE_POINT.copy()
            if m == HV_REFERENCE_POINT.shape[0]
            else np.full(m, 1.1, dtype=float)
        )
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

    # def hypervolume(self,PF):
    #     """
    #     计算多目标优化解集的超体积（Hypervolume）。
    #
    #     参数:
    #     PF (numpy.ndarray): 解集，形状为 (n, m)，n 是解的数量，m 是目标数。
    #     reference_point (numpy.ndarray): 参考点，形状为 (m,)。
    #
    #     返回:
    #     float: 计算得到的超体积
    #     """
    #     if len(PF) < 4:
    #         volume = 0
    #     # 1. 确保解集的目标值在目标空间内
    #     # 通过减去参考点来进行转换，将所有解与参考点的相对距离转换为正的值
    #     else:
    #         min_vals = np.min(PF, axis=0)
    #         max_vals = np.max(PF, axis=0)
    #         # 对解集进行线性归一化
    #         normalized_PF = (PF - min_vals) / (max_vals - min_vals)
    #
    #         reference_point = np.ones(PF.shape[1])
    #
    #         shifted_PF = reference_point - normalized_PF
    #
    #         # 2. 计算解集的凸包
    #         hull = ConvexHull(shifted_PF)
    #
    #         # 3. 计算凸包的体积（勒贝格测度）
    #         volume = hull.volume
    #
    #     return volume

    # def hypervolume(self,objs):
    #     """
    #     计算超体积 (Hypervolume)
    #     :param objs: 解集，形状为 (N, M)，其中 N 是解的数量，M 是目标空间的维度
    #     :return: 超体积值
    #     """
    #     # 提取最差点（目标空间中的最大值点）
    #     reference_point = np.max(objs, axis=0)
    #
    #     # 对解集进行排序，按目标空间的每个维度降序排序
    #     sorted_objs = np.array(sorted(objs.tolist, reverse=True))
    #
    #     # 计算解集的凸包
    #     hull = ConvexHull(sorted_objs)
    #
    #     # 获取凸包的体积
    #     volume = hull.volume  # ConvexHull计算的超体积
    #     return volume
    def migration(self, populations):

        # 定义迁移的比例，例如每次迁移交换10%的个体
        migration_rate = 0.1

        # 随机选择两个种群进行迁移
        pop_idx_1, pop_idx_2 = random.sample(range(len(populations)), 2)
        pop1 = populations[pop_idx_1]
        pop2 = populations[pop_idx_2]

        # 计算每个种群需要交换的个体数
        num_migrants = int(self.popsize * migration_rate)

        # 随机选择迁移的个体
        migrants_from_pop1 = random.sample(pop1, num_migrants)
        migrants_from_pop2 = random.sample(pop2, num_migrants)

        # 交换这两个种群的个体
        for i in range(num_migrants):
            # 交换个体
            pop1.remove(migrants_from_pop1[i])
            pop1.append(migrants_from_pop2[i])
            pop2.remove(migrants_from_pop2[i])
            pop2.append(migrants_from_pop1[i])


        # 定义迁移的比例，例如每次迁移交换10%的个体
        # migration_rate = 0.1
        # num_populations = len(populations)
        # for i in range(0, num_populations, 2):
        #     pop1 = populations[i]
        #     pop2 = populations[i + 1]
        #     # 随机选择两个种群进行迁移
        #
        #     # 计算每个种群需要交换的个体数
        #     num_migrants = int(self.popsize * migration_rate)
        #
        #     # 随机选择迁移的个体
        #     migrants_from_pop1 = random.sample(pop1, num_migrants)
        #     migrants_from_pop2 = random.sample(pop2, num_migrants)
        #
        # # 交换这两个种群的个体
        #     for j in range(num_migrants):
        #         # 交换个体
        #         pop1.remove(migrants_from_pop1[j])
        #         pop1.append(migrants_from_pop2[j])
        #         pop2.remove(migrants_from_pop2[j])
        #         pop2.append(migrants_from_pop1[j])
        #
        # print(f"Migration completed between population {i} and {i+1}")

    # ------------- ga_total：异步协同进化 + 协同适应度 + 轮盘赌环境选择 + 末代禁忌搜索 -------------
    def ga_total(
        self,
        pareto_fronts_csv: str | None = None,
        print_pareto_fronts: bool = True,
        *,
        final_tabu: bool = True,
    ):
        """
        最大迭代代数：parm_ga[0]（generation），由调用方设定。

        子种群划分：索引 i 上 work_lay[i]（布局）与 work_j/m/t[i]（调度）组合为完整解并计算三目标（协同适应度）。

        异步更新：gen % self.period_layout == 0 时对本代子代执行布局交叉/变异；gen % self.period_schedule == 0
        时执行调度交叉/变异；否则对应变量保持父代拷贝。二者均为 1 时与每代同时更新两部分的经典 GA 一致。

        禁忌搜索（流程图「局部搜索」）：当本代至少有一个子种群达到进化周期（update_lay 或 update_sched）时，
        在轮盘赌环境选择之后，对当前种群第一前沿中至多 tabu_inner_max 个个体执行 tabu_search。

        final_tabu：为 True 时在迭代结束后对最终第一前沿全体再跑禁忌搜索（与旧版一致，便于指标对比）；为 False 则仅依赖环内禁忌。

        pareto_fronts_csv / print_pareto_fronts：写出或打印各前沿三目标（默认指环内禁忌之后、末代禁忌之前的最终种群 obj；若 final_tabu=True，末代禁忌在导出之后执行，见前文 CSV 说明）。

        每代：父代+子代合并 → 非支配排序与拥挤度 → 轮盘赌环境选择保留 popsize 个完整个体 →（条件满足时）环内禁忌。
        """
        size = int(math.ceil(math.sqrt(self.machine_num + 1)))
        square = int(math.pow(size, 2))
        answer = [[[] for _ in range(3)] for _ in range(self.popsize)]

        work_j, work_j1 = np.zeros((self.popsize, len(self.work)), dtype=int), np.zeros(
            (self.popsize, len(self.work)), dtype=int
        )
        work_m, work_m1 = np.zeros((self.popsize, len(self.work)), dtype=int), np.zeros(
            (self.popsize, len(self.work)), dtype=int
        )
        work_t, work_t1 = np.zeros((self.popsize, len(self.work)), dtype=int), np.zeros(
            (self.popsize, len(self.work)), dtype=int
        )
        work_lay, work_lay1 = np.zeros((self.popsize, square), dtype=int), np.zeros(
            (self.popsize, square), dtype=int
        )
        work_pos = [[] for _ in range(self.popsize)]
        work_pos1 = [[] for _ in range(self.popsize)]
        work_log = np.zeros(
            (self.popsize, (self.fj.machine_num + 1), (self.fj.machine_num + 1)), dtype=int
        )
        work_log1 = np.zeros(
            (self.popsize, (self.fj.machine_num + 1), (self.fj.machine_num + 1)), dtype=int
        )

        for gen in range(self.generation):
            if gen < 1:
               
                for i in range(self.popsize):
                    job, machine, machinetime = self.fj.creat()
                    layout, size = generate_layout(self.fj.machine_num)
                    position = create_position(layout, size)
                    logistics = calculate_logistics(position, self.fj.machine_num)

                    C_finish, T_total, dev, Lp, ro = self.fj.calculate(
                        job, machine, machinetime, logistics
                    )

                    answer[i][0] = C_finish
                    answer[i][1] = T_total
                    answer[i][2] = dev

                    work_j[i] = job
                    work_m[i] = machine
                    work_t[i] = machinetime
                    work_lay[i] = layout
                    work_pos[i] = position
                    work_log[i] = logistics

            alpha = 2
            beta = 8
            objs = self.evaluate_individuals(work_j, work_m, work_t, work_log)
            front, ranks = self.fast_nondominated_sort(objs)
            crowd = self.calculate_crowding_distance(objs, front)
            fitness = self.calculate_fitness(ranks, crowd)

            pc = [0] * self.popsize
            pm = [0] * self.popsize
            for i in range(len(fitness)):
                pc[i] = self.Pcmin + (self.Pcmax - self.Pcmin) * (
                    1 - np.exp(-alpha * fitness[i])
                )
                pm[i] = self.Pmmin + (self.Pmmax - self.Pmmin) * (
                    1 - np.exp(-beta * fitness[i])
                )

            update_lay = gen % self.period_layout == 0
            update_sched = gen % self.period_schedule == 0

            answer1 = [[[] for _ in range(3)] for _ in range(self.popsize)]
            for i in range(0, self.popsize, 2):
                w1, w2 = work_j[i].tolist(), work_j[i + 1].tolist()
                m1, m2 = work_m[i].tolist(), work_m[i + 1].tolist()
                t1, t2 = work_t[i].tolist(), work_t[i + 1].tolist()
                lay1, lay2 = work_lay[i].tolist(), work_lay[i + 1].tolist()

                pck1 = pc[i]
                r = np.random.rand()
                if update_sched and update_lay:
                    if r < pck1:
                        w1, w2 = self.ipox(w1, w2)
                        m1, m2, t1, t2 = self.uniform_cross(m1, m2, t1, t2)
                        lay1, lay2 = self.ls_cycle_cross(lay1, lay2)
                elif update_sched:
                    if r < pck1:
                        w1, w2 = self.ipox(w1, w2)
                        m1, m2, t1, t2 = self.uniform_cross(m1, m2, t1, t2)
                elif update_lay:
                    if r < pck1:
                        lay1, lay2 = self.ls_cycle_cross(lay1, lay2)

                pmk1, pmk2 = pm[i], pm[i + 1]
                if update_sched and update_lay:
                    if np.random.rand() < pmk1:
                        w1 = self.right_mul(w1)
                        lay1 = self.right_mul(lay1)
                        m1, t1 = self.random_mul(m1, t1)
                    if np.random.rand() < pmk2:
                        w2 = self.right_mul(w2)
                        lay2 = self.right_mul(lay2)
                        m2, t2 = self.random_mul(m2, t2)
                elif update_sched:
                    if np.random.rand() < pmk1:
                        w1 = self.right_mul(w1)
                        m1, t1 = self.random_mul(m1, t1)
                    if np.random.rand() < pmk2:
                        w2 = self.right_mul(w2)
                        m2, t2 = self.random_mul(m2, t2)
                elif update_lay:
                    if np.random.rand() < pmk1:
                        lay1 = self.right_mul(lay1)
                    if np.random.rand() < pmk2:
                        lay2 = self.right_mul(lay2)

                pos1 = create_position(lay1, size)
                pos2 = create_position(lay2, size)
                log1 = calculate_logistics(pos1, self.fj.machine_num)
                log2 = calculate_logistics(pos2, self.fj.machine_num)

                C_finish, T_total, dev, Lp, ro = self.fj.calculate(w1, m1, t1, log1)
                work_j1[i] = w1
                work_m1[i] = m1
                work_t1[i] = t1
                work_lay1[i] = lay1
                work_pos1[i] = pos1
                work_log1[i] = log1
                answer1[i][0] = C_finish
                answer1[i][1] = T_total
                answer1[i][2] = dev

                C_finish, T_total, dev, Lp, ro = self.fj.calculate(w2, m2, t2, log2)
                work_j1[i + 1] = w2
                work_m1[i + 1] = m2
                work_t1[i + 1] = t2
                work_lay1[i + 1] = lay2
                work_pos1[i + 1] = pos2
                work_log1[i + 1] = log2
                answer1[i + 1][0] = C_finish
                answer1[i + 1][1] = T_total
                answer1[i + 1][2] = dev

            work_j2, work_m2, work_t2 = np.vstack((work_j, work_j1)), np.vstack(
                (work_m, work_m1)
            ), np.vstack((work_t, work_t1))
            work_lay2, work_log2 = np.vstack((work_lay, work_lay1)), np.vstack(
                (work_log, work_log1)
            )
            work_pos2 = work_pos + work_pos1

            answer2 = answer1 + answer

            objs_new = self.evaluate_individuals(work_j2, work_m2, work_t2, work_log2)
            front_new, ranks_merged = self.fast_nondominated_sort(objs_new)
            crowd_merged = self.calculate_crowding_distance(objs_new, front_new)
            fitness_merged = self.calculate_fitness(ranks_merged, crowd_merged)
            indices = self.roulette_wheel_selection(fitness_merged)

            answer3 = [[[] for _ in range(3)] for _ in range(self.popsize)]
            for k in range(self.popsize):
                idx = indices[k]
                work_j[k] = work_j2[idx]
                work_m[k] = work_m2[idx]
                work_t[k] = work_t2[idx]
                answer3[k][0] = answer2[idx][0]
                answer3[k][1] = answer2[idx][1]
                answer3[k][2] = answer2[idx][2]
                work_lay[k] = work_lay2[idx]
                work_pos[k] = work_pos2[idx]
                work_log[k] = work_log2[idx]

            for i in range(self.popsize):
                answer[i][0] = answer3[i][0]
                answer[i][1] = answer3[i][1]
                answer[i][2] = answer3[i][2]

            # 局部搜索（禁忌）：仅当至少一个子种群本代达到进化周期时，对当前第一前沿优良个体做 tabu
            if (
                self.tabu_inner_max > 0
                and (update_lay or update_sched)
            ):
                objs_sel = self.evaluate_individuals(work_j, work_m, work_t, work_log)
                fronts_sel, _r = self.fast_nondominated_sort(objs_sel)
                if fronts_sel and fronts_sel[0]:
                    cap = min(self.tabu_inner_max, len(fronts_sel[0]))
                    for ii in fronts_sel[0][:cap]:
                        self._tabu_improve_at_index(
                            int(ii),
                            work_j,
                            work_m,
                            work_t,
                            work_lay,
                            work_log,
                            answer,
                            size,
                        )

        # 输出最终的帕累托解集
        obj = self.evaluate_individuals(work_j, work_m, work_t, work_log)
        fronts_best, rank_best = self.fast_nondominated_sort(obj)
        _dump_pareto_fronts_objectives(
            obj,
            fronts_best,
            csv_path=pareto_fronts_csv,
            print_stdout=print_pareto_fronts,
        )
        pareto_front = fronts_best[0]

        pareto_j = [work_j[i] for i in pareto_front]
        pareto_m = [work_m[i] for i in pareto_front]
        pareto_t = [work_t[i] for i in pareto_front]
        pareto_log = [work_log[i] for i in pareto_front]
        pareto_lay = [work_lay[i] for i in pareto_front]

        if final_tabu:
            for i in range(len(pareto_front)):
                pareto_j[i], pareto_m[i], pareto_t[i], pareto_lay[i], C_finish, T_total, dev = (
                    self.tabu_search(
                        pareto_j[i],
                        pareto_m[i],
                        pareto_t[i],
                        pareto_log[i],
                        pareto_lay[i],
                    )
                )
                position = create_position(pareto_lay[i], size)
                pareto_log[i] = calculate_logistics(position, self.fj.machine_num)

        pareto_obj = self.evaluate_individuals(pareto_j, pareto_m, pareto_t, pareto_log)

        N = len(pareto_obj)
        SP = self.calculate_spacing(pareto_obj)
        HV = self.hypervolume(pareto_obj)
        IGD = compute_igd_normalized_pareto(pareto_obj)

        print("非支配解数量 (N):", N)
        print("间距 (SP):", SP)
        print("超体积 (HV):", HV)
        print("IGD (归一化):", IGD)

        return obj, pareto_obj, N, SP, HV, IGD


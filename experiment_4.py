import argparse
import os
import time

import numpy as np
import pandas as pd

from encode_data_Jobset import parse_Jobset
from encode_data_Layout import generate_layout, create_position, calculate_logistics

from nsga2_core import NSGA2

from decode_fjspt_random import fj0 as Fj0
from decode_fjspt_free import fj1 as Fj1
from decode_fjspt_arrive import fj2 as Fj2
from decode_fjspt_agv_gene import fj_agv_gene

from agv_gene_nsga2 import NSGA2_AGVGene_FixedLogistics, NSGA2_AGVGene_JointFLP


class Fj2WithFixedLogistics:
    """
    用 fj2 做在线动态决策；但当 fixed_logistics 非空时，忽略入参 logistics。

    目的：保证在“静态 FLP”范式下，尽管 NSGA2 内层仍会演化 layout，
    目标函数仍严格基于你选定的固定 layout（论文口径）。
    """

    def __init__(self, job_num, machine_num, agv_num, parm_data, fixed_logistics=None):
        self.job_num = job_num
        self.machine_num = machine_num
        self.agv_num = agv_num
        self.fixed_logistics = fixed_logistics

        self._fj2 = Fj2(job_num, machine_num, agv_num, parm_data)

    def creat(self):
        return self._fj2.creat()

    def calculate(self, job, machine, machinetime, logistics):
        logs = self.fixed_logistics if self.fixed_logistics is not None else logistics
        return self._fj2.calculate(job, machine, machinetime, logs)


class FjOfflineAgvPlan:
    """
    “AGV 一起优化”的可行实现（不改你现有算法代码）：
    对同一个 (job, machine, machinetime) 调度方案，分别用 fj0/fj1/fj2
    生成三种具体 AGV 搬运分配方案，并按 (Cmax, T_total, dev) 字典序取最小。

    当 fixed_logistics 非空时：忽略入参 logistics，强制使用固定 layout logistics。
    """

    def __init__(self, job_num, machine_num, agv_num, parm_data, fixed_logistics=None):
        self.job_num = job_num
        self.machine_num = machine_num
        self.agv_num = agv_num
        self.fixed_logistics = fixed_logistics

        self._fj0 = Fj0(job_num, machine_num, agv_num, parm_data)
        self._fj1 = Fj1(job_num, machine_num, agv_num, parm_data)
        self._fj2 = Fj2(job_num, machine_num, agv_num, parm_data)

    def creat(self):
        # OS/MS 的生成与 AGV 调度策略无关，直接复用 fj2 的 creat 逻辑即可
        return self._fj2.creat()

    def calculate(self, job, machine, machinetime, logistics):
        logs = self.fixed_logistics if self.fixed_logistics is not None else logistics

        r0 = self._fj0.calculate(job, machine, machinetime, logs)
        r1 = self._fj1.calculate(job, machine, machinetime, logs)
        r2 = self._fj2.calculate(job, machine, machinetime, logs)

        # 三目标均为最小化：先比 Cmax，再比 T_total，再比 dev(load_total)
        k0 = (float(r0[0]), float(r0[1]), float(r0[2]))
        k1 = (float(r1[0]), float(r1[1]), float(r1[2]))
        k2 = (float(r2[0]), float(r2[1]), float(r2[2]))

        if k0 <= k1 and k0 <= k2:
            return r0
        if k1 <= k0 and k1 <= k2:
            return r1
        return r2


def pareto_best_values(pareto_obj: np.ndarray):
    pareto_obj = np.asarray(pareto_obj, dtype=float)
    if pareto_obj.size == 0:
        return {"best_Cmax": float("inf"), "best_Ttotal": float("inf"), "best_dev": float("inf")}
    return {
        "best_Cmax": float(np.min(pareto_obj[:, 0])),
        "best_Ttotal": float(np.min(pareto_obj[:, 1])),
        "best_dev": float(np.min(pareto_obj[:, 2])),
    }


def run_nsga2_once(
    job_num,
    machine_num,
    job,
    Tmachinetime,
    agv_num,
    logistics_fixed_or_none,
    ga_params,
    agv_mode: str,
):
    """
    agv_mode:
      - "offline"：AGV一起优化（fj0/fj1/fj2 里选最优的具体搬运分配）
      - "online" ：AGV在线动态决策（只用 fj2）
    """
    # parm_data: (job, Tmachinetime, logistics_placeholder)
    # 如果 fixed_logistics 非空：我们的 fj wrapper 会忽略入参 logistics，因此 parm_data[2] 仅作占位。
    # 如果 fixed_logistics 为空：A5 内层会演化 layout 并在 ga_total 内部重新计算 logistics，
    # 这里同样只需要一个可用的占位矩阵即可。
    if logistics_fixed_or_none is not None:
        logistics_placeholder = logistics_fixed_or_none
    else:
        layout_tmp, size_tmp = generate_layout(machine_num)
        pos_tmp = create_position(layout_tmp, size_tmp)
        logistics_placeholder = calculate_logistics(pos_tmp, machine_num)

    parm_data = (job, Tmachinetime, logistics_placeholder)

    if agv_mode == "offline":
        fj = FjOfflineAgvPlan(job_num, machine_num, agv_num, parm_data, fixed_logistics=logistics_fixed_or_none)
    elif agv_mode == "online":
        fj = Fj2WithFixedLogistics(job_num, machine_num, agv_num, parm_data, fixed_logistics=logistics_fixed_or_none)
    else:
        raise ValueError(f"Unknown agv_mode: {agv_mode}")

    parm_ga = ga_params
    parm_fj = [fj, (job, Tmachinetime)]
    solver = NSGA2(parm_ga, parm_fj, machine_num)

    t0 = time.perf_counter()
    obj, pareto_obj, N, SP, HV, IGD = solver.ga_total()
    elapsed_s = time.perf_counter() - t0

    best = pareto_best_values(pareto_obj)
    return {
        "N": float(N),
        "SP": float(SP),
        "HV": float(HV),
        "IGD": float(IGD),
        "best_Cmax": best["best_Cmax"],
        "best_Ttotal": best["best_Ttotal"],
        "best_dev": best["best_dev"],
        "time_s": float(elapsed_s),
    }


def run_agvgene_fixed_once(
    job_num,
    machine_num,
    job,
    Tmachinetime,
    agv_num,
    logistics_fixed,
    ga_params,
    Pcmax: float,
    Pmmax: float,
):
    """
    P1: FLP静态 + (OS/MS + agv_gene) 离线优化
    """
    fj = fj_agv_gene(job_num, machine_num, agv_num, (job, Tmachinetime, logistics_fixed))
    solver = NSGA2_AGVGene_FixedLogistics(
        parm_ga=ga_params,
        fj=fj,
        machine_num=machine_num,
        agv_num=agv_num,
        logistics_fixed=logistics_fixed,
        Pcmax=Pcmax,
        Pmmax=Pmmax,
    )
    t0 = time.perf_counter()
    obj, pareto_obj, N, SP, HV, IGD = solver.ga_total()
    elapsed_s = time.perf_counter() - t0
    best = pareto_best_values(pareto_obj)
    return {
        "N": float(N),
        "SP": float(SP),
        "HV": float(HV),
        "IGD": float(IGD),
        "best_Cmax": best["best_Cmax"],
        "best_Ttotal": best["best_Ttotal"],
        "best_dev": best["best_dev"],
        "time_s": float(elapsed_s),
    }


def run_agvgene_joint_once(
    job_num,
    machine_num,
    job,
    Tmachinetime,
    agv_num,
    ga_params,
    Pcmax: float,
    Pmmax: float,
):
    """
    P3: FLP + (OS/MS + agv_gene) 离线联合优化
    """
    # decoder doesn't need logistics at init; logistics are computed per individual by the solver.
    fj = fj_agv_gene(job_num, machine_num, agv_num, (job, Tmachinetime, None))
    solver = NSGA2_AGVGene_JointFLP(
        parm_ga=ga_params,
        fj=fj,
        machine_num=machine_num,
        agv_num=agv_num,
        Pcmax=Pcmax,
        Pmmax=Pmmax,
    )
    t0 = time.perf_counter()
    obj, pareto_obj, N, SP, HV, IGD = solver.ga_total()
    elapsed_s = time.perf_counter() - t0
    best = pareto_best_values(pareto_obj)
    return {
        "N": float(N),
        "SP": float(SP),
        "HV": float(HV),
        "IGD": float(IGD),
        "best_Cmax": best["best_Cmax"],
        "best_Ttotal": best["best_Ttotal"],
        "best_dev": best["best_dev"],
        "time_s": float(elapsed_s),
    }


def main():
    parser = argparse.ArgumentParser(description="Experiment 4: FLP paradigms + AGV modes")
    parser.add_argument("--data_dir", default="newdata")
    parser.add_argument("--runs", type=int, default=5, help="Independent runs per paradigm")
    parser.add_argument("--layout_candidates", type=int, default=10, help="Candidate layouts for static FLP selection")
    parser.add_argument("--select_generation", type=int, default=15, help="NSGA2 generation for selecting static FLP")
    parser.add_argument("--select_popsize", type=int, default=30, help="NSGA2 popsize for selecting static FLP")
    parser.add_argument("--generation", type=int, default=50, help="NSGA2 generation for final paradigms")
    parser.add_argument("--popsize", type=int, default=100, help="NSGA2 popsize for final paradigms")
    parser.add_argument("--Pcmax", type=float, default=0.6)
    parser.add_argument("--Pcmin", type=float, default=0.3)
    parser.add_argument("--Pmmax", type=float, default=0.1)
    parser.add_argument("--Pmmin", type=float, default=0.05)
    parser.add_argument("--max_instances", type=int, default=0, help="0 means all instances")
    parser.add_argument(
        "--instances",
        nargs="+",
        default=None,
        metavar="FILE",
        help="只运行指定的算例文件名（位于 data_dir 下），例如 Mk03.txt；与 --max_instances 互斥优先本项",
    )
    parser.add_argument(
        "--out",
        default="all_results_4.csv",
        help="主结果 CSV 路径（默认 all_results_4.csv）",
    )
    # 与 experiment_3 相同主表；另存扩展列（P*_best_Cmax 等）时使用
    parser.add_argument(
        "--extended_csv",
        default="",
        help="If non-empty, also save full metrics (P1_* …, FLP_static_*) to this path",
    )
    args = parser.parse_args()

    # 在 N/SP/HV 基础上增加归一化 IGD（与 experiment_3 列顺序一致扩展）
    COLUMNS_EXP3 = [
        "Instance",
        "A1_N",
        "A1_SP",
        "A1_HV",
        "A1_IGD",
        "A2_N",
        "A2_SP",
        "A2_HV",
        "A2_IGD",
        "A3_N",
        "A3_SP",
        "A3_HV",
        "A3_IGD",
        "A4_N",
        "A4_SP",
        "A4_HV",
        "A4_IGD",
        "A5_N",
        "A5_SP",
        "A5_HV",
        "A5_IGD",
        "A6_N",
        "A6_SP",
        "A6_HV",
        "A6_IGD",
    ]
    PID_TO_A = {"P1": "A1", "P2": "A2", "P3": "A3", "P4": "A4"}

    data_dir = args.data_dir
    all_txt = sorted([f for f in os.listdir(data_dir) if f.endswith(".txt")])
    if args.instances is not None:
        instances = []
        for name in args.instances:
            if name not in all_txt:
                raise SystemExit(f"[experiment_4] data_dir 中找不到算例: {name!r}（可用: {all_txt[:5]} ...）")
            instances.append(name)
    else:
        instances = all_txt
        if args.max_instances and args.max_instances > 0:
            instances = instances[: args.max_instances]

    # agv 数量口径：max(1, machine_num//2)
    # GA 参数（A5）
    ga_params_full = [args.generation, args.popsize, args.Pcmax, args.Pcmin, args.Pmmax, args.Pmmin]
    ga_params_select = [args.select_generation, args.select_popsize, args.Pcmax, args.Pcmin, args.Pmmax, args.Pmmin]

    all_rows_exp3 = []
    all_rows_extended = []

    for instance in instances:
        instance_path = os.path.join(data_dir, instance)
        print(f"[experiment_4] Running instance: {instance}")

        job_num, machine_num, job, Tmachinetime = parse_Jobset(instance_path)
        agv_num = max(1, machine_num // 2)

        # ------------------------------
        # 外层：FLP静态最优（只用 Cmax 最小）
        # ------------------------------
        static_best = None
        static_best_layout = None
        static_best_logistics = None

        for k in range(args.layout_candidates):
            layout, size = generate_layout(machine_num)
            pos = create_position(layout, size)
            logistics = calculate_logistics(pos, machine_num)

            # 在“AGV一起优化=AGV基因”口径下：
            # 进行一次较轻量的 NSGA2，取 Pareto 解集的 best_Cmax 作为该布局的得分。
            metrics = run_agvgene_fixed_once(
                job_num=job_num,
                machine_num=machine_num,
                job=job,
                Tmachinetime=Tmachinetime,
                agv_num=agv_num,
                logistics_fixed=logistics,
                ga_params=ga_params_select,
                Pcmax=args.Pcmax,
                Pmmax=args.Pmmax,
            )

            score_cmax = metrics["best_Cmax"]
            print(f"[experiment_4]   layout_candidate={k} best_Cmax={score_cmax}")

            if static_best is None or score_cmax < static_best:
                static_best = score_cmax
                static_best_layout = layout
                static_best_logistics = logistics

        assert static_best_logistics is not None
        print(f"[experiment_4] Selected static FLP layout: best_Cmax={static_best}")

        # ------------------------------
        # 四种范式内层求解（每个范式 runs 次取均值）
        # ------------------------------
        paradigm_defs = {
            # 1) FLP静态最优 + FJSP&AGV一起优化
            "P1": ("offline", static_best_logistics),
            # 2) FLP静态最优 + FJSP优化 + AGV在线动态决策（fj2）
            "P2": ("online", static_best_logistics),
            # 3) FLP、FJSP、AGV一起优化（layout 演化 + offline AGV 选最优搬运方案）
            "P3": ("offline", None),
            # 4) FLP、FJSP优化 + AGV在线动态决策（layout 演化 + fj2）
            "P4": ("online", None),
        }

        inst_key = instance.replace(".txt", "")
        row_exp3 = {"Instance": inst_key}
        # A5/A6：与实验三列结构对齐，本实验无第五、第六种范式
        for ax in ("A5", "A6"):
            row_exp3[f"{ax}_N"] = np.nan
            row_exp3[f"{ax}_SP"] = np.nan
            row_exp3[f"{ax}_HV"] = np.nan
            row_exp3[f"{ax}_IGD"] = np.nan

        row_ext = {
            "Instance": inst_key,
            "FLP_static_selection_best_Cmax": float(static_best),
        }

        for pid, (agv_mode, fixed_logistics) in paradigm_defs.items():
            metrics_list = []
            for r in range(args.runs):
                print(f"[experiment_4]   {pid} run={r+1}/{args.runs}")
                if pid == "P1":
                    metrics = run_agvgene_fixed_once(
                        job_num=job_num,
                        machine_num=machine_num,
                        job=job,
                        Tmachinetime=Tmachinetime,
                        agv_num=agv_num,
                        logistics_fixed=fixed_logistics,
                        ga_params=ga_params_full,
                        Pcmax=args.Pcmax,
                        Pmmax=args.Pmmax,
                    )
                elif pid == "P3":
                    metrics = run_agvgene_joint_once(
                        job_num=job_num,
                        machine_num=machine_num,
                        job=job,
                        Tmachinetime=Tmachinetime,
                        agv_num=agv_num,
                        ga_params=ga_params_full,
                        Pcmax=args.Pcmax,
                        Pmmax=args.Pmmax,
                    )
                else:
                    metrics = run_nsga2_once(
                        job_num=job_num,
                        machine_num=machine_num,
                        job=job,
                        Tmachinetime=Tmachinetime,
                        agv_num=agv_num,
                        logistics_fixed_or_none=fixed_logistics,
                        ga_params=ga_params_full,
                        agv_mode=agv_mode,
                    )
                metrics_list.append(metrics)

            # 与 experiment_3 一致：仅输出 N、SP、HV 的多次运行均值
            a_name = PID_TO_A[pid]
            row_exp3[f"{a_name}_N"] = float(np.mean([m["N"] for m in metrics_list]))
            row_exp3[f"{a_name}_SP"] = float(np.mean([m["SP"] for m in metrics_list]))
            row_exp3[f"{a_name}_HV"] = float(np.mean([m["HV"] for m in metrics_list]))
            row_exp3[f"{a_name}_IGD"] = float(np.mean([m["IGD"] for m in metrics_list]))

            # 扩展表：保留原有多指标
            ext_keys = ["best_Cmax", "best_Ttotal", "best_dev", "N", "SP", "HV", "IGD", "time_s"]
            for key in ext_keys:
                row_ext[f"{pid}_{key}"] = float(np.mean([m[key] for m in metrics_list]))

        all_rows_exp3.append(row_exp3)
        all_rows_extended.append(row_ext)

    df = pd.DataFrame(all_rows_exp3)
    df = df[COLUMNS_EXP3]
    out_name = args.out
    df.to_csv(out_name, index=False)
    print(f"[experiment_4] Main table (N, SP, HV, IGD per row): {out_name}")
    print("  Mapping: A1=P1, A2=P2, A3=P3, A4=P4; A5/A6 unused (NaN).")

    if args.extended_csv:
        df_ext = pd.DataFrame(all_rows_extended)
        df_ext.to_csv(args.extended_csv, index=False)
        print(f"[experiment_4] Extended metrics saved to: {args.extended_csv}")


if __name__ == "__main__":
    main()


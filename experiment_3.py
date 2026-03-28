# 各种算法的对比实验


import os
import numpy as np
import pandas as pd

from decode_fjspt_arrive import fj2

from MOGA import GA
from nsga2_core import NSGA2
from MOACO import MOACO
from MOPSO import MOPSO
from MOGWO import MOGWO
from MOABC import MOABC
from Algo import RealAlgo



from encode_data_Jobset import parse_Jobset
from encode_data_Layout import generate_layout, create_position, calculate_logistics

import matplotlib.pyplot as plt
from matplotlib import font_manager

from draw_pareto import draw_pareto

# 使用 font_manager 设置字体
font_path = '/Library/Fonts/SimHei.ttf'  # 修改为你系统的路径
font_prop = font_manager.FontProperties(fname=font_path)
plt.rcParams['font.family'] = ['SimHei']  # 使用SimHei显示中文
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 实验参数

generation = 50  # 迭代次数
popsize = 100  # 种群规模
Pcmax = .6  # 最大交叉概率
Pcmin = .3  # 最小交叉概率
Pmmax = .1  # 最大变异概率
Pmmin = .05  # 最小变异概率


a_rules = {
    "A1": MOACO,
    "A2": MOPSO,
    "A3": MOGWO,
    "A4": MOABC,
    "A5": NSGA2,
    "A6": RealAlgo,


}



# 数据目录
data_dir = "newdata"
instances = sorted([f for f in os.listdir(data_dir) if f.endswith(".txt")])

all_results = []

for instance in instances:
    instance_path = os.path.join(data_dir, instance)
    print(f"Running instance: {instance}")

    # 解析算例数据
    job_num, machine_num, job, Tmachinetime = parse_Jobset(instance_path)
    layout, size = generate_layout(machine_num)
    position = create_position(layout, size)
    logistics = calculate_logistics(position, machine_num)
    parm_data = (job, Tmachinetime, logistics)
    # GA / NSGA2 参数
    parm_ga = [generation, popsize, Pcmax, Pcmin, Pmmax, Pmmin]
    # A1: MOACO 参数 [迭代次数, 蚂蚁数量, alpha, beta, rho]
    parm_aco = [generation, popsize, 1.0, 0.0, 0.1]
    # A2: MOPSO 参数 [迭代次数, 粒子数, w, c1, c2]
    parm_pso = [generation, popsize, 0.7, 1.5, 1.5]
    # A3: MOGWO 参数 [迭代次数, 群体规模, a_start]
    parm_gwo = [generation, popsize, 2.0]
    # A4: MOABC 参数 [最大循环次数, 蜂群规模]，limit 作为单独参数
    parm_abc = [generation, popsize]
    abc_limit = 50
    agv_num = max(1, machine_num // 2)  # agv数量

    # 存储结果的列表

    row_result = {"Instance": instance}

    # 每种解码规则
    for a_name, a_class in a_rules.items():
        values1 = []
        values2 = []
        values3 = []
        values4 = []
        for i in range(5):  # 5 次独立实验
            # 只用 fj2 调用 AGV 解码
            f = fj2(job_num, machine_num, agv_num, parm_data)
            parm_f = [f, (job, Tmachinetime)]
            # 按算法分别传入正确参数
            if a_name == "A1":
                solver = a_class(parm_aco, parm_f, machine_num)
            elif a_name == "A2":
                solver = a_class(parm_pso, parm_f, machine_num)
            elif a_name == "A3":
                solver = a_class(parm_gwo, parm_f, machine_num)
            elif a_name == "A4":
                solver = a_class(parm_abc, parm_f, machine_num, limit=abc_limit)
            else:
                # A5(NSGA2)、A6(GA) 走 GA 参数
                solver = a_class(parm_ga, parm_f, machine_num)
            obj, pareto_obj, N, SP, HV, IGD = solver.ga_total()
            # values1[i] = N
            # values2[i] = SP
            # values3[i] = HV
            values1.append(N)
            values2.append(SP)
            values3.append(HV)
            values4.append(IGD)
            # print(pareto_obj)
            # draw_pareto(obj, pareto_obj)
        row_result[f"{a_name}_N"] = np.mean(values1)
        row_result[f"{a_name}_SP"] = np.mean(values2)
        row_result[f"{a_name}_HV"] = np.mean(values3)
        row_result[f"{a_name}_IGD"] = np.mean(values4)
    all_results.append(row_result)
    # 将当前算例的结果保存到一个独立的 CSV 文件
df = pd.DataFrame(all_results)
columns = [
    'Instance',
    'A1_N', 'A1_SP', 'A1_HV', 'A1_IGD',
    'A2_N', 'A2_SP', 'A2_HV', 'A2_IGD',
    'A3_N', 'A3_SP', 'A3_HV', 'A3_IGD',
    'A4_N', 'A4_SP', 'A4_HV', 'A4_IGD',
    "A5_N", "A5_SP", "A5_HV", "A5_IGD",
    "A6_N", "A6_SP", "A6_HV", "A6_IGD",
]
df = df[columns]
result_filename = "all_results_3.csv"
df.to_csv(result_filename, index=False)
print(f"实验完成，结果已保存到 {result_filename}")

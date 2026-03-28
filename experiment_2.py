# 各种改进策略的消融实验


import os
import numpy as np
import pandas as pd

from decode_fjspt_random import fj0
from decode_fjspt_free import fj1
from decode_fjspt_arrive import fj2

from MOGA import GA
from mulga_A import GA1
from mulga_B import GA2
from mulga_C import GA3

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

# 四种解码规则
a_rules = {
    "A": GA1,
    "B": GA2,
    "C": GA3,
    "D": GA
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
    parm_ga = [generation, popsize, Pcmax, Pcmin, Pmmax, Pmmin]
    agv_num = max(1, machine_num//2)

    # 存储结果的列表

    row_result = {"Instance": instance}

    # 每种解码规则
    for a_name, a_class in a_rules.items():
        values1 = []
        values2 = []
        values3 = []
        values4 = []
        for i in range(5):  # 5 次独立实验
            f = fj2(job_num, machine_num, agv_num, parm_data)
            parm_f = [f, (job, Tmachinetime)]
            ga = a_class(parm_ga, parm_f, machine_num)
            obj, pareto_obj, N, SP, HV, IGD = ga.ga_total()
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
    'A_N', 'A_SP', 'A_HV', 'A_IGD',
    'B_N', 'B_SP', 'B_HV', 'B_IGD',
    'C_N', 'C_SP', 'C_HV', 'C_IGD',
    'D_N', 'D_SP', 'D_HV', 'D_IGD',
]
df = df[columns]
result_filename = "all_results_2.csv"
df.to_csv(result_filename, index=False)
print(f"实验完成，结果已保存到 {result_filename}")

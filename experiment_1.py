# 三种解码的对比实验


import os
import numpy as np
import pandas as pd

from decode_fjspt_random import fj0
from decode_fjspt_free import fj1
from decode_fjspt_arrive import fj2

from Algo import Algo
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

generation = 10  # 迭代次数
popsize = 100  # 种群规模
Pcmax = .6  # 最大交叉概率
Pcmin = .3  # 最小交叉概率
Pmmax = .1  # 最大变异概率
Pmmin = .05  # 最小变异概率

# 四种解码规则
decode_rules = {
    "A0": fj0,
    "A1": fj1,
    "A2": fj2,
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

    # 每种解码规则：values 顺序 (N, SP, HV, IGD) 的 5 次均值
    means = {}
    for rule_name, rule_class in decode_rules.items():
        values1 = []
        values2 = []
        values3 = []
        values4 = []
        for i in range(5):  # 5 次独立实验
            f = rule_class(job_num, machine_num, agv_num, parm_data)
            parm_f = [f, (job, Tmachinetime)]
            ga = Algo(parm_ga, parm_f, machine_num)
            # 批量跑实验时关闭各前沿三打印；单算例调试可改为 ga_total(print_pareto_fronts=True)
            obj, pareto_obj, N, SP, HV, IGD = ga.ga_total(print_pareto_fronts=False)
            values1.append(N)
            values2.append(SP)
            values3.append(HV)
            values4.append(IGD)
        means[rule_name] = (
            np.mean(values1),
            np.mean(values2),
            np.mean(values3),
            np.mean(values4),
        )

    # 双层表头：N/HV/SP/IGD × Rule1/Rule2/Rule3（Rule1=A0 … Rule3=A2）
    row_result = {("Instance", ""): instance}
    for metric_key, idx in (("N", 0), ("HV", 2), ("SP", 1), ("IGD", 3)):
        for rule_name, rule_label in zip(
            ("A0", "A1", "A2"), ("Rule1", "Rule2", "Rule3")
        ):
            row_result[(metric_key, rule_label)] = means[rule_name][idx]
    all_results.append(row_result)

df = pd.DataFrame(all_results)
col_tuples = [("Instance", "")] + [
    (m, r)
    for m in ("N", "HV", "SP", "IGD")
    for r in ("Rule1", "Rule2", "Rule3")
]
df = df.reindex(columns=pd.MultiIndex.from_tuples(col_tuples))
result_filename = "all_results_1.csv"
df.to_csv(result_filename, index=False)
print(f"实验完成，结果已保存到 {result_filename}")

from decode_fjspt_random import fj0
from decode_fjspt_free import fj1
from decode_fjspt_arrive import fj2

from MOGA import GA
from encode_data_Jobset import parse_Jobset
from encode_data_Layout import generate_layout, create_position, calculate_logistics
from draw_change import draw_change

import matplotlib.pyplot as plt
from matplotlib import font_manager

from draw_pareto import draw_pareto


# 使用 font_manager 设置字体
font_path = '/Library/Fonts/SimHei.ttf'  # 修改为你系统的路径
font_prop = font_manager.FontProperties(fname=font_path)
plt.rcParams['font.family'] = ['SimHei']  # 使用SimHei显示中文
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 提取 job_num, machine_num, job, Tmachinetime
job_num, machine_num, job, Tmachinetime = parse_Jobset('data_all/DATA/1Bilge_and_Ulusoy/1Bilge and Ulusoy/Jobset05.txt')
# 得到 logistics
layout, size = generate_layout(machine_num)
position = create_position(layout,size)
logistics = calculate_logistics(position, machine_num)

agv_num = machine_num -2  # agv数量
generation = 200  # 迭代次数
popsize = 100  # 种群规模
Pcmax = .6  # 最大交叉概率
Pcmin = .3  # 最小交叉概率
Pmmax = .1  # 最大变异概率
Pmmin = .05  # 最小变异概率



parm_data = (job, Tmachinetime, logistics)
parm_ga = [generation, popsize, Pcmax, Pcmin, Pmmax, Pmmin]

# 定义一个函数，避免重复代码
def run_ga(fj2, parm_fj, parm_ga):
    ga = GA(parm_ga, parm_fj, machine_num)
    # result, job, machine, machinetime, answer, lay, log = ga.ga_total()
    obj, pareto_obj, N, SP, HV, _IGD = ga.ga_total()
    return obj,pareto_obj

# 创建各个 fj 实例并运行 GA

results = []
answers = []


f_instance = fj2(job_num, machine_num, agv_num, parm_data)
parm_fj = [f_instance, (job, Tmachinetime)]
obj,pareto_obj = run_ga(f_instance, parm_fj, parm_ga)
print(fj_class)
print(pareto_obj)
draw_pareto(obj,pareto_obj)




#
# f0 = fj0(job_num, machine_num, agv_num, parm_data)
# parm_fj0 = [f0, (job, Tmachinetime)]
# ga0 = GA(parm_ga, parm_fj0, machine_num, tabu_tenure=10)
# pareto_front_data_0 = ga0.ga_total()
# # f0.draw_gantt(job, machine, machinetime,log)
#
# f1 = fj1(job_num, machine_num, agv_num, parm_data)
# parm_fj1 = [f1, (job, Tmachinetime)]
# ga1 = GA(parm_ga, parm_fj1, machine_num, tabu_tenure=10)
# pareto_front_data_1 = ga1.ga_total()
# # f1.draw_gantt(job, machine, machinetime,log)
#
# f2 = fj2(job_num, machine_num, agv_num, parm_data)
# parm_fj2 = [f2, (job, Tmachinetime)]
# ga2 = GA(parm_ga, parm_fj2, machine_num, tabu_tenure=10)
# pareto_front_data_2 = ga2.ga_total()



# f2.draw_gantt(job, machine, machinetime, log)
#
# f3 = fj3(job_num, machine_num, agv_num, parm_data)
# parm_fj3 = [f3, (job, Tmachinetime)]
# ga3 = GA(parm_ga, parm_fj3)
# result3, job, machine, machinetime,answer3,lay,log = ga3.ga_total()
# f3.draw_gantt(job, machine, machinetime,log)
#
# f4 = fj4(job_num, machine_num, agv_num, parm_data)
# parm_fj4 = [f4, (job, Tmachinetime)]
# ga4 = GA(parm_ga, parm_fj4)
# result4, job, machine, machinetime,answer4,lay,log = ga4.ga_total()
# f4.draw_gantt(job, machine, machinetime,log)
#
# results = [result0, result1, result2, result3,result4]
# draw_change(results)
#
# print(answer0,answer1,answer2,answer3,answer4)







# # 使用 font_manager 设置字体
# font_path = '/Library/Fonts/SimHei.ttf'  # 修改为你系统的路径
# font_prop = font_manager.FontProperties(fname=font_path)
# plt.rcParams['font.family'] = ['SimHei']  # 使用SimHei显示中文
# plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
#
# # 提取 job_num, machine_num, job, Tmachinetime
# job_num, machine_num, job, Tmachinetime = parse_Jobset('data_all/DATA/1Bilge_and_Ulusoy/1Bilge and Ulusoy/BU01.txt')
# # 得到 logistics
# layout = generate_layout_matrix(machine_num)
# position = extract_point_positions(layout)
# logistics = calculate_logistics(position, machine_num)
#
# agv_num = 3                  # agv数量
# generation = 200  # 迭代次数
# popsize = 50   # 种群规模
# Pcmax = .6                    # 最大交叉概率
# Pcmin = .3                    # 最小交叉概率
# Pmmax = .1                    # 最大变异概率
# Pmmin = .05                   # 最小变异概率
#
# parm_data =(job, Tmachinetime,logistics)
# parm_ga = [generation, popsize, Pcmax, Pcmin, Pmmax, Pmmin]
#
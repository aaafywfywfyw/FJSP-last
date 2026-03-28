import numpy as np
import matplotlib.pyplot as plt
import random
import math
class fj1:
    def __init__(self, job_num, machine_num, agv_num, parm_data):
        self.job_num = job_num  # 工件数
        self.machine_num = machine_num  # 机器数
        self.agv_num = agv_num  # agv数量
        self.work = parm_data[0]  # 初始顺序编码
        self.Tmachinetime = parm_data[1]  # 机床加工情况
        logistics = parm_data[2]  # 物流情况

    # 初始化
    def creat(self):
        job = np.copy(self.work)
        np.random.shuffle(job)  # 随机打乱固定初始工序编码
        job = job.tolist()
        machine = []
        machinetime = []
        for i in range(len(job)):
            P = self.Tmachinetime[i]  # 一行对应一个工序的加工信息

            n_machine = [P[j] for j in range(0, len(P), 2)]  # 偶数项取加工机床号
            n_time = [P[j] for j in range(1, len(P), 2)]  # 奇数项取加工时间
            index = np.random.randint(0, len(n_time), 1)  # 随机选择加工时间
            machine.append(n_machine[index[0]])  # 提取对应时间的机床
            machinetime.append(n_time[index[0]])  # 提取加工时间

        # print(C_finish, job, machine, machinetime)
        return job, machine, machinetime

    # 解码：agv任务分配，计算完工时间
    def calculate(self, job, machine, machinetime, logistics):
        agv_battery = [20 for _ in range(self.agv_num)]  # 初始电量50
        charge_rate = 10  # 每分钟充电10
        charge_threshold = 8  # 低于10
        charge_time = 10

        t_job = np.zeros((1, self.job_num), dtype=np.int_)  # 记录工件的工序结束时间
        t_mac = np.zeros((1, self.machine_num), dtype=np.int_)  # 记录机床的工序结束时间
        t_agv = [0 for k in range(self.agv_num)]  # 记录agv的结束时间
        agv_begin = [0 for k in range(self.agv_num)]  # 记录agv的位置
        job_ma = [0 for k in range(self.job_num)]  # 记录工序的加工机床
        startime = 0
        list_M, list_S, list_W = [], [], []  # 机器，开始时间，加工时间
        count = np.zeros((1, self.job_num), dtype=np.int_)
        road = [[0] for k in range(self.agv_num)]
        road_m = [[0] for k in range(self.agv_num)]
        road_j = ['装载台' for k in range(self.agv_num)]
        T = [0] * self.agv_num  # 确保T是一个有self.agv_num个元素的列表，每个元素为0
        # 第三个目标：载货搬运总距离（只统计“物料随车”从装载台/上一工序机床到当前机床，以及最终返回装载台）
        load_total = 0.0
        # 初始化每个AGV的路径描述为空字符串
        road_o = [[] for k in range(self.agv_num)]
        agv_free_time = [0] * self.agv_num  # 每个AGV的空闲时间，初始时全为0


        for i in range(len(job)):
            jo = int(job[i] - 1 ) # 工件号：工件号-1是为了让其当索引

            idx = self.work.index(jo + 1) + count[0, jo]  # 机器号：读取对应工序的加工机床编码位置

            ma = machine[idx]  # 取机床号
            ma_start = job_ma[jo]  # 工序的上一道工序的加工机床
            ma_end = ma  # 本次AGV的终点
            # 服务上一道工序的时间是AGV到达时间和上一道工序结束时间最大值
            # AGV上一任务结束时间 + AGV目前所在位置到工件上一道工序的机器
            arrive = [max(t_agv[k] + logistics[agv_begin[k]][ma_start], t_job[0, jo]) for k in range(self.agv_num)]


            # 选择最先空闲的AGV
            # 我们选择空闲时间最早的AGV
            # agv = min(range(self.agv_num), key=lambda k: agv_free_time[k])

            available_agvs = [k for k in range(self.agv_num) if agv_free_time[k] <= t_job[0, jo]]

            if available_agvs:
                agv = min(available_agvs)
            else:
                agv = random.choice(range(self.agv_num))  # 没有空闲的AGV




            if ((t_agv[agv] + logistics[agv_begin[agv]][ma_start]) < t_job[0, jo]):
                road[agv].append(t_agv[agv] + logistics[agv_begin[agv]][ma_start])
                road_m[agv].append(ma_start)
            # 更新该AGV的空闲时间
            t_agv[agv] = arrive[agv] + logistics[ma_start][ma_end]  # 完成任务后的时间
            agv_free_time[agv] = t_agv[agv]  # AGV 空闲时间更新


            # 记录路径时间、机床号和工件信息



            road[agv].append(arrive[agv])  # 记录路径时间
            road[agv].append(arrive[agv] + logistics[ma_start][ma_end])
            road_m[agv].append(ma_start)  # 记录路径开始机床
            road_m[agv].append(ma_end)  # 记录路径结束机床
            road_o[agv].append((jo + 1, count[0, jo]))  # 记录路径上的工件和工序
            if road_j[agv] == '装载台':  # agv路径的文字记录
                road_j[agv] += f'运送工件{job[i]}到T{ma}'
            else:
                if ma_start == 0:
                    road_j[agv] += f'，回到装载台运送工件{job[i]}到T{ma}'
                else:
                    road_j[agv] += f'，到T{ma_start}运送o{job[i]}{count[0, jo]}到T{ma}'
            prev_agv_site = agv_begin[agv]
            agv_begin[agv] = ma  # agv位置更新
            job_ma[jo] = ma  # 工序的加工机床更新
            t_agv[agv] = agv_free_time[agv]  # agv结束时间更新
            startime = max(t_job[0, jo], t_mac[0, ma - 1], agv_free_time[agv])
            #  上一道工序，机床结束时间、agv到达时间最大值是开始时间
            t_mac[0, ma - 1] = startime + machinetime[idx]  # 机床结束时间更新
            t_job[0, jo] = startime + machinetime[idx]  # 工序结束时间更新
            list_M.append(ma)  # 记录每一道工序的加工机床
            list_S.append(startime)  # 记录开始时间
            list_W.append(machinetime[idx])  # 记录加工时间，记录信息是为了下面的甘特图
            count[0, jo] += 1

            # 载货距离：从上一道工序机床（或装载台）到当前机床
            load_total += float(logistics[ma_start][ma_end])

            T[agv] += logistics[prev_agv_site][ma_start]
            T[agv] += logistics[ma_start][ma_end]

            energy_cost = logistics[ma_start][ma_end]  # 设定每单位距离消耗1电量
            agv_battery[agv] -= energy_cost
            if agv_battery[agv] < charge_threshold:
                charge_start_time = t_agv[agv] + logistics[ma_end][0]
                charge_end_time = charge_start_time + charge_time
                # 记录充电任务
                road[agv].append(charge_start_time)
                road_m[agv].append(0)  # 充电任务标记
                road[agv].append(charge_end_time)
                road_m[agv].append(0)  # 充电任务标记
                road_j[agv] += f'，AGV{agv + 1} 在充电'
                # 更新电量
                agv_battery[agv] = 50
                t_agv[agv] = charge_end_time
                agv_begin[agv] = 0


        for jo in range(self.job_num):  # 生成完成后工件运回卸载台，解码和上面类似

            ma = 0  # 取机床号
            ma_start = job_ma[jo]  # 工序的上一道工序的加工机床
            ma_end = 0  # 本次agv的终点
            arrive = [max(t_agv[k] + logistics[agv_begin[k]][ma_start], t_job[0, jo]) for k in range(self.agv_num)]
            agv_test = [arrive[k] + logistics[ma_start][ma_end] for k in range(self.agv_num)]
            agv = agv_test.index(min(agv_test))  #

            if ((t_agv[agv] + logistics[agv_begin[agv]][ma_start]) < t_job[0, jo]):
                road[agv].append(t_agv[agv] + logistics[agv_begin[agv]][ma_start])
                road_m[agv].append(ma_start)

            road[agv].append(arrive[agv])
            road[agv].append(arrive[agv] + logistics[ma_start][ma_end])
            road_m[agv].append(ma_start)
            road_m[agv].append(ma_end)

            prev_agv_site = agv_begin[agv]
            T[agv] += logistics[prev_agv_site][ma_start]
            T[agv] += logistics[ma_start][ma_end]

            # 最终返回装载台时的载货距离：从最后加工机床到装载台
            load_total += float(logistics[ma_start][ma_end])

            road_j[agv] += f'，到T{ma_start}运送o{jo + 1}{count[0, jo]}到卸载台'
            road_o[agv].append((jo + 1, count[0, jo]))

            agv_begin[agv] = ma
            job_ma[jo] = ma
            t_agv[agv] = min(agv_test)
            startime = max(t_job[0, jo], min(agv_test))
            t_job[0, jo] = startime
        #
        # T_total = sum([logistics[road[k][i]][road[k][i + 1]] for k in range(self.agv_num) for i in
        #                range(len(road[k]) - 1)])  # 计算AGV行驶的总路程
        T_total = sum(T[i] for i in range(self.agv_num))  # 全部 AGV 行驶路程之和
        # 第三个目标：载货搬运总距离
        dev = load_total
        # dev = math.log(T_total)

        C_finish = max([ro[-1] for ro in road])  # 最晚完工时间是各个agv的最晚时间

        # 输出当前的调用次数

        # print("list_M,list_S,list_W", list_M, list_S, list_W) # 每个工序的机床号、开始时间和加工时间
        # print("road,road_m,road_j", road, road_m, road_j) # 每个 AGV 的运输时间、经过的机床、以及运输任务的文字描述，用于展示 AGV 路径和运输过程
        return C_finish, T_total, dev, [list_M, list_S, list_W], [road, road_m, road_j]

    def draw_gantt(self, job, machine, machine_time,logistics):

        # 计算最终完工时间 C_finish，Lp 是各项工序相关数据的列表（机器、开始时间、持续时间等），ro 是 agv 路径相关数据
        C_finish,  T_total, dev, Lp, ro = fj1.calculate(self,job, machine, machine_time,logistics)


        # 创建一个图形对象和一个轴对象
        figure, ax = plt.subplots(figsize=(40, 26))

        # # 从 Lp 中提取机器号、工序开始时间和持续时间，分别赋值给 list_M, list_S 和 list_W
        list_M, list_S, list_W = Lp[0], Lp[1], Lp[2]
        # # 提取 agv 路径信息，road 是路径时间，road_m 是路径机器号，road_j 是文字描述
        road, road_m, road_j= ro[0], ro[1], ro[2]

        # 生成颜色列表：每个工件对应一种颜色
        unique_jobs = np.unique(job)  # 获取唯一工件编号
        colors = plt.cm.get_cmap('Set3', len(unique_jobs))  # 使用 'tab20' 调色板生成颜色
        count = np.zeros((1, self.job_num), dtype=np.int_)

        # 每一道工序画一个小框
        for i in range(len(job)):
            count[0, job[i] - 1] += 1
            color = colors(job[i] - 1)
            plt.bar(x=list_S[i], bottom=list_M[i], height=0.5, width=list_W[i], orientation="horizontal", color=color,
                    edgecolor='black')
            plt.text(list_S[i] + list_W[i] / 32, list_M[i] + .05, f'{job[i]}.{count[0, job[i] - 1]}', color='black',
                     fontsize=50, weight='bold')  # 18是矩形框里字体的大小，可修改
        plt.plot([C_finish, C_finish], [0, 0], c='black', linestyle='-.',
                 label='完工时间：%d' % (C_finish))  # 用虚线画出最晚完工时间

        plt.bar(x=list_S[i], bottom=list_M[i], height=0.5, width=list_W[i], orientation="horizontal", color=color,
                edgecolor='black')

        # agv折线图
        for i in range(len(road)):
            # C_finish,  Lp,  ro  =self.calulate(job,  machine,  machine_time)
            x = road[i]
            y = road_m[i]
            plt.scatter(x, y, c='black')
            plt.plot(x, y, linestyle='--', label=f'agv{i + 1}')  # agv的路径

        font1 = {'weight': 'bold', 'size': 30}  # 汉字字体大小，可以修改
        plt.xlabel("加工时间", font1)
        plt.title("甘特路径图", font1, loc='right')
        plt.ylabel("机床", font1)

        font2 = {'weight': 'bold', 'size': 30}  # 汉字字体大小，可以修改
        char = ''
        i = 0

        for cha in road_j:
            char += (f'agv{i + 1}：' + cha + '\n')  # 各个agv的运行文字叙述
            i += 1
        plt.title(char, font2, loc='left')
        scale_x = np.arange(0, C_finish + 10, 4)
        plt.xticks(scale_x)

        # index_ls  =  [f'T{k}'  for  k  in  range(self.machine_num  +  1)]  #  纵坐标内容
        # scale_ls  =  [k  for  k  in  range(self.machine_num  +  1)]      #  纵坐标刻度

        index_ls = [f'Machine{k}' for k in range(self.machine_num + 1)] + [f'AGV{i + 1}' for i in range(self.agv_num)]

        scale_ls = [i for i in range(self.agv_num)] + [self.agv_num + k for k in range(self.machine_num + 1)]

        for agv_idx in range(self.agv_num):
            end_times = road[agv_idx]  # 获取当前AGV的任务结束时间
            task_types = road_m[agv_idx]  # 获取当前AGV的任务类型

            # 创建有效的起始时间和结束时间列表
            valid_start_times = []
            valid_end_times = []
            for i in range(len(end_times)):
                start_time = 0 if i == 0 else end_times[i - 1]  # 起始时间是前一个任务的结束时间
                valid_start_times.append(start_time)
                valid_end_times.append(end_times[i])
            # 设置每辆AGV的纵坐标位置
            y_pos = agv_idx + self.machine_num + 1  # 每辆AGV的任务绘制在不同的纵坐标行上
            # 绘制当前AGV的任务
            for i in range(1, len(valid_start_times)):  # 从第二个任务开始检查
                if task_types[i] != task_types[i - 1]:  # 如果相邻的任务类型不同

                    cmap = plt.get_cmap('Reds')
                    color_list = [cmap((i + 2) / 10) for i in range(10)]

                    color = color_list[agv_idx % len(color_list)]  # 根据AGV索引选择颜色
                    ax.barh(y_pos, valid_end_times[i] - valid_start_times[i],
                            left=valid_start_times[i], color=color,
                            height=0.5, edgecolor='black')  # 绘制条形图并加上黑色边框

        plt.yticks(scale_ls, index_ls)
        plt.axis([0, C_finish * 1.1, 0, self.machine_num + self.agv_num + 1])
        plt.tick_params(labelsize=30)  # 坐标轴刻度字体大小，可以修改
        labels = ax.get_xticklabels()
        [label.set_fontname('SimHei') for label in labels]
        plt.legend(prop={'family': ['SimHei'], 'size': 30})  # 标签字体大小，可以修改
        plt.xlabel("加工时间", font1)

        # print("agv运输时间", road)
        # print("agv运输机器", road_m)
        # print("agv文字叙述", road_j)

        # converted_road_o = [
        #     [(task[0], int(task[1])) for task in sublist]  # 遍历每个任务，转换 np.int64 为普通整数
        #     for sublist in road_o  # 这行加上了冒号
        # ]
        #
        # print("agv运输工件工序", converted_road_o)

        plt.show()


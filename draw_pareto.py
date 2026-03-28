import matplotlib.pyplot as plt
import numpy as np



def draw_pareto(obj, obj_front):
    # 创建图形
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 提取目标函数值
    f1_all, f2_all, f3_all = obj[:, 0], obj[:, 1], obj[:, 2]  # 所有解
    f1_front, f2_front, f3_front = obj_front[:, 0], obj_front[:, 1], obj_front[:, 2]  # 帕累托前沿解

    # 绘制帕累托前沿解
    ax.scatter(f1_front, f2_front, f3_front, color='red', label='Pareto Front', s=30, edgecolors='black')

    # 绘制其他解
    non_front_indices = []
    for i in range(len(f1_all)):
        # 判断当前解是否与任何一个前沿解相近
        if not any(np.isclose(f1_all[i], f1_front) & np.isclose(f2_all[i], f2_front) & np.isclose(f3_all[i], f3_front)):
            non_front_indices.append(i)
    f1_non_front = f1_all[non_front_indices]
    f2_non_front = f2_all[non_front_indices]
    f3_non_front = f3_all[non_front_indices]
    ax.scatter(f1_non_front, f2_non_front, f3_non_front, color='gray', label='Other solutions', alpha=0.6, s=30)

    # ax.set_xlim([min(f1_all), max(f1_all)])  # X轴范围
    # ax.set_ylim([min(f2_all), max(f2_all)])  # Y轴范围
    # ax.set_zlim([min(f3_all), max(f3_all)])  # Z轴范围

    # 设置标签和标题
    ax.set_xlabel("C_finish")
    ax.set_ylabel("T_total")
    ax.set_zlabel("dev")
    ax.set_title("3D Pareto Front and Objective Solutions")



    # 设置初始视角
    ax.view_init(elev=20, azim=45)  # elev是俯仰角，azim是方位角

    plt.tight_layout()
    plt.show()



# import matplotlib.pyplot as plt
# import numpy as np
# from scipy.interpolate import griddata, Rbf
#
# # 假设‘pf’是一个N x 3的NumPy数组，包含您的帕累托解
# # pf[:, 0], pf[:, 1], pf[:, 2] 分别是第一、二、三个目标的值
# def draw_pareto(obj):
#     fig = plt.figure(figsize=(12, 10))
#     ax = fig.add_subplot(111, projection='3d')
#     pf=obj
#     objectives_names = ("C_finish", "T_total", "dev")
#
#
#     # # 创建散点图，使用第一个目标的值来映射颜色
#     # sc = ax.scatter(pf[:, 0], pf[:, 1], pf[:, 2],
#     #                 c=pf[:, 0], # 颜色基于Objective 1的值
#     #                 cmap='viridis',
#     #                 alpha=0.7,
#     #                 s=30)       # 点的大小
#
#     # surf = ax.plot_trisurf(pf[:, 0], pf[:, 1], pf[:, 2],
#     #                        cmap='viridis', edgecolor='none', alpha=0.7)
#
#
#     x = pf[:, 0]
#     y = pf[:, 1]
#     z = pf[:, 2]
#     # 生成规则的网格，以便插值
#     grid_x, grid_y = np.mgrid[min(x):max(x):100j, min(y):max(y):100j]
#
#     # 使用 griddata 插值方法生成平滑的 Z 数据
#     grid_z = griddata((x, y), z, (grid_x, grid_y), method='cubic')
#
#     # sc = ax.scatter(pf[:, 0], pf[:, 1], pf[:, 2],
#     #                                 c=pf[:, 0], # 颜色基于Objective 1的值
#     #                                 cmap='viridis',
#     #                                 alpha=0.7,
#     #                                 s=30)       # 点的大小
#
#     # 绘制平滑曲面
#     # surf = ax.plot_surface(grid_x, grid_y, grid_z, cmap='viridis', edgecolor='none', alpha=0.7)
#     sc = ax.scatter(pf[:, 0], pf[:, 1], pf[:, 2],
#                     c=pf[:, 0],  # 颜色基于Objective 1的值
#                     cmap='viridis',
#                     alpha=0.7,
#                     s=30)  # 点的大小
#
#     # 绘制平滑的边界线
#     # ax.plot_wireframe(grid_x, grid_y, grid_z, color='k', linewidth=0.5, alpha=0.5)
#
#     # 添加标签和标题
#     ax.set_xlabel(objectives_names[0])
#     ax.set_ylabel(objectives_names[1])
#     ax.set_zlabel(objectives_names[2])
#     ax.set_title('3D Pareto Front of Multi-Objective Optimization')
#
#     # 添加颜色条
#     cbar = plt.colorbar(sc, ax=ax, shrink=0.5, aspect=20)
#
#     cbar.set_label('C_finish')
#
#     # 可选：设置初始视角，以便更好地观察
#     ax.view_init(elev=20, azim=45) # elev是俯仰角，azim是方位角
#
#
#     plt.tight_layout()
#     plt.show()
import matplotlib.pyplot as plt
import numpy as np
from encode_data_Layout import generate_layout


def draw_layout(layout_matrix):
    # 给定的数组
    array = np.array(layout_matrix)

    # 获取行数和列数
    rows, cols = array.shape

    # 创建绘图
    fig, ax = plt.subplots(figsize=(cols, rows))

    # 绘制小正方块并填充数字
    for i in range(rows):
        for j in range(cols):
            ax.add_patch(plt.Rectangle((j, rows-1-i), 1, 1, fill=True, edgecolor='black', facecolor='lightgray'))
            ax.text(j + 0.5, rows - 1 - i + 0.5, str(array[i, j]), ha='center', va='center', fontsize=12)

    # 设置坐标轴
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_xticks(np.arange(cols + 1))
    ax.set_yticks(np.arange(rows + 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_aspect('equal')

    # 显示图形
    plt.show()


# layout_matrix,_ = generate_layout(6)
# draw_layout(layout_matrix)
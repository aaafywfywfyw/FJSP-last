import numpy as np
import matplotlib.pyplot as plt


# def draw_change(result):
#     result = np.array(result).reshape(len(result), 2)
#     plt.plot(result[:, 0], result[:, 1])  # 画完工时间随迭代次数的变化
#     font1 = {'weight': 'bold', 'size': 18}
#     plt.xlabel("迭代次数", font1)
#     plt.title("完工时间变化图", font1)
#     plt.ylabel("完工时间", font1)
#     # 在每个点标记值
#     plt.show()




def draw_change(results):
    plt.figure(figsize=(10, 6))  # 设置图像大小
    font1 = {'weight': 'bold', 'size': 18}

    for idx, result in enumerate(results):
        result = np.array(result).reshape(len(result), 2)  # 确保result的形状
        plt.plot(result[:, 0], result[:, 1], label=f'result {idx}')  # 绘制每条曲线并添加标签
        final_value = result[-1, 1]
        plt.text(result[-1, 0], final_value, f'result {idx}:{final_value:.2f}',
             fontsize=8 )  # 在末尾标注最终值，设置文字大小、位置等

    plt.xlabel("迭代次数", font1)
    plt.title("完工时间变化图", font1)
    plt.ylabel("完工时间", font1)
    plt.legend()  # 添加图例，显示每条曲线的标签
    plt.grid(True)  # 可选，启用网格
    plt.show()

import numpy as np
import random
import math


def generate_layout(machine_num):
    # 初始化一个大小为 size x size 的矩阵
    num = machine_num+ 1
    sqrt_value = math.sqrt(num)
    # 向上取整
    size = math.ceil(sqrt_value)
    # 初始化一个 size x size 的矩阵，所有元素为 -1
    layout = [[-1 for _ in range(size)] for _ in range(size)]
    # 获取所有可能的位置（0 到 size*size - 1）
    positions = [(i, j) for i in range(size) for j in range(size)]
    # 从这些位置中随机选择 n 个位置
    selected_positions = random.sample(positions, num)
    remaining_positions = [pos for pos in positions if pos not in selected_positions]
    # 将 0 到 n-1 的数字填充到选中的位置
    for idx, (i, j) in enumerate(selected_positions):
        layout[i][j] = idx
    for idx, (i, j) in enumerate(remaining_positions):
        layout[i][j] = -(idx + 1)
    layout = [layout[i][j] for i in range(size) for j in range(size)]
    # print("layout",layout)
    return layout, size

def create_position(layout, size):
    point_positions = []
    for idx, val in enumerate(layout):
        i = idx // size  # 计算i的索引
        j = idx % size  # 计算j的索引
        # if isinstance(val, (np.ndarray, list)):
        #     val = val[0]  # 如果是数组，取第一个元素
        point_positions.append((val, i, j))
    # for i in range(len(layout)):
    #     for j in range(len(layout[i])):
    #         val = layout[i][j]
    #         point_positions.append((val, i, j))
            # if val != -1:
            #     point_positions.append((val, i, j))
            # else:
            #     point_positions.append((fake_id, i, j))
            #     fake_id -= 1
    point_positions.sort(key=lambda x: x[0])

    # 分离有效的机器编号（正数）和负数（空位）
    positive = [pos for pos in point_positions if pos[0] >= 0]  # 机器编号部分
    negative = [pos for pos in point_positions if pos[0] < 0]  # 空位部分

    # 合并结果，先是有效机器编号，再是负数（空位编号）
    position = positive + negative
    # print(position)
    return position

def calculate_logistics(position, machine_num, dis=4):
    def calculate_distance(p1, p2):
        _, row1, col1 = position[p1]
        _, row2, col2= position[p2]
        # print(point_positions[p1])
        # print(point_positions[p2])
        # 曼哈顿距离乘以 2
        return dis * (abs(row1 - row2) + abs(col1 - col2))
    num=machine_num+1
    # 创建距离矩阵
    logistics = np.zeros((num, num), dtype=int)
    # 填充距离矩阵
    for i in range(num):
        for j in range(i, num):  # 只计算上三角部分（对称的）
            p1, p2 = i, j  # 点编号从 1 到 18
            distance = calculate_distance(p1, p2)
            logistics[i][j] = distance
            logistics[j][i] = distance  # 对称矩阵
    # 输出距离矩阵
    logistics = logistics.tolist()
    # print(logistics)
    return logistics

# layout,size = generate_layout(6)
# positions = create_position(layout,size)
# logistics = calculate_logistics(positions, 6)
#



# 示例使用
# size = 5  # 矩阵的大小
# n = 10  # 填充的数字数量
# matrix = generate_random_matrix(size, n)
#
# # 输出结果
# for row in matrix:
#     print(row)
#
# def generate_layout(machine_num):
# # 初始化一个大小为 size x size 的矩阵
#     num=machine_num+1
#     sqrt_value = math.sqrt(num)
# # 向上取整
#     size = math.ceil(sqrt_value)
#     layout_matrix = [[-1 for _ in range(size)] for _ in range(size)]  # 使用-1 初始化矩阵
#     positions = [(i, j) for i in range(size) for j in range(size)]
#     # 从这些位置中随机选择 n 个位置
#     selected_positions = random.sample(positions, machine_num)
#     # 将 0 到 n-1 的数字填充到选中的位置
                                                                                                                                                                                                                                                                                                                                                                                                                           #     for idx, (i, j) in enumerate(selected_positions):
#         layout_matrix[i][j] = idx
#     print(layout_matrix)
#     return layout_matrix
# layout = generate_layout(5)


# # 随机选择 18 个不同的位置（索引为 0-24 的数字）
#     point_positions = [[0, 0] for _ in range(num)]  # 存储每个点的 [row, col] 位置
#     positions = random.sample(range(size*size), num)
#     # 将 0-18 的编号填充到这些位置中
#
#     for i, pos in enumerate(positions):
#         row = pos // size  # 计算行索引
#         col = pos % size   # 计算列索引
#         layout_matrix[row][col] = i  # 填充点的编号，从0开始
#         point_positions[i] = (i,row, col)  # 记录点的位置
#
#     i = 1


    # for row in range(size):
    #     for col in range(size):
    #         if layout_matrix[row][col] == -1:
    #             # 记录 '*' 的位置
    #             point_positions.append((-i, row, col))
    #             i = i + 1

    # 输出生成的矩阵

    # print("Positions",point_positions)




# 随机交换矩阵中两个位置的填充值n次
# def swap_layout(layout_matrix, point_positions,n):
#     size = len(layout_matrix)
#
#     for _ in range(n):
#         # 随机选择两个不同的位置
#         row1, col1 = random.randint(0, size - 1), random.randint(0, size - 1)
#         row2, col2 = random.randint(0, size - 1), random.randint(0, size - 1)
#         # 保证两个位置不同
#
#
#         while row1 == row2 and col1 == col2:
#             row2, col2 = random.randint(0, size - 1), random.randint(0, size - 1)
#         # 交换两个位置的填充值
#         layout_matrix[row1][col1], layout_matrix[row2][col2] = layout_matrix[row2][col2], layout_matrix[row1][col1]
#
#         # 获取 layout_matrix 中的索引
#         idx1 = layout_matrix[row1][col1]
#         idx2 = layout_matrix[row2][col2]
#
#         # 获取原始的 (val, row, col) 元组
#         val1, row1, col1 = point_positions[idx1]
#         val2, row2, col2 = point_positions[idx2]
#
#         # 交换 (val, row, col) 元组
#         point_positions[idx1] = (val1, row2, col2)
#         point_positions[idx2] = (val2, row1, col1)



        # # 找到当前的index值（layout_matrix的内容），然后在point_positions中更新它的位置
        # val1 = layout_matrix[row1][col1]  # 交换后的值
        # val2 = layout_matrix[row2][col2]  # 交换后的值
        #
        # # 更新point_positions字典，交换点的位置
        # point_positions[layout_matrix[row1][col1]] = (val1,row1, col1)
        # point_positions[layout_matrix[row2][col2]] = (val2,row2, col2)

    # print("Layout new", layout_matrix)
    # print("Positions new", point_positions)


    # return layout_matrix, point_positions



# 计算点之间的距离


# layout, position = generate_layout(5)
# layout, position = swap_layout(layout,position,1)
# distance_matrix = calculate_logistics(position,5)




# def generate_layout(machine_num):
# # 初始化一个大小为 size x size 的矩阵
#     num=machine_num+1
#     sqrt_value = math.sqrt(num)
# # 向上取整
#     size = math.ceil(sqrt_value)
#     layout_matrix = [[-1 for _ in range(size)] for _ in range(size)]  # 使用 '*' 初始化矩阵
# # 随机选择 18 个不同的位置（索引为 0-24 的数字）
#     point_positions = [[0, 0] for _ in range(num)]  # 存储每个点的 [row, col] 位置
#     positions = random.sample(range(size*size), num)
#     # 将 0-18 的编号填充到这些位置中
#
#     for i, pos in enumerate(positions):
#         row = pos // size  # 计算行索引
#         col = pos % size   # 计算列索引
#         layout_matrix[row][col] = i  # 填充点的编号，从0开始
#         point_positions[i] = (i,row, col)  # 记录点的位置
#
#     i = 1
#     for row in range(size):
#         for col in range(size):
#             if layout_matrix[row][col] == -1:
#                 # 记录 '*' 的位置
#                 point_positions.append((-i, row, col))
#                 i=i+1
#
#     # 输出生成的矩阵
#     print("Layout",layout_matrix)
#     print("Positions",point_positions)
#
#     return layout_matrix, point_positions






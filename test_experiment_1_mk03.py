# 与 experiment_1 相同逻辑，仅算例 newdata/Mk03.txt，结果写入 test.xlsx（最优指标高亮）

import os

import numpy as np

from decode_fjspt_random import fj0
from decode_fjspt_free import fj1
from decode_fjspt_arrive import fj2

from Algo import Algo
from encode_data_Jobset import parse_Jobset
from encode_data_Layout import generate_layout, create_position, calculate_logistics

try:
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill
except ImportError as e:
    raise ImportError(
        "导出 Excel 需要 openpyxl，请执行：pip install openpyxl"
    ) from e

# 实验参数（与 experiment_1 一致）

generation = 10
popsize = 100
Pcmax = 0.6
Pcmin = 0.3
Pmmax = 0.1
Pmmin = 0.05

decode_rules = {
    "A0": fj0,
    "A1": fj1,
    "A2": fj2,
}

data_dir = "newdata"
instance = "Mk03.txt"

RESULT_XLSX = "test.xlsx"

# 浅黄填充，Excel 里比加粗更易辨认
_HIGHLIGHT_FILL = PatternFill(
    fill_type="solid",
    start_color="FFEB9C",
    end_color="FFEB9C",
)


def _best_cols_max(ws, row: int, cols: list[int]) -> None:
    """N、HV：列上取最大者高亮（并列则都高亮）。"""
    vals = [float(ws.cell(row=row, column=c).value) for c in cols]
    best = max(vals)
    for c, v in zip(cols, vals):
        if abs(v - best) <= 1e-9 * max(1.0, abs(best)):
            ws.cell(row=row, column=c).fill = _HIGHLIGHT_FILL


def _best_cols_min(ws, row: int, cols: list[int]) -> None:
    """SP、IGD：列上取最小者高亮（并列则都高亮）。"""
    vals = [float(ws.cell(row=row, column=c).value) for c in cols]
    best = min(vals)
    for c, v in zip(cols, vals):
        if abs(v - best) <= 1e-9 * max(1.0, abs(best)):
            ws.cell(row=row, column=c).fill = _HIGHLIGHT_FILL


def write_result_xlsx(
    instance_name: str,
    means: dict[str, tuple[float, float, float, float]],
    out_path: str,
) -> None:
    """
    means[rule] = (mean_N, mean_SP, mean_HV, mean_IGD)，规则顺序 A0->Rule1 …
    表头：Instance | N×3 | HV×3 | SP×3 | IGD×3；数据行对 N/HV 最大、SP/IGD 最小浅黄高亮。
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "result"

    # 第 1 行：大类表头（合并单元格）
    ws.cell(1, 1, "Instance")
    ws.merge_cells(start_row=1, start_column=2, end_row=1, end_column=4)
    ws.cell(1, 2, "N")
    ws.merge_cells(start_row=1, start_column=5, end_row=1, end_column=7)
    ws.cell(1, 5, "HV")
    ws.merge_cells(start_row=1, start_column=8, end_row=1, end_column=10)
    ws.cell(1, 8, "SP")
    ws.merge_cells(start_row=1, start_column=11, end_row=1, end_column=13)
    ws.cell(1, 11, "IGD")

    rules_label = ("Rule1", "Rule2", "Rule3")
    for base in (2, 5, 8, 11):
        for k, name in enumerate(rules_label):
            ws.cell(2, base + k, name)

    order = ("A0", "A1", "A2")
    r = 3
    ws.cell(r, 1, instance_name)

    for i, key in enumerate(order):
        m = means[key]
        ws.cell(r, 2 + i, float(m[0]))  # N
        ws.cell(r, 5 + i, float(m[2]))  # HV
        ws.cell(r, 8 + i, float(m[1]))  # SP
        ws.cell(r, 11 + i, float(m[3]))  # IGD

    _best_cols_max(ws, r, [2, 3, 4])
    _best_cols_max(ws, r, [5, 6, 7])
    _best_cols_min(ws, r, [8, 9, 10])
    _best_cols_min(ws, r, [11, 12, 13])

    wb.save(out_path)


def main() -> None:
    instance_path = os.path.join(data_dir, instance)
    if not os.path.isfile(instance_path):
        raise FileNotFoundError(f"未找到算例文件: {instance_path}")

    print(f"Running instance: {instance}")

    job_num, machine_num, job, Tmachinetime = parse_Jobset(instance_path)
    layout, size = generate_layout(machine_num)
    position = create_position(layout, size)
    logistics = calculate_logistics(position, machine_num)
    parm_data = (job, Tmachinetime, logistics)
    parm_ga = [generation, popsize, Pcmax, Pcmin, Pmmax, Pmmin]
    agv_num = max(1, machine_num // 2)

    means = {}
    for rule_name, rule_class in decode_rules.items():
        values1 = []
        values2 = []
        values3 = []
        values4 = []
        for i in range(10):
            f = rule_class(job_num, machine_num, agv_num, parm_data)
            parm_f = [f, (job, Tmachinetime)]
            ga = Algo(parm_ga, parm_f, machine_num)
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

    write_result_xlsx(instance, means, RESULT_XLSX)
    print(f"实验完成，结果已保存到 {RESULT_XLSX}（N/HV 最大、SP/IGD 最小已浅黄高亮）")


if __name__ == "__main__":
    main()

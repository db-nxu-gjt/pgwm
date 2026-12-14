# -*- coding: utf-8 -*-
"""整理 SR2 全部实验结果为论文用分类 Excel：paper/results/experiments.xlsx。

结构：README（目录与判定）+ 按管线分类的 sheet（A1/A3/A4/A5/B1/B2/B3/B4/B5/P0），
数据全部来自 results/*.csv，不做任何数值改写（汇总表直接引用多 seed 产物）。
"""
import shutil
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
R = REPO_ROOT / "results"
OUT = REPO_ROOT / "paper" / "results"
OUT.mkdir(parents=True, exist_ok=True)
XLSX = OUT / "experiments.xlsx"


def load(name, **kw):
    return pd.read_csv(R / name, **kw)


def seed_stack(pattern):
    """堆叠 per-seed 明细 CSV（文件名含 seed2026/27/28，排除混淆矩阵），加 seed 列。"""
    frames = []
    for f in sorted(R.glob(pattern)):
        if "confusion" in f.stem:
            continue
        df = pd.read_csv(f)
        s = int(f.stem.split("seed")[1])
        if "seed" in df.columns:
            df["seed"] = s
        else:
            df.insert(0, "seed", s)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


sheets = {}

# ---------- A 阶段（场站尺度） ----------
sheets["README"] = pd.DataFrame([
    ["A1_zeroshot", "A1 零样本骨干评测（gifteval 双骨干）", "views.md A1 节"],
    ["A3_residual", "A3 GNN 残差主结果 + 多 seed + 双骨干（Kelmarsh）", "views.md P0-2 节"],
    ["A3_penmanshiel", "A3 跨场站（Penmanshiel 7 机）per-seed", "views.md P0-3 节"],
    ["A4_ablation", "A4 物理四机制消融 M0-M4（3 seed mean±std）", "views.md A4 多 seed 节"],
    ["A5_baselines", "A5 基线对比（Kelmarsh 主表 + Penmanshiel 跨场站）", "views.md P0-1/P0-3 节"],
    ["B1_topology", "B1 拓扑条件化：多 seed + 三组对照 + 版本诊断 + 24ep 扩采", "views.md B1 系列节"],
    ["B1_curves", "B1 训练曲线（复绘图数据）", "—"],
    ["B2_pool", "B2 仿真池构成与 schema 对齐", "views.md B2 节"],
    ["B3_pdmp", "B3 PDMP 退化-跳跃可用性模型（校准/风险拟合/事件预测）", "views.md B3 节"],
    ["B4_tsa", "B4 TSA 四分类：多 seed + ieee118 扩样 + robustness 消融", "views.md B4 系列节"],
    ["B4_confusion", "B4 混淆矩阵（三数据集 × 扩样前后）", "—"],
    ["B5_care", "B5 CARE 预警主表 + P8 可辨识性 + A 档", "views.md B5 节"],
    ["B5_per_dataset", "B5 逐事件明细（855 事件 × 3 模型）", "—"],
    ["P0_crosssite", "P0-3 跨场站汇总（task×site×metric 长表）", "views.md P0-3 节"],
    ["判定总表", "各管线验收判定（PASS/FAIL/部分复现）", "views.md 各节"],
], columns=["sheet", "内容", "对应记录"])

sheets["A1_zeroshot"] = load("A1_backbone_gifteval.csv")

a3 = load("A3_stgnn_residual.csv")
a3_multiseed = load("A3_backbone_multiseed.csv")
a3_pen = seed_stack("A3_penmanshiel_chronos2_stgnn_residual_seed*.csv")
sheets["A3_residual"] = pd.concat([
    a3_multiseed.assign(scope="backbone_multiseed"),
    a3_pen.assign(scope="penmanshiel_perseed"),
], ignore_index=True)
sheets["A3_penmanshiel"] = a3_pen

a4 = load("A4_ablation_multiseed.csv")
a4_seeds = seed_stack("A4_mechanism_ablation_seed*.csv")
sheets["A4_ablation"] = pd.concat([
    a4.assign(scope="multiseed_mean_std"),
    a4_seeds.assign(scope="per_seed"),
], ignore_index=True)

a5_ms = load("A5_multiseed.csv")
a5_kel = seed_stack("A5_baseline_comparison_seed*.csv")
a5_pen = seed_stack("A5_baseline_comparison_penmanshiel_seed*.csv")
sheets["A5_baselines"] = pd.concat([
    a5_ms.assign(scope="kelmarsh_multiseed_mean_std"),
    a5_kel.assign(scope="kelmarsh_perseed"),
    a5_pen.assign(scope="penmanshiel_perseed"),
], ignore_index=True)

b1_frames = [
    load("B1_grid2op_topology_cond.csv").assign(scope="original_single_run"),
    load("B1_multiseed.csv").assign(scope="multiseed_mean_std"),
    seed_stack("B1_grid2op_topology_cond_seed*.csv").assign(scope="per_seed_12ep"),
    seed_stack("B1_mse_earlystop_seed*.csv").assign(scope="per_seed_mse_earlystop"),
    seed_stack("B1_grid2op_topology_cond_wseed*.csv").assign(scope="per_seed_weighted_loss_a"),
    seed_stack("B1_grid2op_topology_cond_ep24seed*.csv").assign(scope="per_seed_24ep"),
    load("B1_diag_seed2028.csv").assign(scope="version_diag_seed2028"),
]
sheets["B1_topology"] = pd.concat(b1_frames, ignore_index=True)
sheets["B1_curves"] = pd.concat(
    [pd.read_csv(f).assign(variant=f.stem.replace("B1_training_curves", ""))
     for f in sorted(R.glob("B1_training_curves*.csv"))], ignore_index=True)

sheets["B2_pool"] = pd.concat([
    load("B2_pool_summary.csv").assign(scope="pool_summary"),
    load("B2_schema_alignment.csv").assign(scope="schema_alignment"),
], ignore_index=True)

sheets["B3_pdmp"] = pd.concat([
    load("B3_pdmp_calibration.csv").assign(scope="calibration"),
    load("B3_pdmp_hazard_fit.csv").assign(scope="hazard_fit"),
    load("B3_event_prediction.csv").assign(scope="event_prediction"),
    load("B3_scale2_injection.csv").assign(scope="scale2_injection"),
], ignore_index=True)

b4_ms = load("B4_tsa_multiseed.csv")
b4_per = seed_stack("B4_tsa_fourclass_seed*.csv").drop(
    columns=[c for c in pd.read_csv(R / "B4_tsa_fourclass_seed2026.csv").columns
             if c.startswith("Unnamed")], errors="ignore")
sheets["B4_tsa"] = pd.concat([
    b4_ms.assign(scope="multiseed_mean_std"),
    b4_per.assign(scope="per_seed_1.2k"),
    seed_stack("B4_ieee118ext_seed*.csv").assign(scope="ieee118ext_per_seed_6.5k"),
    load("B4_ieee118_robustness.csv").assign(scope="robustness_variants"),
    load("B4_class_schema.csv").assign(scope="class_schema"),
], ignore_index=True)

conf_rows = []
for f in sorted(R.glob("B4_*confusion*.csv")):
    df = pd.read_csv(f)
    df.insert(0, "source", f.stem)
    conf_rows.append(df)
sheets["B4_confusion"] = pd.concat(conf_rows, ignore_index=True)

sheets["B5_care"] = pd.concat([
    load("B5_care_warning.csv").assign(scope="care_warning_main"),
    load("_b5_atier.csv").assign(scope="atier_correction"),
    load("B5_p8_identifiability.csv").assign(scope="p8_identifiability"),
], ignore_index=True)
sheets["B5_per_dataset"] = pd.concat([
    load("B5_care_per_dataset.csv").assign(scope="per_dataset"),
    load("B5_care_sensitivity.csv").assign(scope="sensitivity"),
], ignore_index=True)

sheets["P0_crosssite"] = load("P0_crosssite.csv")

sheets["判定总表"] = pd.DataFrame([
    ["A5 场站级增益（Kelmarsh）", "STGNN vs 最佳单机 +5.8%±1.0%", "PASS（≥5% 线，3 seed）"],
    ["A5 跨场站（Penmanshiel）", "+3.7%，输 iTransformer", "FAIL（增益主张限 Kelmarsh）"],
    ["A3 残差增益 chronos2", "h6 NMAE +6.1%±1.0%（逐 seed 均正）", "PASS"],
    ["A3 骨干可替换性 timesfm25", "h6 +5.8%±0.9%，终值与 chronos2 重合", "PASS"],
    ["A3 h1 劣化", "双骨干 −12.4%/−16.3%，双场站一致", "FAIL（limitation：10min 步长过度校正）"],
    ["A3 RMSE 口径跨场站", "Kelmarsh +7.7% / Penmanshiel +5.5%", "PASS（RMSE 口径复现）"],
    ["A4 四机制消融", "KCL ≥7 数量级、热稳归零、精度代价 ≤2%", "PASS（3 seed 极稳）"],
    ["B1 case14", "+58.1%±3.5%，3/3 收敛", "PASS"],
    ["B1 ieee39（12ep）", "+11.1%±22.0%，2/3 收敛", "FAIL（seed2028 难度尾部版本）"],
    ["B1 ieee39（24ep）", "+29.5%±4.9%，3/3 收敛", "PASS（数据量消融缓解）"],
    ["B1 方案 a 加权 loss", "两环境残差均退回骨干", "FAIL（定案不迭代）"],
    ["B4 ieee118（1.2k）", "focal 0.585 < logreg 0.612", "FAIL（小样本高方差）→ 扩样修复"],
    ["B4 ieee118（6.5k 扩样）", "focal 0.6265 > logreg 0.6098，3/3 逐 seed", "PASS（负结果翻转）"],
    ["B4 OvR-AUC", "torch 头三数据集全部 ≥ logreg", "PASS"],
    ["B5 G2 门 AUC", "0.608（修正口径）", "FAIL（数据本征难度，limitation）"],
    ["B5 G2 门提前量", "226.8h", "PASS"],
    ["B2 仿真池", "32,572 场景（验收线 25k）", "PASS"],
], columns=["验收项", "结果", "判定"])

with pd.ExcelWriter(XLSX, engine="openpyxl") as w:
    for name, df in sheets.items():
        df.to_excel(w, sheet_name=name[:31], index=False)

# 列宽自适应
from openpyxl import load_workbook
wb = load_workbook(XLSX)
for ws in wb.worksheets:
    for col in ws.columns:
        width = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[col[0].column_letter].width = min(width + 2, 60)
wb.save(XLSX)
print(f"OK {XLSX}  sheets={list(sheets)}")

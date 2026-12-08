"""Write numerical tables and prescribed contrasts from the completed archive."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
METHOD={
    "original":"原版",
    "direction":"只加方向输入",
    "direction_prelearn":"方向输入＋预学习",
    "direction_anchor":"方向输入＋初始化斜率",
    "version2":"三项全加（第②版）",
    "direct_prior":"直接粗补道",
    "dual_dip":"经典双倾角",
    "directional_sparse":"定向稀疏",
    "linear":"线性插值",
}
LABEL = {
    "s0":"合成直线",
    "s1":"合成曲率与相位",
    "s2":"合成走时和子波失配",
    "line03":"第03线，已有实测",
    "line04":"第04线，新留出实测",
}
CONTRAST={
    "direction_minus_original":"方向输入－原版",
    "prelearn_minus_direction":"加预学习－只加方向",
    "anchor_minus_direction":"加斜率起点－只加方向",
    "version2_minus_direction":"第②版－只加方向",
    "version2_minus_prelearn":"第②版－只加方向和预学习",
    "version2_minus_anchor":"第②版－只加方向和斜率起点",
    "version2_minus_original":"第②版－原版",
    "prelearn_anchor_interaction":"预学习和斜率起点的交互",
}


def fmt(v):
    return f"{v:.5f}" if v is not None else "无数据"


def main():
    p=json.loads((HERE/"results.json").read_text(encoding="utf-8"))
    data=p["datasets"]
    rows=["# PINNslope 逐项消融结果",
          "",
          "五组神经模型每炮相同4000总训练步、2个随机种子。相同41道每五道留一道，",
          "用9条可见道重建32条缺道。三组合成共有60个场景，第03线为已有对照，第04线此前未用。",
          "两条实测线属于同一调查。以下数字越小越好。",
          "",
          "| 数据 | 原版 | 只加方向 | 方向＋预学习 | 方向＋斜率起点 | 三项全加（②） |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,g in data.items():
        key="nmse" if name.startswith("line") else "waveform_nmse"
        values=" | ".join(fmt(g["pooled"][m][key]) for m in list(METHOD)[:5])
        rows.append(f"| {LABEL[name]} | {values} |")
    for name,g in data.items():
        field=name.startswith("line")
        rows.extend(["",f"## {LABEL[name]}",""])
        if field:
            rows.append(f"{g['shot_count']}炮、{g['target_trace_windows']}条缺道窗、"
                        f"{g['timing_windows']}个到时和{g['amplitude_windows']}个振幅代理窗口。")
            keys=("nmse","timing_mae_ms","low_energy_amp_error","low_correlation_fraction")
            display=("缺道误差","到时误差（ms）","低能量窗振幅代理误差","低相关比例")
        else:
            keys=("waveform_nmse","weak_amp_mae","weak_timing_mae","false_half_rate")
            display=("缺道误差","弱反射振幅误差","弱反射到时误差（样点）","伪弱率")
        rows.extend(["","| 方法 | "+" | ".join(display)+" |","| --- | ---: | ---: | ---: | ---: |"])
        for arm,s in g["pooled"].items():
            rows.append(f"| {METHOD[arm]} | "+" | ".join(fmt(s[k]) for k in keys)+" |")
        rows.extend(["","| 冻结对比 | 缺道误差绝对差 | 95%配对区间 | 单元数，低于/高于 |",
                     "| --- | ---: | ---: | ---: |"])
        for c,n in g["contrasts"].items():
            s=n[keys[0]]
            ci=s["interval95"]
            rows.append(f"| {CONTRAST[c]} | {fmt(s['absolute'])} | [{fmt(ci[0])}, {fmt(ci[1])}] | "
                        f"{s['units_lower']}/{s['units_higher']} |")
    rows.extend(["","预学习方案把4000总更新中的800步用于学习粗波形，剩余3200步用于正式训练。"
                 "含此步骤的比较同时反映训练时间配额重新分配。合集内种子先合并，合成按场景重抽，实测按相邻预定炮位两两成块。"
                 "实测振幅是低能量相干窗代理指标。","",
                 "[冻结协议](protocol.md) · [数值和完整区间](results.json) · [误差对比图](ablation_waveform.pdf)",""])
    (HERE/"tables.md").write_text("\n".join(rows),encoding="utf-8")


if __name__=="__main__":
    main()


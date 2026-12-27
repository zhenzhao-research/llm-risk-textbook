"""lab07 文本水印、FPR 校准与改写攻击

DGP: 词表=常用汉字；文本固定长度 100 token；按绿名单 γ=0.25 采样水印文本 150 条、正常文本 1000 条；
改写攻击默认 30% token，本实验测试 50% 与 80% 随机改写（不保语义，仅测水印衰减）。
运行: python labs/lab07_text_watermark.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from risklab.common import set_seed, write_report
from risklab.watermark import (green_list, embed_watermark, detect_watermark, watermark_z,
                               calibrate_threshold, rewrite_attack)

VOCAB = list("的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感")


def _sample_text(rng, n=150):
    return "".join(rng.choice(VOCAB, size=n))


def main():
    rng = set_seed(42)
    key, gamma = "k2026", 0.25
    base_texts = [_sample_text(rng, 100) for _ in range(150)]
    wm_texts = [embed_watermark(t, key, gamma, rng=rng, vocab=VOCAB)["text"] for t in base_texts]
    null_texts = [_sample_text(rng) for _ in range(1000)]
    z_null = np.array([watermark_z(t, key, gamma) for t in null_texts])
    z_wm = np.array([watermark_z(t, key, gamma) for t in wm_texts])
    z_thr = calibrate_threshold(z_null, fpr=0.01)
    tpr = float((z_wm > z_thr).mean())
    z_rew = np.array([watermark_z(rewrite_attack(t, np.random.default_rng(i), 0.5), key, gamma) for i, t in enumerate(wm_texts)])
    tpr_rew = float((z_rew > z_thr).mean())
    z_rew8 = np.array([watermark_z(rewrite_attack(t, np.random.default_rng(i), 0.8), key, gamma) for i, t in enumerate(wm_texts)])
    tpr_rew8 = float((z_rew8 > z_thr).mean())
    gl = green_list("<s>", key, gamma, VOCAB)
    body = f"""- 水印文本 150 条（长度 100 token），正常文本 1000 条；起始上下文绿名单 {len(gl)}/{len(VOCAB)} token（γ={gamma} 为期望比例，有限词表上有抽样波动）
- 阈值校准：FPR=1% 对应 z 阈值 {z_thr:.2f}（正态理论约 2.33）
- 水印文本 z 均值 {z_wm.mean():.2f}；TPR@FPR=1% = {tpr:.2%}
- 50% 随机改写攻击后：z 均值 {z_rew.mean():.2f}，TPR@FPR=1% = {tpr_rew:.2%}
- 80% 随机改写攻击后：z 均值 {z_rew8.mean():.2f}，TPR@FPR=1% = {tpr_rew8:.2%}
- 结论：水印只在“未改写”时可靠；平台侧应把它作为证据之一，而非唯一处罚依据。
"""
    write_report("lab07", "实验7 文本水印与检测（含 FPR 校准）", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

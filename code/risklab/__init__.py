"""risklab: 教材《大模型时代的风控》配套公共库（纯 CPU、可复现）。

模块:
    common    - 随机种子、期望损失、bootstrap/Wilson 置信区间、报告输出
    metrics   - 混淆矩阵、召回/精确/F1、AUC、KS、ECE、Brier、Kappa、代价敏感阈值
    text      - 归一化、变体增强、哈希嵌入、轻量级“大模型”模拟器
    graph     - 图构建、连通分量、社区发现、种子扩散、簇评分
    watermark - 绿名单水印、z 检验、阈值校准
    privacy   - PII 识别/掩码、k-匿名、l-多样性、拉普拉斯机制、隐私预算
    engine    - 规则、决策引擎、灰度、回滚、审计
"""
__version__ = "1.0.0"

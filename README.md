# 大模型时代的风控：原理、攻防与工程实践

**版本**：v4.2.33 教学讲义版（2026 年 12 月修订）  
**编著**：赵震（Zhen Zhao）  
**适用对象**：高校计算机、信息安全、数据科学、电子商务、金融科技等专业的高年级本科生与研究生，以及内容审核、账号安全、反爬、反欺诈、AI 应用安全与合规方向的从业者。

**生成与审阅说明**：本版正文、代码、图表与文档在编写和修订过程中使用了 AI 辅助生成与编辑，最终内容由作者组织与确认。文中的审稿、法务与读者数据均为模拟，不是真人评审、真实律师意见或真实试读；真实外部读者与机构验证为 0。本版为非正式出版电子教学版，无 ISBN，未经出版社三审三校。

## 仓库内容

| 路径 | 内容 |
|---|---|
| [`book/大模型时代的风控_教材.pdf`](book/大模型时代的风控_教材.pdf) | 教材 PDF（v4.2.33，430 页） |
| [`book/大模型时代的风控_教材.docx`](book/大模型时代的风控_教材.docx) | 教材 Word 可编辑版（v4.2.33） |
| [`book/大模型时代的风控_配套代码_v4.2.33.zip`](book/大模型时代的风控_配套代码_v4.2.33.zip) | 配套代码压缩包（76 个文件，不含 `.git` 与测试缓存） |
| [`code/`](code/) | 配套代码源目录：公共库 `risklab`、18 个编号实验、41 项测试与报告输出 |
| [`code/README.md`](code/README.md) | 配套代码使用说明、目录结构、安全与合规声明 |
| [`code/ERRATA.md`](code/ERRATA.md) | 版本修订摘要与已知问题 |
| [`code/AI_GENERATION_DISCLOSURE.md`](code/AI_GENERATION_DISCLOSURE.md) | 仓库完整 AI 披露与审阅说明 |
| [`EDITION.md`](EDITION.md) | 版本页：发布资产、许可、勘误与引用信息 |
| [`RELEASE_NOTES.md`](RELEASE_NOTES.md) | v4.2.33 发布说明：本版变更、资产与校验入口 |
| [`LICENSE.md`](LICENSE.md) | 教材与配套代码的分流许可说明 |
| [`SHA256SUMS`](SHA256SUMS) | PDF、Word、配套代码 zip 的 SHA-256 校验值 |

## 快速开始

环境要求：Python 3.12（已验证；3.10+ 理论兼容但未逐版本验证），pip。

```bash
cd code
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c constraints.txt
python run_all.py                # 跑 19 个实验脚本 + pytest
python run_all.py --no-tests     # 只跑实验
pytest -q tests/test_labs.py     # 只跑测试
```

全部必跑实验可在普通 CPU 上运行，不依赖 GPU、不调用外部 API、不需要联网；所有数据为教学模拟或公开合成数据，不含真实个人信息。使用细节与实验说明见 [`code/README.md`](code/README.md)。

## 版本与勘误

当前版本为 v4.2.33，与教材和配套代码同步。主要修订摘要与已知问题见 [`code/ERRATA.md`](code/ERRATA.md)。引用教材时请注明书名与章节；二次分发代码请保留 [`code/LICENSE`](code/LICENSE)、代码 README 与“教学模拟、非真实数据”的说明。

## 许可

- **教材正文、PDF、Word 与图表**：© 2026 赵震（Zhen Zhao），保留所有权利；未经书面许可，不得以任何形式复制、发行或用于商业培训。课堂使用与个人学习可引用并注明出处。
- **配套代码**：采用 MIT License，完整条款见 [`code/LICENSE`](code/LICENSE)。教材正文与图表不在 MIT 许可范围内。
- 完整分流许可说明见 [`LICENSE.md`](LICENSE.md)。

## 引用格式

赵震（Zhen Zhao）. 大模型时代的风控：原理、攻防与工程实践（v4.2.33 教学讲义版）[Z]. 2026.
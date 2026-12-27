# Release Notes — 大模型时代的风控：原理、攻防与工程实践 v4.2.33

- 发布日期：2026-12-28
- 版本：v4.2.33 教学讲义版
- 交付类型：公开电子教学版（非正式出版）
- 源仓库与版本：`https://github.com/zhenzhao-research/llm-risk-textbook`（tag `v4.2.33`）

## 本版内容

- 补全作者个人署名：教材封面、版权页、Word 文档属性，以及 README、EDITION、LICENSE 与配套代码文档统一署名“赵震（Zhen Zhao）”。
- 版本号、配套代码 zip 文件名与资产校验值同步更新至 v4.2.33；正文与实验代码内容与 v4.2.32 相同，本版不新增功能或内容修订。
- 配套代码包含公共库 `risklab`、18 个编号实验、41 项测试与一键运行脚本；配套代码 zip 共 76 个文件。
- 验证环境：Python 3.12；全部必跑实验可在普通 CPU 上离线运行，不依赖 GPU、外部 API 或联网。

## 资产与校验

| 文件 | 角色 | 字节数 | 页数 | SHA-256 |
|---|---|---:|---:|---|
| `book/大模型时代的风控_教材.pdf` | PDF | 5,261,614 | 430 | `004473adc931dd7e42f455d0c3f7efd4634e650b82b20a45d0c9c95dffeb2615` |
| `book/大模型时代的风控_教材.docx` | Word | 2,409,853 | — | `0b17b4086cc436c72a7d939bc89aea41089a32e260f99bb9ea4fc0d2a534ff71` |
| `book/大模型时代的风控_配套代码_v4.2.33.zip` | 配套代码 zip | 175,403 | — | `5f3bc35badb5ee395aa509ba5e421f45c41d16d9351e9d8bbfd9d7ba299e6621` |

校验入口：[SHA256SUMS](SHA256SUMS)。版本页见 [EDITION.md](EDITION.md)。

## 已知问题

当前版本未发现未关闭的阻断性问题；已知问题与历史勘误见 [code/ERRATA.md](code/ERRATA.md)。

## 生成与审阅说明

生成与审阅说明见书内版本页 / README：[完整披露](README.md)。

## 许可

正文、PDF、Word 与图表保留所有权利；配套代码采用 MIT License。完整说明见 [LICENSE.md](LICENSE.md) 与 [code/LICENSE](code/LICENSE)。

## 勘误与反馈

请通过 [code/ERRATA.md](code/ERRATA.md) 的格式提交问题；仓库 issue 页面也可提交。
# Release Notes — 大模型时代的风控：原理、攻防与工程实践 v4.2.32

- 发布日期：2026-12-28
- 版本：v4.2.32 教学讲义版
- 交付类型：公开电子教学版（非正式出版）
- 源仓库与内容 commit：`https://github.com/zhenzhao-research/llm-risk-textbook` @ `449f28b`

## 本版内容

- 更新附录 H.2 与参考文献，补入 GB/T 45654—2025、GB/T 45652—2025、GB/T 45674—2025，并修正服务提供者编码规则条目。
- 统一教材版权页、README 与 PDF 中的「生成与审阅说明」；配套代码与教材同步至 v4.2.32。
- 清理读者层的版本流水与内部过程表述，修正 lab09 报告中的本机模型路径为相对路径。
- 配套代码包含公共库 `risklab`、18 个编号实验、41 项测试与一键运行脚本；配套代码 zip 共 76 个文件。
- 验证环境：Python 3.12；全部必跑实验可在普通 CPU 上离线运行，不依赖 GPU、外部 API 或联网。

## 资产与校验

| 文件 | 角色 | 字节数 | 页数 | SHA-256 |
|---|---|---:|---:|---|
| `book/大模型时代的风控_教材.pdf` | PDF | 5,257,399 | 430 | `8255c128a29211e72597c3b61042f4d78495c00a899b5eab50c2e604bcfba378` |
| `book/大模型时代的风控_教材.docx` | Word | 2,406,576 | — | `d81e23dcae7be9dc8645a92470ebdd04fbc4436bcd9f0c9bb4c490ee8014a519` |
| `book/大模型时代的风控_配套代码_v4.2.32.zip` | 配套代码 zip | 179,585 | — | `f132f3c2614c7a71027c3342226e66ab1de2ce400d2f0d7ec4286d509d8bc6dd` |

校验入口：[SHA256SUMS](SHA256SUMS)。版本页见 [EDITION.md](EDITION.md)。

## 已知问题

当前版本未发现未关闭的阻断性问题；已知问题与历史勘误见 [code/ERRATA.md](code/ERRATA.md)。

## 生成与审阅说明

生成与审阅说明见书内版本页 / README：[完整披露](README.md)。

## 许可

正文、PDF、Word 与图表保留所有权利；配套代码采用 MIT License。完整说明见 [LICENSE.md](LICENSE.md) 与 [code/LICENSE](code/LICENSE)。

## 勘误与反馈

请通过 [code/ERRATA.md](code/ERRATA.md) 的格式提交问题；仓库 issue 页面也可提交。
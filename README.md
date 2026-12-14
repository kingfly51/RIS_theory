# RIS 扎根理论工作台

RIS 扎根理论工作台是一款 Windows 桌面应用，面向使用开放式问卷、访谈回答等文本材料开展质性分析的研究者。它把论文配套的编码流程放进同一个界面。选择模型和文本文件夹后，即可运行**开放式编码、两轮嵌入合并、主轴编码和选择性编码**，并预览编码表、核心范畴、理论框架和理论故事线。

**[下载 Windows 应用包](https://github.com/kingfly51/RIS_theory/blob/main/RIS-Theory-Windows.zip)**

## 论文信息

**Can large language models build psychological theories automatically? Take rest intolerance as an example**

Fei Wang, Haoran Song, Xiaoxuan Meng, Ting Wang, Xuanjing Ji, Yongkang Ji, Can Jiang, Nan Zhao, and Tingshao Zhu. [ChinaXiv 预印本（2025 年 12 月 22 日，DOI 10.12074/202512.00151）](https://doi.org/10.12074/202512.00151)

研究考察了在研究者设定分析流程的条件下，大语言模型能否根据开放式回答构建心理学理论。研究招募了 469 名大学生，最终纳入 168 名高休息不耐受参与者的回答进行编码。研究团队结合 Qwen3-Max 和 Qwen3-Embedding-0.6B 完成编码与合并，将模型的编码结果与三名人工专家的结果进行比较。研究提出了休息不耐受的绩效内化模型（Performance Internalization Model of Rest Intolerance），并通过叙事评价和问卷数据进一步检验该模型。

### 论文技术路线图

![论文图 2。开放式编码后进行两轮嵌入相似度合并，再完成主轴编码和选择性编码，形成理论框架。](docs/technical-roadmap.png)

*图 2 取自英文手稿。桌面工作台实现图中的五个编码与合并阶段。论文中的专家评估和问卷验证见研究配套材料。*

## 快速开始

1. 打开下载页，点击 **Download raw file**，下载 `RIS-Theory-Windows.zip`。在 Windows 中右键选择 **全部解压缩**。
2. 进入解压后的 `RIS-Theory-Windows` 文件夹，双击 `run_gui.bat`。首次安装依赖需要联网。如果电脑尚未安装 Python，请先安装 64 位 Python 3.12 或 3.13。 [Python Windows 下载页](https://www.python.org/downloads/windows/)
3. 点击 **体验离线演示**。程序会用虚构回答和模拟模型走完五个阶段，无需填写 API Key 或下载模型权重。完成后可直接在右侧查看理论故事线和编码表。
4. 准备正式运行时，打开 **API 与模型**，配置一个文本生成模型和一个嵌入模型，再点击 **运行全流程**。程序内的 **使用教程** 会打开压缩包自带的图文指南 `使用教程.html`。

压缩包包含三份可用于首次试跑的 UTF-8 测试文本。正式运行默认从 `test_data/` 读取文本，结果写入 `test_output/`。换成自己的数据时，把每条回答或访谈记录保存为单独的 `.txt` 文件，然后在 **路径** 页选择对应目录。

## 界面预览

**运行与结果预览。** 左侧显示五个分析阶段的进度，可以勾选需要执行的阶段。右侧显示输出文件和运行日志。图中预览的是离线演示生成的理论故事线。

![运行页。左侧列出已完成的五个阶段，右侧预览离线演示的理论故事线。](docs/app-preview.png)

**API 与模型。** 上方选择文本生成服务、填写模型 ID 并测试连接。下方选择用于两轮合并的本地嵌入模型文件夹。图中以 Ollama 和 Qwen3-Embedding-0.6B 为例。

![模型设置页。上方为 Ollama 接口和模型 ID，下方为本地嵌入模型路径。](docs/app-model-settings.png)

## 配置模型

| 模型 | 负责的步骤 | 怎么设置 |
| --- | --- | --- |
| 云端文本生成模型 | 开放式、主轴和选择性编码 | 从 DeepSeek、Kimi、通义千问、智谱 GLM、豆包等预设中选择服务，填写该平台的模型 ID 和 API Key，再点击 **测试连接**。也可以手填兼容 OpenAI Chat Completions 的接口地址。 |
| 本地文本生成模型 | 开放式、主轴和选择性编码 | 先启动 Ollama、LM Studio 或 vLLM，再选择相应预设并填写已加载的模型 ID。Ollama 默认地址为 `http://localhost:11434/v1`，模型 ID 可从 `ollama list` 复制，使用本机默认接口时 API Key 可留空。 |
| 本地嵌入模型 | 两轮编码合并 | 在 **API 与模型** 中选择含模型配置和权重的 SentenceTransformer 模型文件夹。论文使用 `Qwen3-Embedding-0.6B`，也可在应用内开启缺失时下载。 |

首次打开时由使用者选择文本生成服务和模型。API Key 输入框默认收起，粘贴的密钥仅在本次打开期间有效。使用云端生成模型时，编码所需的文本会发往所选服务。 [Ollama 兼容接口文档](https://docs.ollama.com/api/openai-compatibility) · [Qwen3-Embedding-0.6B 模型页](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

## 五个阶段和输出

| 阶段 | 主要结果 | 默认输出子目录 |
| --- | --- | --- |
| 开放式编码 | 从原文提取初始概念，保存逐条编码与汇总编码表 | `Open_output/` |
| 第 1 轮嵌入合并 | 根据文本嵌入的余弦相似度合并相近编码 | `embedding_first/` |
| 第 2 轮嵌入合并 | 对第一轮保留的编码再次合并，整理成主轴编码的输入 | `embedding_second/` |
| 主轴编码 | 将编码组织成较高层级的类别，梳理类别之间的关系 | `Axial_output/` |
| 选择性编码 | 提炼核心范畴，生成成因理论框架、理论故事线和理论总结 | `Selective_output/` |

可以一次运行全流程，也可以勾选指定阶段。结果页可直接预览文本和 CSV，运行日志可用于查看处理进度或排查失败的输入。

## 研究设置

**参数**页可调整三个编码阶段的温度、`top_p` 和两轮合并阈值。论文配套默认值为开放式编码 `0.5`、主轴编码 `0.5`、选择性编码 `0.3`，`top_p` 为 `0.5`，合并阈值依次为 `0.85` 和 `0.75`。提示词可在 **提示词（高级）** 中查看和修改。

进行方法复现或比较不同设置时，建议记录生成模型及版本、嵌入模型、提示词和参数。生成的理论框架可作为分析草案，由研究者结合原始材料核查和修订。论文配套脚本与补充材料可在仓库中查看。 [RIS_theory 研究代码仓库](https://github.com/kingfly51/RIS_theory)

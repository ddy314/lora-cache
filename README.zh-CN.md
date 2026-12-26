# 多个 LoRA 专家能共用一份 KV 缓存吗？

**Daoyu Dong** · 电子科技大学 · 研究预印本

[英文论文](artifacts/one-kv-cache.pdf) · [ICLR 排版预览](artifacts/iclr-preview.pdf) · [在 Colab 打开](https://colab.research.google.com/github/ddy314/lora-cache/blob/v0.1.0/examples/handoff.ipynb) · [English](README.md) · [复现包](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/one-kv-cache.zip) · [交互图表](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/explorer.html) · [Python 安装包](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/value_frames-0.1.0-py3-none-any.whl) · [PEFT 示例](docs/using-peft.md) · [复现指南](docs/reproduction.md)

一个智能体读完了几千字的报告，另一个调用了工具。直到结果返回，系统才知道要请哪位专家回答。如果它们是同一语言模型上的几个 LoRA 适配器，最后一位专家能直接接着读吗？

困难在于，每位专家读同一段文字，写进缓存的键和值都可能不同。让新专家自己把全文再读一遍，能还原它原本的判断，代价也随历史变长。把旧缓存原样交出去很快，但它可能因此给出另一份答案。

![前两位专家把值写到共享坐标中，第三位只需转换注意力加权和。右图比较四个模型上完整回答与重算结果的一致率。](artifacts/figures/overview/overview.png)

论文提出 **Value Frames**。每位专家学一套可逆的坐标变换。写入时保留自己的键，把值变换到共享坐标。读取时先照常做注意力计算，再把加权和变换到自己的坐标。无论历史里有几位写入者，切换时都不用改一个旧位置。新专家只需单独和基础模型做校准，早先的专家也不用重新拟合。

## 接手后，还能给出原来的答案吗？

我们让四个模型回答[同一批 1,536 个请求](configs/common.json)，覆盖工具调用、SQL 查询和多跳问答。14 个适配器共完成 6,144 次交接。以接手的专家重读全文为参照，共享坐标让下一词预测的平均 KL 散度比直接复用低 **63.9%**，配对 95% 区间为 60.6% 至 66.7%。完整输出一致率从 **56.4% 提高到 68.8%**，多复现了 763 个原答案。

| 如何处理已有历史 | 与重算的平均 KL，毫纳特 ↓ | 完整输出一致率 ↑ |
| --- | ---: | ---: |
| 原样复用 | 47.18 | 56.4% |
| 重算最后 32 个词元 | 24.69 | 61.7% |
| 用每个位置的值拟合变换 | 25.11 | 66.5% |
| **用注意力实际读出的结果拟合变换** | **17.05** | **68.8%** |

**重新训练三次，结果如何？** 最初一组 0.5B 专家让 KL 下降 59.3%。更换训练样本、初始化和批次顺序后，[另外三组](reports/training-seeds.csv)降幅为 48.4% 到 49.2%，完整匹配率提高 8.9 到 9.6 个百分点。这三组用了相同的测试题，单独报告。

**换掉第一个读报告的人，收益就变了。** 在 CoQA 多轮对话中，我们固定所有文字和后续角色，只换开头段落的写入者。7B 专家接手别人读过的段落，平均 KL 降低 44.9 毫纳特。换成自己当初读过的段落，只降低 1.3。两者之差为 43.6 毫纳特，95% 区间为 31.7 至 56.6。

**原来的专家也会犯错。** 第一位 7B SQL 专家接手后，共享坐标让 512 道题的 KL 全部降低。但限答 96 个词元时，原样复用修正了专家原本答错的 93 道题，共享坐标只修正了 53 道。[把上限放宽到 256](reports/sql-budget.csv) 后，原样复用仍多答对 38 道。换成第二位 SQL 专家，共享坐标多答对 7 道，差距小，方向也不确定。[各项任务的实测结果](reports/cells.csv)分别给出了复现原答案和做对题目的成绩。

**一次工具调用能改变下一位专家读到的内容。** 第一位专家请求页面，第二位还有一次机会，最后由第三位回答。在 256 道 HotpotQA 题中，7B 专家首次请求被拒 152 次。对这些题，原样复用时第二位专家只有 1 次取回了支持答案的页面，换用共享坐标后有 28 次。这是探索性结果。另用 0.5B 系统做了 [512 道新题](docs/feedback.md)，在 102 次首次请求被拒后，两种方法分别找回 13 次和 14 次。

## 下一位专家要等多久？

先读一份 8,213 词元的文档，再提出一个写入者没见过的问题。用一张 L4 跑 Qwen2.5 7B，适配器都已驻留显存。用标准 PEFT 切换到接手专家，重读全文到输出首词需要 **4,109 毫秒**，编译后的共享坐标用 **127 毫秒**，原样复用用 **128 毫秒**。

![交接到首词的等待时间和从第一次读文档到输出 16 个词元的全程时间](artifacts/figures/serving/serving.png)

32.4 倍的加速比只适用于文档已经读完的交接阶段。把第一次读取和生成 16 个词元的时间都算进去，整次请求从 9.46 秒缩短到 5.50 秒，快了 **1.72 倍**。这些数字是单请求 11 轮计时的中位数。可以用[两位公开的 7B 专家](docs/using-peft.md#compare-two-public-7b-adapters-on-your-own-text)换自己的文档试试。

再换成 **64 篇文档**，长度从 4,347 到 14,876 词元，重读全文和编译后交接的首词等待时间中位数分别是 3,999 和 128 毫秒。与原样复用相比，首词预测的 KL 从 219.6 降到 138.5 毫纳特，答案 F1 的差异尚不确定。

## 为什么只看 LoRA 的奇异值还不够？

低秩只告诉我们每位专家改动了多少个方向。多人共用缓存时，还得知道这些方向之间有多少重合。论文构造了两组更新，在一个矩阵分解训练问题的每一步，任意实线性组合都有相同的奇异值谱。要从一次注意力读取中精确还原所需信息，一组每头只需 64 维，另一组却要 96 维。

这也解释了为什么实际方法把拟合目标放在注意力的读出结果上。存下所有专家在每个位置想要的值可能超出容量，实际问题只需要读出其中一部分组合。可以直接查看[最小宽度证明](paper/width.tex)、[同谱构造](paper/spectra.tex)和[多位专家共享时的秩预算](paper/capacity.tex)。

## 在自己的机器上试用

[示例笔记本](examples/handoff.ipynb)默认在 CPU 上复算论文的主要结果。在 [Colab](https://colab.research.google.com/github/ddy314/lora-cache/blob/v0.1.0/examples/handoff.ipynb) 里选 `small` 可以训练两位小模型专家，选 `public-7b` 可以让两位公开的 7B 专家接力处理自己的文档。

只装 NumPy，运行 `make demo` 就能看到四次读写和两组同谱构造。要跑真实模型，先安装[模型依赖](requirements-models.txt)，在支持 bfloat16 的 GPU 上运行 `bash examples/quickstart.sh`，或用 `bash examples/quickstart.sh cpu` 跑小样例。也可以直接复制 [Colab 单元格](docs/using-peft.md#try-it-in-colab)。

脚本从公开来源下载约 1 GiB 的模型和数据，训练两个小适配器，分别演示中途加入新专家和[使用导出的标准 PEFT 适配器](examples/compiled_handoff.py)。工具专家先读一份通知，阅读专家随后才看到问题，程序会逐项核对旧缓存的存储地址和内容。

**有 L4 时，可以直接试两位公开的 7B 专家，无需训练。** [这个例子](docs/using-peft.md#compare-two-public-7b-adapters-on-your-own-text)并排给出四种读法的答案、首词分布差异和完整输出一致性。加上 `--document 文件名` 和 `--question "你的问题"` 就能换成自己的文档。

```sh
python scripts/fetch.py q7 tool rag
python -m examples.compare
```

[使用指南](docs/using-peft.md)说明了如何校准自己的适配器、限制导出秩，以及把变换合进 LoRA 权重。参与交接的专家需要使用同一基础模型、分词器、注意力布局和有权访问的对话。缓存不会重写，每次注意力计算仍然会读取已有历史。

## 复算论文结果

安装[分析依赖](requirements.txt)后，在项目根目录运行以下命令。

```sh
make verify test
make analysis tables explorer
```

这些步骤只用 CPU 和随项目提供的[测量记录](evidence)，无需下载模型。[测量字段指南](docs/measurements.md)给出了一个只依赖 PyArrow 的例子，可以直接从预测记录复算两项主要结果。另附[原参数复跑和四次重新训练的记录](replications)、[统计结果](reports)和[两种排版共用的正文](paper/body.tex)。下载[复现包](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/one-kv-cache.zip)，或把[交互图表](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/explorer.html)保存到本地打开，就能切换任务、对照方法和模型。更完整的实验步骤见[复现指南](docs/reproduction.md)。

[引用信息](CITATION.cff) · [LaTeX 源码](https://github.com/ddy314/lora-cache/releases/download/v0.1.0/paper-source.zip) · [主实验设计](docs/protocol.md) · [模型与数据版本](configs/assets.json)

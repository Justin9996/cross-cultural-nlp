# 跨平台商品评论分析管线

> 一条从爬虫到结论的完整数据管线：抓取京东与 Amazon 的 iPhone 16 评论，用 BERTopic 做主题建模，结合 Hofstede 文化维度与 TOPSIS 熵权法，量化两个平台评论的主题与情感差异。
>
> 南京大学 项目制课程

## 背景与问题

同一款产品，中国消费者和美国消费者的差评在说什么？差异是产品问题还是文化差异？

这个问题在跨境电商、产品出海场景中有实际价值：如果差异来自文化而非产品，那么针对性的本地化策略就能解决问题。

## 我做了什么

独立搭建完整数据管线：

1. **数据采集** — 编写爬虫抓取京东与 Amazon 的 iPhone 16 评论
2. **预处理** — 清洗、去重、Amazon 评论翻译为中文以便跨语言对比
3. **主题建模** — 使用 BERTopic 分别对两个平台建模，并做多语言嵌入对比实验
4. **文化维度分析** — 引入 Hofstede 文化维度框架量化差异
5. **量化评价** — 使用熵权法 + TOPSIS 对平台表现排序
6. **可视化与报告** — 词云、雷达图、热力图、综合看板

涉及 12 个 Python 脚本，数据落 SQLite。

## 技术栈

`Python` `BERTopic` `sentence-transformers` `Hofstede 文化维度` `熵权法 / TOPSIS` `SQLite` `matplotlib`

## 结果

各取 200 条评论，两平台指标对比如下：

| 指标 | 京东 | Amazon |
|---|---|---|
| 平均评分 | 4.96 | 4.80 |
| 正向评论占比 | 94% | 60% |
| 负向评论占比 | 3% | 20% |
| 抱怨率 | 20% | 90% |
| 平均评论长度 | 63 字 | 550 字 |
| 情感强度 | 0.492 | 0.148 |
| **TOPSIS 贴近度** | **0.586** | 0.414 |

**主要发现**：两个平台的评分接近，但评论行为差异显著——Amazon 评论的平均长度约为京东的 8.7 倍，抱怨率高达 90%（京东 20%）。评分层面看不出问题，文本层面却暴露出明显的负面表达差异，说明单一评分指标会掩盖真实的用户反馈。

熵权法给出的各指标权重接近均等，因此 TOPSIS 排序主要由指标原始分布决定，京东综合贴近度（0.586）高于 Amazon（0.414）。

（注：样本量为课程演示规模，结论用于方法演示而非商业决策。）

## 如何运行

运行环境：Python 3.10+。主要依赖 `pandas`、`numpy`、`matplotlib`、`jieba`、`bertopic`、`sentence-transformers`；爬虫脚本还需要 `DrissionPage` 和本机 Edge。

所有脚本都在 `数据/` 目录下，以该目录为工作目录读写 CSV 和输出。仓库只保留了脚本与输出结果（图表、CSV、报告），**原始评论 CSV 没有随仓库提供**，需要自己采集，或放入同名文件。

在 `数据/` 目录下按管线顺序运行（PowerShell）：

```powershell
# 1. 采集原始评论（脚本内的 BROWSER_PATH / PROFILE_PATH 是本机路径，改成自己的）
python jd_reviews.py
python amazon_review.py

# 2. 清洗，产出 processed_jd_comments.csv / processed_amazon_comments.csv
python processed_jd_data.py
python processed_amazon_data.py

# 3. 可选：把 Amazon 评论翻成中文，做跨语言对比
python translate_amazon_to_zh.py --in_csv processed_amazon_comments.csv --out_csv amazon_translated_zh.csv

# 4. 主题建模（两个平台各跑一次；多语言嵌入对比是可选实验）
python run_bertopic_single.py --in_csv processed_jd_comments.csv --outdir outputs_jd_bertopic --platform jd
python run_bertopic_single.py --in_csv processed_amazon_comments.csv --outdir outputs_amz_bertopic --platform amazon
python run_bertopic_multilingual_compare.py

# 5. 文化维度、熵权 + TOPSIS、可视化
python hofstede_analysis.py
python platform_eval.py
python step6_visualization.py
```

若干脚本的输入文件名写在文件顶部的配置区（例如 `processed_jd_data.py` 的 `IN_CSV`），用之前改成自己的原始数据文件名；其余脚本按默认路径读取 `数据/` 下的 CSV，可先用 `--help` 查看各脚本支持的参数。结果目录 `eval_outputs_entropy/`、`hofstede_outputs/`、`step6_outputs/` 已随仓库提交，可直接查看。

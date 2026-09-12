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

涉及 14 个 Python 脚本，数据落 SQLite。

## 技术栈

`Python` `BERTopic` `sentence-transformers` `Hofstede 文化维度` `熵权法 / TOPSIS` `SQLite` `matplotlib`

## 结果

- 完成两个平台的主题分布对比与情感强度量化
- 通过熵权法确定各指标权重，TOPSIS 给出平台综合排序
- 输出营销策略建议报告

（在此补充具体结论数字）

## 如何运行

```bash
pip install pandas numpy matplotlib bertopic sentence-transformers scikit-learn
python 数据/jd_reviews.py        # 抓取京东评论
python 数据/amazon_review.py     # 抓取 Amazon 评论
python 数据/processed_jd_data.py
python 数据/run_bertopic_multilingual_compare.py
python 数据/hofstede_analysis.py
python 数据/step6_visualization.py
```

> 注：原始评论数据（`*.csv`）体积较大，未纳入仓库。脚本保留完整可复现逻辑。

## 数据目录说明

- `数据/eval_outputs_entropy/` — 熵权法与 TOPSIS 评价结果
- `数据/hofstede_outputs/` — 文化维度分析结果
- `数据/step6_outputs/` — 可视化看板与策略报告
- `结题/` — 结题报告与答辩讲稿

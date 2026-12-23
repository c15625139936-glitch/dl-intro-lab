# dl-intro-lab —《硅谷技术大牛 Siraj 带你入门深度学习》的 10 个可运行 lab

对应课程：<https://cloud.tencent.com/edu/learning/course-1040-793>（10 节 / 1.7 小时 / 讲师 Siraj Raval / 机构 AI慕课）。

**一句话结论：这门课的 10 个目录页，每一个都能落成一段 200 行以内、纯 numpy、能在 3 秒内跑完并自报"过没过"的代码 —— 而且每一节的论断都能被一串数字裁决，而不是"看起来跑通了"。**

## 为什么是这 10 个 lab

课程用 TFLearn（TensorFlow 1.x 的封装）演示：情感分类、图像分类、股市预测、艺术/音乐/诗歌生成。问题是：

- TFLearn 已经停止维护，装不上（TF 1.x 在 Python 3.11+ 无轮子）；
- 就算装上，`tflearn.lstm(net, 128)` 一行就把 LSTM 藏起来了，你不知道门里发生了什么；
- 更关键的是：**跑通 ≠ 学到**。原课程的输出是"生成了一首诗"，但没人问"它是在写还是在背"。

所以这个项目换了个做法：**不用任何深度学习框架，手写前向和反向，然后用有限差分验证梯度是对的**，再用 gate 把每一节的论断钉死成可以 FAIL 的数字。

```
每个 lab = 一个能跑的脚本 + 一组 PASS/FAIL 的 gate + 一份待填的答案册
```

## 快速开始

只需 numpy（3.12 环境实测 numpy 2.5.5）：

```bash
python3 -c "import numpy; print(numpy.__version__)"   # 确认有 numpy
bash run_all.sh                                        # 跑全部 10 个，约 60 秒
bash run_all.sh 8                                      # 只跑 E08
python3 scripts/e10_poetry.py --epochs 20              # 单个 lab 带参数
```

全部通过时最后一行是 `ALL PASS`，退出码 0；任何一个 gate 红掉，退出码 1 并打印红的分支。

## 10 个 lab 与它们的核心数字（seed=2026 实测）

| # | 课程节 | 脚本 | gate | 最该记住的那个数字 |
|---|---|---|---|---|
| E01 | 1.1 机器学习的类型 / 何时用 ML | `e01_when_ml.py` | 5/5 | 规则任务上规则 1.0000 vs MLP 0.9967；模糊任务上 MLP 0.9783 vs 规则 0.7917 |
| E02 | 1.2 神经网络架构与类型 | `e02_architectures.py` | 5/5 | 线性模型 XOR 0.5138（天花板 0.5）；单隐层 1.0000 |
| E03 | 1.3 云计算与情感分析 | `e03_sentiment.py` | 6/6 | 全猜多数类 acc 0.7033 但 F1 只有 0.4129；TF-IDF+LR 的 F1 0.9193±0.0156 |
| E04 | 1.4 数学记号与推荐系统 | `e04_recsys.py` | 7/7 | MF 的 RMSE 0.6856 vs 全局均值 0.9161（降 25.2%）；recall@10 0.3737 vs ItemKNN 0.1768 |
| E05 | 1.5 数据准备（清洗/正则化/降维） | `e05_data_prep.py` | 7/7 | 裸喂 0.5744 → 只标准化 0.8022 → 清洗后 0.9622 |
| E06 | 1.6 无人机图片追寻 | `e06_drone_tracking.py` | 5/5 | 同一个分类器：逐帧 argmax 命中 0.50 → 加运动先验 0.74 |
| E07 | 1.7 预测股市变动 | `e07_stock.py` | 6/6 | 收益率 R² −0.19（学不到）；换成 |收益率| 后 R² +0.2378（学得到） |
| E08 | 1.8 生成新的艺术作品 | `e08_style_transfer.py` | 5/5 | α=0.1/1/10 → 内容 PSNR 12.45/15.50/20.22 dB，风格距离降 96%/84%/38% |
| E09 | 1.9 生成新的音乐 | `e09_music.py` | 7/7 | LSTM NLL 0.8550 vs 2-gram 0.9487 vs 4-gram 0.8314 —— **追平，没赢** |
| E10 | 1.10 写诗（LSTM + NLP） | `e10_poetry.py` | 9/9 | 押韵率 85%（LSTM）vs 0%（2-gram）；低温度 5-gram 重合率 51.5% —— 它在背 |

合计 **62 个 gate**，全部 PASS，总耗时约 61 秒（其中 E10 占 42 秒）。

## 目录

```
dlkit/            手写的最小深度学习库（纯 numpy）
  nn.py           Linear / ReLU / Tanh / Sigmoid / CE / MSE / MLP / Adam / gradcheck
  lstm.py         LSTM 四门 + 完整 BPTT；CharLM（字符级语言模型，支持温度与 top-k）
  rnn.py          Elman RNN + BPTT（E07 用）
  conv.py         3×3 卷积 + 反向、avgpool、Gram 矩阵、FixedFeats（固定随机卷积当"眼睛"）
  metrics.py      accuracy / macro-F1 / RMSE / recall@k / NDCG / JS / 熵 / 困惑度 / R²
  text.py         中文按字英文按词的 tokenize、n-gram、TF-IDF、逻辑回归
  gates.py        Gates 类：add / ge / le / finish，统一打印 PASS/FAIL 与退出码
scripts/          e01..e10（每个脚本头部注释都写清"这一节裁决什么论断、为什么这么造数据"）
docs/
  课程映射.md     官网 10 节 ↔ lab ↔ 数字 ↔ 上云可选做法
  answers/        10 份答案册（先自己填，末尾才有参考答案）
out/              产物：日志、风格迁移的 PPM、生成的 WAV、生成的"诗"
run_all.sh        一键跑全部
ci/ci.yml         GitHub Actions 配置（放在 ci/ 而不是 .github/workflows/，因为 OAuth token
                  没有 workflow 权限；启用方法见 ci/README.md）
```

## 四件必须说清楚的诚实边界

1. **没有用 TFLearn / TensorFlow。** 这不是"降级"，是这一节唯一能验证"你真的懂"的方式：`lstm.py` 的四门和 BPTT 都能被有限差分验到 1e-7 量级（E09/E10 开头各跑一次）。
2. **E08 不是艺术级风格迁移。** 真版本要 VGG19 的 80MB 权重；这里用固定随机卷积层，损失的**结构**完全一样（内容 MSE + 风格 Gram），但审美效果差得远。这一点在脚本注释和答案册里都写死了。
3. **可复现 ≠ 跨平台逐位一致。** 固定 `--seed 2026` 时随机数序列完全相同（PCG64），但 arm64 与 x86 的 BLAS/浮点实现有细微差异，会在决策边界上翻转个别样本（实测 E01 的 MLP 在 Apple Silicon 上是 0.9767，在 x86 上是 0.9783，差 1/600）。所有 gate 阈值都留了这个余量；**答案册里填你自己的数字，不要抄文档里的。**
4. **E09/E10 的语料是合成的。** 音乐是规则生成的五声音阶旋律，诗是按"五言四句、偶句押韵"拼出来的合成诗。好处是可复现、无版权问题、结构可控；代价是**它证明的是"模型能学到这个合成结构"，不等于"能写唐诗"**。

## 怎么用这个项目

1. 先跑一遍 `bash run_all.sh`，看 62 个 gate 全绿是什么样；
2. 打开 `docs/answers/01-....md`，**先自己填空格**（数字都在你自己终端里，不要抄目录里的参考表）；
3. 填完再看文末的"参考答案"，对不上就回去改代码参数、看数字为什么变；
4. 每一节末尾的"面试能用的说法"，是把这个 lab 压缩成 30 秒能讲完的一句话。

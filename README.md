# ConvexRAG

在数据集提供的固定候选池内，冻结 BM25 与 BGE，学习单纯形约束下的检索融合权重。主实验使用 2WikiMultiHopQA。代码也可以读取 MuSiQue-Ans v1.0 的官方发布文件。

## 环境和数据

使用 Python 3.10 或 3.11。按机器配置选择 PyTorch CPU 或 CUDA wheel，再从官方 PyPI 安装其余依赖。通过环境变量 `PYTHON` 指定运行解释器，通过 `PREP_PYTHON` 指定包含 PyArrow 的预处理解释器，默认为同一环境。

```bash
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
    -u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL -u PIP_PROXY PIP_CONFIG_FILE=/dev/null \
    python -m pip install --index-url https://pypi.org/simple -r requirements.txt
bash scripts/fetch_assets.sh
```

下载脚本默认直连 Hugging Face 的作者发布仓库，固定 2Wiki Parquet 和 BGE 的修订版，并核对官方公布的两个数据文件及模型权重 SHA256。官方端点无法直连时，可用 `bash scripts/fetch_assets.sh https://hf-mirror.com` 直连镜像。官方 2Wiki ZIP 也可由预处理模块读取，ZIP 中需要有唯一的 `train.json` 和 `dev.json`。使用 ZIP 时，以 `DATASET_SOURCE`、`DATASET_URL` 和 `DATASET_VERSION` 记录实际来源。MuSiQue-Ans 可将官方 ZIP 置于 `inputs/musique_v1.0.zip`，或通过 `DATASET_SOURCE` 指向 ZIP 或解压目录。下载完成后的实验流程离线运行。

- 2WikiMultiHopQA 论文及数据说明。[论文](https://aclanthology.org/2020.coling-main.580/) · [官方仓库](https://github.com/Alab-NII/2wikimultihop) · [Parquet 版本的校验值](https://huggingface.co/datasets/xanhho/2WikiMultihopQA/commit/6ef4eb1bc94ca4a768bb86809fafe777ad795995)
- BGE-base-en-v1.5 的用法与权重校验值。[模型卡](https://huggingface.co/BAAI/bge-base-en-v1.5) · [权重文件](https://huggingface.co/BAAI/bge-base-en-v1.5/blob/main/model.safetensors)
- MuSiQue-Ans 论文和 v1.0 数据下载入口。[论文](https://aclanthology.org/2022.tacl-1.31/) · [官方仓库](https://github.com/stonybrooknlp/musique)

## 运行

```bash
python -m unittest discover -s tests -v
bash scripts/run_experiment.sh 2wiki
# 有 MuSiQue-Ans v1.0 数据时，可单独运行
bash scripts/run_experiment.sh musique
```

脚本先生成固定划分，然后在训练集的前 100 题上记录 CPU/GPU、评分速度、峰值内存和数值求解诊断。完整评分复用这 100 题的缓存，并按每 100 题写入可续跑的得分块。默认优先使用可用 CUDA，`DEVICE=cpu` 选择 CPU，`THREADS` 与 `BATCH_SIZE` 可指定资源用量。若需改变已开始的评分配置，用 `RUN_DIR` 指定新的运行目录。评估只在验证集选择融合网格权重和正则系数，然后使用锁定配置对留出集做一次比较。

## 运行产物

| 文件 | 内容 |
|---|---|
| `manifest.json` | 来源版本与校验值、原始数据核验统计、固定种子、完整划分 ID |
| `pilot.json`、`pilot_diagnostics.json` | 100 题试跑的计时、资源与 PGD/二分/CVXPY/网格对照 |
| `scores.npz` | 候选偏移、候选 ID、问题 ID、标签、两路原始及归一化分数 |
| `results/locked_settings.json` | 验证集选出的配置、依赖版本、得分与划分校验值 |
| `results/holdout_metrics.csv`、`holdout_by_evidence_count.csv`、`holdout_by_question_type.csv` | 留出集各方法的指标、按证据数分组与按 2Wiki 题型分组结果 |
| `results/paired_bootstrap.csv`、`holdout_per_question.csv` | 逐题结果与 2,000 次配对 bootstrap 的 95% 区间 |
| `results/solver_comparison.csv`、`interior_solver_comparison.csv`、`solver_details.json` | 边界解（$\lambda=10^{-4}$）与内点解（$\lambda=0.1$）的数值解、耗时、误差、KKT 残差及 CVXPY 状态 |
| `results/hardest_evidence.json`、`hardest_evidence_sweep.csv` | 最难证据凸代理（E6 / $F_{\mathrm{hard}}$）验证集扫参、临界阈值及 CVXPY epigraph 核验 |
| `results/simplex4_*.csv`、`simplex4_summary.json` | 四路通道（$m=4$）真单纯形 PGD、回溯 PGD 与 4D CVXPY 对照及留出集评估 |
| `results/normalization_ablation.csv`、`split_stability_5fold.csv`、`split_stability_summary.json` | 得分归一化条件数消融（Min–Max / Z-Score / Raw）与 5 折交叉验证划分稳定性 |
| `results/sensitivity.csv`、`lambda_sweep_fine.csv`、`surrogate_landscape.csv`、`convergence.csv`、`interior_convergence.csv` | 训练规模、初始化、正则相变、代理目标曲线与收敛源数据 |
| `results/rank_cases.json`、`results/figures/` | 可核对的证据排序案例及 4 组矢量/位图图表（`convergence`、`sensitivity`、`surrogate_and_types`、`extensions_ablation`） |

输出位于 `runs/<dataset>/`。候选池中证据数量的分组按段落计数。报告中的留出集来自官方开发集。

## 用缓存复算结果

交付包附带 2Wiki 的固定划分和分数缓存。用 `bash scripts/fetch_assets.sh https://huggingface.co data` 可只下载数据。以下命令重建选中候选集合并将复算结果写入独立目录，无需下载或运行 BGE。输入得分及划分需通过一致性检查。

```bash
python -m convexrag.data --dataset 2wiki --source inputs/2wiki-parquet \
    --source-url https://huggingface.co/datasets/xanhho/2WikiMultihopQA \
    --source-version 612bc5039a457880d9e7d84c3b0a4cf154b70e4f --out runs/2wiki
python -m convexrag.evaluate --selection runs/2wiki --scores runs/2wiki/scores.npz \
    --out runs/2wiki/replay
python -m convexrag.figures runs/2wiki/replay
```

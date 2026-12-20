# 基于约束凸优化的多跳 RAG 混合检索权重学习

**Convex Optimization for Learning Hybrid Retrieval Weights in Multi-hop Retrieval-Augmented Generation**

**姓名**：冯甘雨　　**学号**：2634082　　**课程**：凸优化理论期末报告  
**开源仓库**：https://github.com/Gump111458785/ConvexRAG

## 摘要

多跳检索增强生成（RAG）要把同一问题的多段关联证据同时排进有限的上下文窗口。本文冻结 BM25 与 Dense 两路检索器，把融合权重学习写成概率单纯形约束下的正则化 pairwise logistic 优化问题，并进一步构建面向每题最难支持证据的非光滑凸代理目标 $F_{\mathrm{hard}}$。通过 Hessian 正定下界与单纯形紧性，证明原目标满足 $\lambda$-强凸性并存在唯一全局最优解；由 Slater 条件得到强对偶和 KKT 充要条件，进而导出边界解转向内点解的闭式正则阈值 $\lambda_{\mathrm{crit}}$。求解端实现了标量投影梯度下降（PGD）、Armijo 回溯线搜索 PGD、一般 $m$ 维排序式单纯形投影 PGD [6]、一维导数与次微分二分法，以及 CVXPY/CLARABEL 锥规划核验。

在 2WikiMultiHopQA [1] 固定候选池的 1,000 道训练题上，验证集选定的 $\lambda=10^{-4}$ 低于临界阈值 $\lambda_{\mathrm{crit}}=0.0283$，各求解器一致收束到边界解 $\alpha^*=0$（100 题子集与 CVXPY 吻合）；当 $\lambda=0.1$ 跨过阈值进入内点区，五类求解器同样收敛至同一解 $\alpha^*\approx 0.3061$，步数差异与理论收缩因子吻合。500 道独立留出题上，Convex-PGD 的完整证据覆盖率（**AllEvidence@6**）为 **77.00%**，比等权融合高 **3.80 个百分点**（配对 bootstrap 95% CI：`[0.40, 7.20]`），与 Dense-only 相同，相对验证集网格高 0.40 个百分点（95% CI：`[-1.40, 2.20]`）。按题型拆解发现，Dense 在需要桥接推理的 `bridge_comparison`（四段证据）和 `compositional` 题上大幅领先 BM25，这是全局权重倾向语义通道的直接原因。最难证据代理 Convex-hard 在验证集自动锁定 $\lambda=0.1$ 的内点解 $\alpha^*=0.2043$，留出集 AllEvidence@6 达到 **77.60%**（较等权融合高 4.40 个百分点，95% CI：`[1.60, 7.20]`），且 Recall@1 与 MRR 相对 Convex-PGD 分别提升 0.60 与 0.78 个百分点（95% CI 均不含零），但 5 折交叉验证显示其主指标相对 Convex-PGD 的平均优势较温和（77.16% ± 0.26% 对 77.00% ± 0.00%）。扩展至四路通道（$m=4$）的真单纯形实验表明，排序式单纯形投影 PGD 能自动将冗余通道置零并保留 6.12% 的标题匹配权重，较四路等权融合提升 7.60 个百分点；加入回溯线搜索后迭代数减少 4 至 8 倍。归一化消融进一步证实，不做题内归一化会使 Lipschitz 上界膨胀 117.5 倍，并将留出集 AllEvidence@6 拉低 12.00 个百分点。

**关键词**：凸优化；投影梯度下降；KKT 条件；多跳问答；混合检索；完整证据覆盖

---

## 1. 绪论与研究问题

检索增强生成依赖外部检索结果支撑大语言模型作答。多跳问答往往要求把多段彼此关联的证据同时排入前 $k$ 位，缺任何一段都会导致推理链断裂。词法检索（BM25）对显式实体名敏感，稠密语义检索（Dense Retriever）擅长捕捉跨句语义与隐式实体关系。人工设定固定等权往往顾此失彼，也难以适应不同检索器组合之间的强度差距。

本文在冻结检索器参数、固定每题候选文档池的设定下，用带线性约束的凸优化学习融合权重，重点回答四个问题：

- **RQ1（理论性质）**：冻结得分后的权重学习在什么条件下构成强凸问题？如何给出最优解唯一性、KKT 条件以及边界解向内点解转变的解析判据？
- **RQ2（算法与数值核验）**：标量 PGD、Armijo 回溯 PGD 与一般 $m$ 维单纯形投影 PGD，在两路边界解、两路内点解以及四路真单纯形问题上，能否稳定收敛至二分法或 CVXPY 锥规划参考解？
- **RQ3（检索实效与稳健性）**：凸优化权重在独立留出集上能否提升多跳完整证据覆盖？得分归一化与数据划分变化会如何影响条件数、最优权重及检索结果？
- **RQ4（多跳代理扩展）**：把逐对平均损失换成面向每题最难支持证据的非光滑凸代理 $F_{\mathrm{hard}}$，能否在保持强凸性的同时改善完整覆盖与头部排序？

本文聚焦于凸优化建模、理论推导、算法实现与数值核验，不涉及大语言模型微调或全语料开放域索引构建。

---

## 2. 多跳混合检索问题形式化

记问题为 $q$，其固定候选段落集合为 $C_q$，第 $i$ 路冻结检索器的原始得分为 $s_i(q,d)$（主实验 $m=2$，对应 BM25 与 Dense；扩展实验 $m=4$）。词法得分与余弦相似度量纲差异悬殊，因此在同一问题候选池 $C_q$ 内对每路得分分别做 min–max 归一化：

$$
\tilde{s}_i(q,d)=\frac{s_i(q,d)-\min_{d'\in C_q}s_i(q,d')}{\max_{d'\in C_q}s_i(q,d')-\min_{d'\in C_q}s_i(q,d')}.
$$

若某路得分极差小于 $10^{-8}$，则将该路归一化向量整体置零。这一步只用到候选池内的冻结得分，既不接触金证据标签，也不依赖待优化权重 $\boldsymbol w$，不会改变目标函数关于 $\boldsymbol w$ 的凸性。

融合打分取概率单纯形 $\Delta_m$ 上的线性加权：

$$
f_{\boldsymbol w}(q,d)=\boldsymbol w^\top\tilde{\boldsymbol s}(q,d),\qquad
\Delta_m=\{\boldsymbol w\in\mathbb R^m:\boldsymbol w\ge\boldsymbol 0,\;\boldsymbol 1^\top\boldsymbol w=1\}.
$$

两路融合时记 $\boldsymbol w=(\alpha,1-\alpha)^\top$，其中 $\alpha\in[0,1]$ 为 BM25 权重，$1-\alpha$ 为 Dense 权重。

---

## 3. 凸优化模型与理论性质

### 3.1 问题均衡的 Pairwise Logistic 目标

设 $Q$ 是同时包含支持段落集合 $P_q$ 与非支持段落集合 $N_q=C_q\setminus P_q$ 的训练问题集。对每个正负段落对 $j=(q,d^+,d^-)$，定义得分差 $\boldsymbol x_j=\tilde{\boldsymbol s}(q,d^+)-\tilde{\boldsymbol s}(q,d^-)$ 以及问题均衡权重 $\rho_j=(|Q|\,|P_q|\,|N_q|)^{-1}$，满足 $\rho_j>0$ 且 $\sum_j\rho_j=1$。先在题内取均值再对题取均值，可防止证据较多或候选较多的题目在梯度里占据过高比重。优化问题写为：

$$
\min_{\boldsymbol w\in\Delta_m}\quad F(\boldsymbol w)=\sum_j\rho_j\log\!\left(1+e^{-\boldsymbol w^\top\boldsymbol x_j}\right)+\frac{\lambda}{2}\|\boldsymbol w\|_2^2,\qquad \lambda>0.
$$

在单纯形 $\Delta_m$ 上，$\|\boldsymbol w\|_2^2 = \|\boldsymbol w-\tfrac{1}{m}\boldsymbol 1\|_2^2+\tfrac{1}{m}$，所以二次正则项在几何上把权重拉向均匀分布 $\tfrac{1}{m}\boldsymbol 1$。

### 3.2 强凸性与最优解唯一性

记 $t_j=\boldsymbol w^\top\boldsymbol x_j$，$\sigma(t)=(1+e^{-t})^{-1}$。利用 $\tfrac{\mathrm d}{\mathrm dt}\log(1+e^{-t})=-\sigma(-t)$ 与 $\tfrac{\mathrm d^2}{\mathrm dt^2}\log(1+e^{-t})=\sigma(t)\sigma(-t)$，求导可得梯度和 Hessian：

$$
\nabla F(\boldsymbol w)=-\sum_j\rho_j\sigma(-t_j)\boldsymbol x_j+\lambda\boldsymbol w,
\qquad
\nabla^2 F(\boldsymbol w)=\sum_j\rho_j\sigma(t_j)\sigma(-t_j)\boldsymbol x_j\boldsymbol x_j^\top+\lambda I.
$$

对任意非零向量 $\boldsymbol u\in\mathbb R^m$，求和中的每一项都等于非负标量乘以 $(\boldsymbol u^\top\boldsymbol x_j)^2$，故

$$
\boldsymbol u^\top\nabla^2 F(\boldsymbol w)\boldsymbol u=\sum_j\rho_j\sigma(t_j)\sigma(-t_j)(\boldsymbol u^\top\boldsymbol x_j)^2+\lambda\|\boldsymbol u\|_2^2\ge\lambda\|\boldsymbol u\|_2^2.
$$

于是 $\nabla^2 F(\boldsymbol w)\succeq\lambda I\succ 0$，$F$ 在 $\mathbb R^m$ 上是 $\lambda$-强凸函数 [2]。单纯形 $\Delta_m$ 由线性等式与不等式界定，是非空、闭、有界的紧凸集。连续函数在紧集上必达最小值；如果存在两个不同最优点 $\boldsymbol w_1\neq\boldsymbol w_2$，强凸性会导致中点目标值严格小于共同最优值，产生矛盾，因此全局最优解存在且唯一。这一结论针对的是冻结得分后的权重学习，不涵盖编码器的联合训练。

### 3.3 KKT 条件、强对偶与闭式相变阈值

把非负约束写作 $-\boldsymbol w\le\boldsymbol 0$，引入等式乘子 $\nu\in\mathbb R$ 与不等式乘子 $\boldsymbol\mu\in\mathbb R_+^m$，拉格朗日函数为：

$$
\mathcal L(\boldsymbol w,\nu,\boldsymbol\mu)=F(\boldsymbol w)+\nu(\boldsymbol 1^\top\boldsymbol w-1)-\boldsymbol\mu^\top\boldsymbol w.
$$

均匀权重 $\tilde{\boldsymbol w}=\tfrac{1}{m}\boldsymbol 1$ 满足 $\boldsymbol 1^\top\tilde{\boldsymbol w}=1$ 且严格满足 $-\tilde{\boldsymbol w}<\boldsymbol 0$，Slater 条件成立，因此强对偶成立 [2]。$\boldsymbol w^*\in\Delta_m$ 为全局最优解当且仅当存在 $(\nu^*,\boldsymbol\mu^*)$ 满足 KKT 条件：

$$
\boldsymbol w^*\ge\boldsymbol 0,\quad \boldsymbol 1^\top\boldsymbol w^*=1,\quad \boldsymbol\mu^*\ge\boldsymbol 0,\quad
\nabla F(\boldsymbol w^*)+\nu^*\boldsymbol 1-\boldsymbol\mu^*=\boldsymbol 0,\quad \mu_i^* w_i^*=0\;(1\le i\le m).
$$

在两路情形 $g(\alpha)=F(\alpha,1-\alpha)$ 下，记 $a_j=x_{j,\mathrm{BM25}}-x_{j,\mathrm{Dense}}$、$b_j=x_{j,\mathrm{Dense}}$，一阶导数为

$$
g'(\alpha)=-\sum_j\rho_j a_j\sigma(-(b_j+a_j\alpha))+\lambda(2\alpha-1).
$$

由驻点条件和互补松弛，$\alpha^*=0$（即 $\boldsymbol w^*=(0,1)^\top$）是唯一最优解当且仅当 $g'(0)\ge 0$，化简后得到边界解转向内点解的闭式临界阈值：

$$
\lambda \le \lambda_{\mathrm{crit}} := -\sum_j \rho_j a_j \sigma(-b_j).
$$

边界解处的对偶乘子也有直观的灵敏度解释：$\nu^*=-\partial_2 F(0,1)$，$\mu_2^*=0$，而激活约束 $w_1\ge 0$ 的乘子恰好等于 $\mu_1^*=\partial_1 F(0,1)-\partial_2 F(0,1)=g'(0)=\lambda_{\mathrm{crit}}-\lambda\ge 0$。它衡量的是在纯 Dense 端点强行提高单位 BM25 权重所付出的边际训练损失代价。

### 3.4 最难证据凸代理目标（RQ4）

逐对平均损失 $F(\boldsymbol w)$ 容易被题内较易命中的那条证据拉低，从而掩盖最难桥接证据的排序短板。为了直接面向完整证据覆盖，构造问题级最难正样本目标：

$$
F_{\mathrm{hard}}(\boldsymbol w)=\frac{1}{|Q|}\sum_{q\in Q}\max_{d^+\in P_q}\left[\frac{1}{|N_q|}\sum_{d^-\in N_q}\log\!\left(1+e^{-\boldsymbol w^\top\boldsymbol x_{q,+,-}}\right)\right]+\frac{\lambda}{2}\|\boldsymbol w\|_2^2.
$$

对单条正样本 $d^+\in P_q$，其对负样本的平均 logistic 损失是凸函数；有限个凸函数的逐点最大值仍为凸函数，对所有问题求均值并加上 $\tfrac{\lambda}{2}\|\boldsymbol w\|_2^2$ 后，$F_{\mathrm{hard}}$ 仍是 $\lambda$-强凸函数，在 $\Delta_m$ 上同样存在唯一全局解。引入辅助变量 $\boldsymbol t\in\mathbb R^{|Q|}$，可以把非光滑的最大值改写为等价的 epigraph 锥规划：

$$
\min_{\boldsymbol w\in\Delta_m,\;\boldsymbol t\in\mathbb R^{|Q|}}\quad \frac{1}{|Q|}\sum_{q\in Q} t_q+\frac{\lambda}{2}\|\boldsymbol w\|_2^2
\quad\text{s.t.}\quad
\frac{1}{|N_q|}\sum_{d^-\in N_q}\log\!\left(1+e^{-\boldsymbol w^\top\boldsymbol x_{q,+,-}}\right)\le t_q,\;\forall q\in Q,\;\forall d^+\in P_q.
$$

---

## 4. 求解算法与收敛性分析

### 4.1 标量参数化 PGD 与线性收敛界

在两路一维参数化 $g(\alpha)=F(\alpha,1-\alpha)$ 中，因为 $\sup_{t\in\mathbb R}\sigma(t)\sigma(-t)=\tfrac{1}{4}$，二阶导数夹在两个显式常数之间：

$$
2\lambda \le g''(\alpha)=\sum_j\rho_j a_j^2\sigma(t_j)\sigma(-t_j)+2\lambda \le 2\lambda+\frac{1}{4}\sum_j\rho_j a_j^2=:\bar L.
$$

取固定步长 $\eta=1/\bar L$，PGD 更新为 $\alpha_{t+1}=T(\alpha_t)=\mathrm{clip}_{[0,1]}(\alpha_t-g'(\alpha_t)/\bar L)$。最优解 $\alpha^*$ 对应唯一不动点 $T(\alpha^*)=\alpha^*$。令 $\phi(\alpha)=\alpha-g'(\alpha)/\bar L$，其导数落于 $[0,\,1-2\lambda/\bar L]$，结合均值定理与区间投影的非扩张性，迭代满足全局线性收缩：

$$
|\alpha_{t+1}-\alpha^*|\le\left(1-\frac{2\lambda}{\bar L}\right)|\alpha_t-\alpha^*|.
$$

令投影梯度映射 $G(\alpha)=\bar L(\alpha-T(\alpha))$，程序在 $|G(\alpha_t)|\le 10^{-6}$ 或满 10,000 步时停止。记 $d=T(\alpha)-\alpha$，由投影最优性 $g'(\alpha)d\le -\bar Ld^2$ 与 $\bar L$-光滑上界还可推出每步严格下降 $g(T(\alpha))\le g(\alpha)-\tfrac{\bar L}{2}d^2$。

### 4.2 Armijo 回溯线搜索与一般 $m$ 维单纯形投影 PGD

全局上界 $\bar L$ 在多通道或大方差特征下偏保守。为此，本文同时实现了 Armijo 回溯线搜索：每步从较激进的 $\eta_0=4/\bar L$（向量空间为 $4/L_{\mathrm{vec}}$）试探，按 $\beta=0.5$ 折半直至满足二次下降条件 $F(\boldsymbol w^+)\le F(\boldsymbol w)+\nabla F(\boldsymbol w)^\top(\boldsymbol w^+-\boldsymbol w)+\tfrac{1}{2\eta}\|\boldsymbol w^+-\boldsymbol w\|_2^2$。停止条件仍统一采用规范梯度映射 $\le 10^{-6}$，以保证精度可比。

面向一般 $m$ 路检索融合，本文在 $\mathbb R^m$ 上实现基于排序的精确欧氏单纯形投影 $\Pi_{\Delta_m}$ [6]：将向量 $\boldsymbol v$ 降序排列为 $\boldsymbol u$，找到最大索引 $\rho=\max\{j:u_j-\tfrac{1}{j}(\sum_{r=1}^j u_r-1)>0\}$，取阈值 $\theta=\tfrac{1}{\rho}(\sum_{r=1}^\rho u_r-1)$，输出 $w_i=\max(v_i-\theta,0)$。单步投影复杂度为 $O(m\log m)$，向量空间梯度 Lipschitz 上界取 $L_{\mathrm{vec}}=\lambda+\tfrac{1}{4}\sum_j\rho_j\|\boldsymbol x_j\|_2^2$。

### 4.3 参考求解器与计算复杂度

两路平滑问题的参考解由一维导数二分法给出：先验算端点 $g'(0)\ge 0$ 与 $g'(1)\le 0$，内点则利用 $g'$ 严格递增在 $10^{-12}$ 区间精度内求根。非光滑问题 $F_{\mathrm{hard}}$ 依据 Danskin 定理计算左右次导数 $[g_{\mathrm{hard},-}'(\alpha),\,g_{\mathrm{hard},+}'(\alpha)]$，同样用次微分二分求到 $10^{-12}$ 精度。通用凸优化核验使用 CVXPY 调用 CLARABEL（绝对间隙、相对间隙与可行性容差均设为 $10^{-10}$），在 100 题训练子集上分别核验二维原问题、四维单纯形问题及 $F_{\mathrm{hard}}$ 的 epigraph 形式。

设总正负段落对数为 $M=\sum_{q\in Q}|P_q||N_q|$，单步全批梯度与损失求值复杂度为 $O(Mm)$，编码与优化解耦后，整个优化阶段在 CPU 上毫秒级完成。

---

## 5. 实验设置与评价协议

### 5.1 数据集与固定划分

主实验采用 2WikiMultiHopQA [1] 官方 Parquet 版本（修订版 `612bc5039a457880d9e7d84c3b0a4cf154b70e4f`），官方训练集 167,454 题，开发集 12,576 题。预处理阶段核验每条支持事实的标题解析唯一性与句索引合法性，同一段落内的多条支持句合并去重（原始训练与开发集分别有 9,583 与 463 题含重复非金标候选标题，全部金证据标题均可唯一解析）。固定随机种子 `20261218`，从官方训练集抽取 1,000 题训练、300 题验证，从官方开发集抽取 500 题作为独立留出集（非官方盲测集）。每题含 10 个固定候选段落；500 道留出题包含 396 道两证据题（`compositional` 215 题、`comparison` 124 题、`inference` 57 题）和 104 道四证据题（全部为 `bridge_comparison`）。训练前 100 题用于试跑与 CVXPY 核验。

### 5.2 冻结检索器、对比基线与选参纪律

两路主实验冻结以下得分通道：
- **BM25**：以原始问题文本为查询、候选标题拼接正文为文档，采用 Unicode 字母数字分词、casefold、查询词去重与题内局部 IDF，$k_1=1.2$，$b=0.75$。
- **Dense**：冻结 `BAAI/bge-base-en-v1.5` [4]（修订版 `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`），最大长度 256 token，查询端添加模型指定英文检索前缀，段落端不加前缀，取 CLS 向量做 $L_2$ 归一化并计算余弦相似度。三个划分内均未出现极差低于 $10^{-8}$ 的退化得分。

基线涵盖 BM25-only（$\alpha=1$）、Dense-only（$\alpha=0$）、等权融合（$\alpha=0.5$）、常数 $k_0=60$ 的 RRF [3] 以及步长 0.01 的验证集网格。验证集网格与凸方法正则系数 $\lambda\in\{10^{-4},10^{-3},10^{-2},10^{-1}\}$ 均只在 300 题验证集上按 AllEvidence@6、Recall@6、更接近 0.5（或更小 $\lambda$）的顺序锁定，留出集仅在锁参后评估一次。同分排序按不含金标的固定顺序打破。

### 5.3 评价指标与统计检验

设金证据段落集为 $G_q$，前 $k$ 个候选为 $R_q^k$。主指标为完整证据覆盖率 $\mathrm{AllEvidence@6}=\tfrac{1}{N}\sum_q\mathbf 1[G_q\subseteq R_q^k]$，辅助指标包括 $\mathrm{Recall@k}=\tfrac{1}{N}\sum_q|G_q\cap R_q^k|/|G_q|$（$k\in\{1,3,6\}$）、MRR、二元相关性 nDCG@6，以及仅针对 396 道两证据样本的 $\mathrm{HOP2\_RECALL@6}$。统计检验采用 2,000 次按问题配对 bootstrap，报告方法间百分点差值及 95% 百分位置信区间。

---

## 6. 实验结果与深入分析

### 6.1 留出集主实验（E1）与最难证据代理（E6）

表 1 汇总 500 道留出题的检索表现（除权重外均乘以 100）。

| 方法 | BM25 权重 $\alpha$ | **AllEvidence@6** | Recall@6 | Recall@1 | Recall@3 | MRR | nDCG@6 | HOP2_RECALL@6 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| BM25-only | 1.0000 | 63.80 | 83.80 | 39.10 | 68.75 | 92.88 | 79.82 | 74.24 |
| RRF ($k_0=60$) | — | 71.60 | 88.25 | 42.35 | 75.05 | 97.43 | 85.98 | 82.58 |
| 等权融合 | 0.5000 | 73.20 | 88.85 | 42.90 | 75.85 | 97.93 | 86.75 | 83.33 |
| 验证集网格 | 0.1500 | 76.60 | 90.30 | **43.20** | 77.35 | 98.31 | 88.22 | 84.85 |
| Dense-only | 0.0000 | 77.00 | 90.55 | 42.60 | 77.20 | 97.55 | 88.04 | 84.85 |
| Convex-PGD | 0.0000 | 77.00 | 90.55 | 42.60 | 77.20 | 97.55 | 88.04 | 84.85 |
| Convex-bisection | 0.0000 | 77.00 | 90.55 | 42.60 | 77.20 | 97.55 | 88.04 | 84.85 |
| Convex-hard（E6） | 0.2043 | **77.60** | **90.70** | **43.20** | **77.55** | **98.33** | **88.41** | **85.86** |

500 题中，等权融合、验证集网格、Convex-PGD 与 Convex-hard 完整覆盖的题数依次为 366、383、385 与 388 题。相对等权融合，Convex-PGD 在 48 题上由未覆盖转为完整覆盖、在 29 题上回退；Convex-hard 则有 37 题改善、15 题回退。表 2 列出关键配对 bootstrap 比较（完整区间见附带实验结果）。

| 方法对比 | 指标 | 差值（百分点） | 95% CI（百分点） |
|:--|:--|--:|:--|
| Convex-PGD vs. 等权融合 | AllEvidence@6 | +3.80 | `[+0.40, +7.20]` |
| Convex-PGD vs. 等权融合 | Recall@6 | +1.70 | `[+0.20, +3.20]` |
| Convex-PGD vs. 验证集网格 | AllEvidence@6 | +0.40 | `[-1.40, +2.20]` |
| Convex-PGD vs. 验证集网格 | Recall@1 / MRR | -0.60 / -0.76 | `[-1.10, -0.20]` / `[-1.36, -0.28]` |
| Convex-hard vs. 等权融合 | AllEvidence@6 | +4.40 | `[+1.60, +7.20]` |
| Convex-hard vs. 等权融合 | Recall@6 / nDCG@6 | +1.85 / +1.66 | `[+0.65, +3.15]` / `[+0.88, +2.45]` |
| Convex-hard vs. 验证集网格 | AllEvidence@6 | +1.00 | `[+0.00, +2.00]` |
| Convex-hard vs. Convex-PGD | AllEvidence@6 | +0.60 | `[-1.40, +2.60]` |
| Convex-hard vs. Convex-PGD | Recall@1 / MRR | +0.60 / +0.78 | `[+0.10, +1.15]` / `[+0.22, +1.43]` |

主方法 Convex-PGD 在 AllEvidence@6 与 Recall@6 上均显著高于等权融合，并与 Dense-only 取得相同结果。验证集网格在验证集上达到 84.00%（高于纯 Dense 的 82.67%），但在留出集上主指标略低于 Convex-PGD 且置信区间跨零，仅在 Recall@1 与 MRR 等头部指标上占优。

在 E6 扩展中，$F_{\mathrm{hard}}$ 的边界临界阈值为 $\lambda_{\mathrm{crit,hard}}=0.0377$，高于逐对平均损失的 0.0283，说明最难桥接证据对语义通道的依赖更强。验证集扫参中，$\lambda\in\{10^{-4},10^{-3},10^{-2}\}$ 均停在 $\alpha^*=0$（验证集 82.67%），而 $\lambda=0.1$ 跨过阈值后得到内点解 $\alpha^*=0.2043$，验证集 AllEvidence@6 升至 83.00%（Recall@6 为 93.75%），因而被锁参规则自动选中。留出集上，Convex-hard 在全部 7 项指标上均拿到最高点估计，较 Convex-PGD 显著改善头部指标 Recall@1（+0.60 pp）与 MRR（+0.78 pp），不过主指标 AllEvidence@6 的 +0.60 pp 差值仍处于抽样波动范围内。

### 6.2 代理目标差异与题型拆解

图 1 对照了平滑凸代理目标与离散验证指标的形态差异，并按 2Wiki 题型拆解留出集覆盖率。

![图1 平滑凸代理与离散验证指标的对比及留出集分题型覆盖率](runs/2wiki/results/figures/surrogate_and_types.png)

如图 1(a) 所示，固定候选池内每段文本的融合得分都是 $\alpha$ 的仿射函数，排序只在两条得分直线相交时跳变，因此验证集 AllEvidence@6 呈分段常值阶梯，在 $\alpha\approx 0.15\text{–}0.21$ 出现窄平台；而 $\lambda=10^{-4}$ 下的逐对平均损失 $g(\alpha)$ 全程单调递增，在 $\alpha=0$ 处达到全局最小。

表 3 与图 1(b) 给出留出集分题型的 AllEvidence@6（%），直接揭示了权重偏向 Dense 的原因：

| 问题类型 | 题数 | 金证据数 | BM25-only | 等权融合 | 验证集网格 | Convex-PGD | Convex-hard |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `bridge_comparison` | 104 | 4 | 24.04 | 34.62 | 45.19 | **47.12** | 46.15 |
| `compositional` | 215 | 2 | 60.00 | 75.81 | 78.14 | 79.07 | **79.53** |
| `inference` | 57 | 2 | 75.44 | 77.19 | 80.70 | 77.19 | **82.46** |
| `comparison` | 124 | 2 | 98.39 | **99.19** | 98.39 | 98.39 | 98.39 |

`comparison` 题在题干中直接点出了两个比较对象，词法与语义检索几乎同时饱和（98% 以上）。相反，四证据 `bridge_comparison` 与两跳 `compositional` 题依赖未在题干中出现的桥接实体，BM25 覆盖率跌至 24.04% 与 60.00%，等权融合因此被弱势通道拖累，在四证据题上落后 Convex-PGD 达 12.50 个百分点。而在 `inference` 题上保留约 0.15–0.20 的词法权重可带来 +3.51 至 +5.26 个百分点的覆盖收益。逐题统计表明，BM25-only 在 38 道 Dense-only 未找全的题目上实现了完整覆盖（反向为 104 题），局部互补性与全局单通道优势并存。

### 6.3 求解器对照与边界/内点收敛（E2–E3）

在锁定参数 $\lambda=10^{-4}$ 下，1,000 道训练题构成 17,632 个正负对，无跳过样本，$\bar L=0.03694698$，$g'(0)=0.02819742>0$，临界阈值 $\lambda_{\mathrm{crit}}=0.02829742$，对偶乘子为 $\nu^*=0.16210003$、$\boldsymbol\mu^*=(0.02819742,\,0)$。由于边界解使一维 PGD 仅需 1 步投影即达最优，本文额外在跨过阈值的内点工况 $\lambda=0.1$（$\alpha^*=0.30612627$）对比各求解器的多步收敛轨迹（表 4、图 2）。

| 工况与规模 | 求解器 | $\alpha$ | 训练目标 | 步数/点数 | 耗时（ms） | 与二分目标差 | KKT 最大残差 |
|:--|:--|--:|--:|--:|--:|--:|--:|
| $\lambda=10^{-4}$，$N=1000$ | PGD（固定步长） | 0.000000 | 0.485632091272 | 1 | 3.61 | 0 | 0 |
| $\lambda=10^{-4}$，$N=1000$ | PGD（回溯线搜索） | 0.000000 | 0.485632091272 | 1 | 5.88 | 0 | 0 |
| $\lambda=10^{-4}$，$N=1000$ | PGD（单纯形投影） | 0.000000 | 0.485632091272 | 6 | 22.28 | 0 | 0 |
| $\lambda=10^{-4}$，$N=1000$ | 一维导数二分 | 0.000000 | 0.485632091272 | 0 | 1.85 | 0 | 0 |
| $\lambda=10^{-4}$，$N=1000$ | 训练目标网格 | 0.000000 | 0.485632091272 | 101 | 87.15 | 0 | 0 |
| $\lambda=10^{-4}$，$N=100$ | CVXPY / CLARABEL | 0.000000 | 0.497818107982 | 20 | 193.41 | 0 | 0（原始 $9.13\times 10^{-11}$） |
| $\lambda=0.1$，$N=1000$ | PGD（固定步长） | 0.306126 | 0.524597410076 | 3 | 7.29 | $6.00\times 10^{-15}$ | $2.66\times 10^{-8}$ |
| $\lambda=0.1$，$N=1000$ | PGD（回溯线搜索） | 0.306126 | 0.524597410076 | 3 | 15.07 | $6.00\times 10^{-15}$ | $2.66\times 10^{-8}$ |
| $\lambda=0.1$，$N=1000$ | PGD（单纯形投影） | 0.306122 | 0.524597410078 | 22 | 68.87 | $1.81\times 10^{-12}$ | $4.61\times 10^{-7}$ |
| $\lambda=0.1$，$N=1000$ | 一维导数二分 | 0.306126 | 0.524597410076 | 40 | 73.71 | 0 | $1.93\times 10^{-14}$ |
| $\lambda=0.1$，$N=1000$ | 训练目标网格 | 0.310000 | 0.524599171598 | 101 | 86.89 | $1.76\times 10^{-6}$ | $4.55\times 10^{-4}$ |
| $\lambda=0.1$，$N=100$ | CVXPY / CLARABEL | 0.355877 | 0.532727760756 | 26 | 219.89 | 0 | $1.64\times 10^{-12}$ |

![图2 边界解与内点解工况下各求解器的迭代收敛与时间收敛曲线](runs/2wiki/results/figures/convergence.png)

内点工况（图 2b–c）与第 4.1 节的收敛界吻合：在 $\lambda=0.1$ 下，一维参数化对应的 $\bar L=0.2367$、强凸常数 $2\lambda=0.2$，理论线性收缩因子低至 $1-2\lambda/\bar L=0.1552$，固定步长 PGD 仅用 3 步（7.29 ms）就把目标差降到 $6.00\times 10^{-15}$，比 40 步二分法（73.71 ms）快约十倍。向量空间单纯形 PGD 采用更保守的 $L_{\mathrm{vec}}=0.2929$ 与强凸常数 $\lambda=0.1$（收缩因子约 0.659），在对数坐标下呈现笔直的线性下降并在 22 步达标。此外，100 题子集上 $F_{\mathrm{hard}}$ 的次微分二分与 CVXPY epigraph 锥规划（28 次迭代，1.56 s）求得的权重绝对差仅为 $2.67\times 10^{-11}$，目标差为 $4.13\times 10^{-14}$。

### 6.4 正则相变、训练规模与初始化敏感性（E4）

图 3 展示 36 组预设配置（训练规模 100/300/1,000 × 正则系数 $10^{-4}\text{–}10^{-1}$ × 初始值 0/0.5/1）与精细 $\lambda$ 扫描结果。

![图3 正则相变与验证表现、训练规模稳定性及初始化敏感性](runs/2wiki/results/figures/sensitivity.png)

理论临界值 $\lambda_{\mathrm{crit}}=0.0283$（图 3a 虚线）准确标定了相变位置：在 $\lambda\le\lambda_{\mathrm{crit}}$ 的整个区间内，$\alpha^*(\lambda)$ 恒为 0，验证集覆盖稳定在 82.67%；跨过阈值后，$\alpha^*(\lambda)$ 连续平滑地向 0.5 抬升。训练规模扫描（图 3b）表明，锁定 $\lambda=10^{-4}$ 时 100、300、1,000 题均给出精确边界解 $\alpha^*=0$；内点 $\lambda=0.1$ 下，$\alpha^*$ 随样本量从 0.3559（100 题）平缓收紧至 0.3274（300 题）与 0.3061（1,000 题）。所有 36 组配置均满足 $10^{-6}$ 停止阈值，不同初始化 $\alpha_0\in\{0,0.5,1\}$ 收敛到同一最优解（最大权重差 $<6\times 10^{-7}$），直接验证了强凸问题的全局唯一性。

### 6.5 多路真单纯形、归一化消融与 5 折稳定性扩展

为回应两路模型可用一维搜索替代、题内归一化必要性以及单次划分方差三个问题，本文基于冻结分数缓存补充了三项扩展实验（图 4）。

![图4 四路单纯形收敛、得分归一化条件数消融与 5 折交叉验证稳定性](runs/2wiki/results/figures/extensions_ablation.png)

#### 6.5.1 四路通道（$m=4$）的真单纯形优化

在原有 `BM25-full` 与 `Dense (BGE)` 之外，新增两路无需重编码的词法/结构通道：仅基于段落标题计算的 `BM25-title`，以及查询词元覆盖率 `Token-overlap`。在四维单纯形 $\Delta_4$ 上，一维二分与网格枚举不再适用，必须使用多维单纯形投影或锥规划求解。

| 求解器与工况（$m=4$） | $\lambda$ | 最优权重 $(w_{\text{full}},\,w_{\text{title}},\,w_{\text{ovlp}},\,w_{\text{dense}})$ | 步数 | 耗时（ms） | 与参考目标差 | KKT 残差 |
|:--|:--|:--|--:|--:|--:|--:|
| PGD（单纯形固定步长，$N=1000$） | $10^{-4}$ | `(0.0000, 0.0612, 0.0000, 0.9388)` | 257 | 788.78 | $1.61\times 10^{-12}$ | $6.85\times 10^{-7}$ |
| PGD（单纯形回溯，$N=1000$） | $10^{-4}$ | `(0.0000, 0.0612, 0.0000, 0.9388)` | 61 | 245.94 | 0 | $6.69\times 10^{-7}$ |
| PGD（单纯形固定步长，$N=1000$） | $0.1$ | `(0.1139, 0.3881, 0.0000, 0.4980)` | 39 | 119.85 | $3.37\times 10^{-12}$ | $5.54\times 10^{-7}$ |
| PGD（单纯形回溯，$N=1000$） | $0.1$ | `(0.1139, 0.3881, 0.0000, 0.4980)` | 5 | 23.66 | 0 | $1.48\times 10^{-7}$ |
| CVXPY 4D（$N=100$，$\lambda=10^{-4}$） | $10^{-4}$ | `(0.0000, 0.0641, 0.0000, 0.9359)` | 31 | 265.57 | 0（PGD 差 $2.69\times 10^{-11}$） | $1.21\times 10^{-12}$ |

结果呈现两点清晰特征。算法层面（图 4a），多通道耦合使固定步长单纯形 PGD 在 $\lambda=10^{-4}$ 下需要 257 步（788.8 ms），而 Armijo 回溯把迭代压到 61 步（245.9 ms，加速 3.2 倍），在 $\lambda=0.1$ 下从 39 步压到 5 步（加速 5.1 倍），且两者在 100 题子集上均与四维 CVXPY/CLARABEL 一致（目标差 $<3.3\times 10^{-11}$）。检索层面，锁定 $\lambda=10^{-4}$ 后，单纯形投影自动将 `BM25-full` 和 `Token-overlap` 精确置零，同时保留 6.12% 的 `BM25-title` 权重（因为标题匹配单路 MRR 达 99.23%、Recall@1 达 44.15%）。留出集上，Convex-Simplex-4D 的 AllEvidence@6 为 76.60%，较四路等权融合（69.00%）高出 **7.60 个百分点**（95% CI：`[3.80, 11.40]`），相对纯 Dense 显著提升了 Recall@1（+0.35 pp，95% CI：`[0.05, 0.75]`）与 MRR（+0.47 pp，95% CI：`[0.13, 0.93]`），而 AllEvidence@6 略低 0.40 pp（2 题，95% CI：`[-1.00, 0.00]`）。

#### 6.5.2 得分归一化与优化条件数消融

在完全相同的 `raw` 原始得分缓存上比较 Min–Max、Z-Score 与未归一化原始得分（表 6、图 4b）。

| 归一化方式 | 锁定 $\lambda$ | $\lambda_{\mathrm{crit}}$ | Lipschitz $\bar L$ | 锁定 $\alpha^*$ | PGD 步数（锁定 / $\lambda=0.1$） | 留出集等权 AE@6 | 留出集 PGD AE@6 | 留出集 PGD MRR |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Min–Max（默认） | $10^{-4}$ | 0.0283 | 0.0369 | 0.0000 | 1 / 3 | 73.20 | **77.00** | 97.55 |
| Z-Score | $0.1$ | 0.0157 | 0.5852 | 0.2025 | 9 / 9 | 73.40 | 76.80 | **98.33** |
| 未归一化原始分 | $10^{-4}$ | -1.1299 | 4.3425 | 0.5057 | 42 / 35 | 65.00 | 65.00 | 93.60 |

不做题内归一化时，BM25 原始分值比 BGE 余弦相似度高一个数量级，导致 Lipschitz 上界 $\bar L$ 膨胀 117.5 倍（从 0.0369 升至 4.3425），PGD 迭代增至 42 步，临界阈值变为负值（-1.13），且留出集 AllEvidence@6 骤降至 65.00%（下降 12.00 个百分点）。Z-Score 与 Min–Max 的留出集覆盖接近（76.80% 对 77.00%），但 Z-Score 的 $\bar L$ 仍大 15.8 倍，说明题内 Min–Max 归一化在优化条件数与检索精度上均表现稳健。

#### 6.5.3 5 折交叉验证划分稳定性

将官方训练集抽出的 1,300 题做 5 折交叉验证（每折 1,040 训练 / 260 验证），并把每折锁定的模型评估在 500 题官方开发留出集上（图 4c）：
- 临界阈值高度稳定：5 折均值 $\lambda_{\mathrm{crit}}=0.0280\pm 0.0017$，$\lambda_{\mathrm{crit,hard}}=0.0371\pm 0.0029$。
- **Convex-PGD** 在全部 5 折中均锁定 $\alpha^*=0$（零方差，留出集 AllEvidence@6 为 **77.00% ± 0.00%**；内点 $\lambda=0.1$ 时 $\alpha^*=0.3066\pm 0.0080$）。
- **验证集网格** 跨折波动较大，$\alpha_{\mathrm{grid}}^*$ 在 `[0.02, 0.16]` 之间跳动（均值 $0.096\pm 0.063$），虽然折内验证均值最高（82.77% ± 1.37%），留出集均值却偏低（**76.80% ± 0.24%**）。
- **Convex-hard** 在 3 折中选择 $\alpha^*=0$、在 2 折中选择 $\alpha^*\approx 0.20$，跨折留出集均值最高（**77.16% ± 0.26%**），同时也说明主划分上 +0.60 pp 的领先存在一定折间敏感性。

### 6.6 典型排序案例与算力实测

抽取两个留出集案例可看出全局权重的逐题取舍：在问题 `146c16520bdd11eba7f7acde48001122`（查询电影 *Barracuda* 导演及其就学经历）上，等权融合将两条证据排在第 1 和第 7 位，Convex-PGD 排在第 1 和第 5 位，完整覆盖由 0 变为 1；而在问题 `9e0009f60baf11ebab90acde48001122`（追踪 Mithridates II of Commagene 的外祖母）上，Convex-PGD 把首条证据推到第 1 位，但第二条落到第 7 位，等权融合排在第 3 和第 6 位反而找全证据。

全部计算在单台 Intel Xeon Gold 6133 CPU 服务器上离线完成（8 线程，batch size 16），软件栈为 Python 3.10.20、PyTorch 2.7.1、Transformers 4.43.3、NumPy 1.26.4、SciPy 1.15.3、CVXPY 1.6.5 与 CLARABEL 0.10.0（预处理使用 Python 3.11 与 PyArrow 26.0.1），数据和模型三份大文件均通过发布方 SHA256 校验。100 题试跑的 BM25 与 Dense 评分耗时分别为 0.07 s 与 29.44 s（峰值 RSS 1.48 GiB）；全部 1,800 题（18,000 候选段落）分别耗时 1.21 s 与 496.91 s（峰值 RSS 2.10 GiB）；主评估、四路单纯形、归一化消融与 5 折交叉验证总耗时约 70 秒。

---

## 7. 局限性与结论

**局限性**：实验范围限定在 2WikiMultiHopQA 的固定 10 候选段落池和本地轻量词法/BGE 编码器，未涉及全语料开放域召回上限与下游大语言模型生成问答的 EM/F1。500 道留出题取自官方开发集，配对 bootstrap 刻画的是该留出集内的逐题方差，未覆盖跨编码器或跨数据集波动。由于 MuSiQue-Ans [5] 官方发布端点在当前网络下直连超时且第三方镜像缺少可核对的官方校验值，本文未纳入未校验数据（代码已保留完整读取与评测接口）。另外，静态全局权重无法兼顾每道题的词法与语义偏好，在保持凸性的前提下按问题特征条件化学习权重是值得继续探索的方向。

**结论**：冻结检索得分后，概率单纯形上的正则化 pairwise logistic 与最难证据代理 $F_{\mathrm{hard}}$ 均为强凸优化问题，存在唯一全局解且满足强对偶。由 KKT 驻点条件导出的闭式临界阈值 $\lambda_{\mathrm{crit}}$ 准确解释了边界解与内点解的相变机理。标量 PGD、Armijo 回溯 PGD、一般 $m$ 维单纯形投影 PGD 与二分法、CVXPY 锥规划在两路边界、两路内点及四路真单纯形工况下均高度一致；在四路融合上，回溯线搜索把单纯形 PGD 迭代步数压缩 4 至 8 倍。2WikiMultiHopQA 留出集上，Convex-PGD（77.00%）显著优于等权融合（+3.80 pp）且 5 折划分零方差；Convex-hard（77.60%，5 折均值 77.16%）在提升头部排序的同时取得最高覆盖点估计；归一化消融则从条件数与准确率两方面验证了题内归一化的必要性。

---

## 8. 参考文献

1. Ho, X., Duong Nguyen, A.-K., Sugawara, S., & Aizawa, A. (2020). Constructing a Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps. *Proceedings of COLING 2020*, 6609–6625. https://aclanthology.org/2020.coling-main.580/
2. Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press. https://web.stanford.edu/~boyd/cvxbook/
3. Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *Proceedings of SIGIR 2009*, 758–759. https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf
4. Beijing Academy of Artificial Intelligence. (2023). *BGE-base-en-v1.5* Model Card. https://huggingface.co/BAAI/bge-base-en-v1.5
5. Trivedi, H., Balasubramanian, N., Khot, T., & Sabharwal, A. (2022). MuSiQue: Multihop Questions via Single-hop Question Composition. *Transactions of the Association for Computational Linguistics*, 10, 539–554. https://aclanthology.org/2022.tacl-1.31/
6. Duchi, J., Shalev-Shwartz, S., Singer, Y., & Chandra, T. (2008). Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions. *Proceedings of ICML 2008*, 272–279.

---

## 附录 A. 推导细节、伪代码与复现说明

### A.1 一维 PGD 线性收敛证明要点

令 $\phi(\alpha)=\alpha-g'(\alpha)/\bar L$。由 $2\lambda\le g''(\alpha)\le\bar L$ 可得 $0\le\phi'(\alpha)=1-g''(\alpha)/\bar L\le 1-2\lambda/\bar L$。结合区间投影的非扩张性 $|\mathrm{clip}_{[0,1]}(u)-\mathrm{clip}_{[0,1]}(v)|\le|u-v|$、不动点条件 $\alpha^*=\mathrm{clip}_{[0,1]}(\phi(\alpha^*))$ 与 Lagrange 中值定理，存在 $\xi$ 介于 $\alpha_t$ 与 $\alpha^*$ 之间，使得：

$$
|\alpha_{t+1}-\alpha^*|=|\mathrm{clip}_{[0,1]}(\phi(\alpha_t))-\mathrm{clip}_{[0,1]}(\phi(\alpha^*))|\le|\phi(\alpha_t)-\phi(\alpha^*)|=|\phi'(\xi)|\,|\alpha_t-\alpha^*|\le\left(1-\frac{2\lambda}{\bar L}\right)|\alpha_t-\alpha^*|.
$$

### A.2 标量 PGD 与单纯形投影伪代码

```text
算法 1：标量参数化投影梯度下降（PGD）
输入：训练文档对 {(a_j, b_j, rho_j)}，正则系数 lambda > 0，初始权重 alpha_0 in [0, 1]，容差 tol = 1e-6
计算 Lipschitz 上界 L_bar = 2*lambda + 0.25 * sum_j rho_j * a_j^2
for t = 0, 1, ..., 10000:
    g_grad = -sum_j rho_j * a_j * sigmoid(-(b_j + a_j * alpha_t)) + lambda * (2*alpha_t - 1)
    alpha_next = clip(alpha_t - g_grad / L_bar, 0, 1)
    if L_bar * |alpha_t - alpha_next| <= tol:
        return alpha_t
    alpha_t = alpha_next
return alpha_t
```

```text
算法 2：一般 m 维欧氏单纯形投影 Pi_{Delta_m}(v) [6]
输入：向量 v in R^m
1. 将 v 降序排列为 u_1 >= u_2 >= ... >= u_m
2. rho = max { j in {1..m} : u_j - (sum_{r=1}^j u_r - 1) / j > 0 }
3. theta = (sum_{r=1}^rho u_r - 1) / rho
4. 输出 w_i = max(v_i - theta, 0), i = 1..m
```

### A.3 复现命令与产物索引

按附带说明文档配置环境后，运行 `python -m unittest discover -s tests -v` 可验证 8 项核心单元测试（涵盖标签去重、BM25 归一化、有限差分梯度、强凸性、单纯形投影、回溯线搜索、临界阈值、最难证据 epigraph 与四维单纯形 CVXPY 一致性）；运行 `bash scripts/run_experiment.sh 2wiki` 即可端到端复现数据划分、评分缓存、主评估、三项扩展实验及全部图表。完整源码、单元测试、冻结分数缓存与矢量图已开源至 https://github.com/Gump111458785/ConvexRAG （源码位于 `convexrag/` 与 `tests/` 目录，实验汇总表与图表位于 `runs/2wiki/results/` 目录）。

# CG-DNB: Causal Graph–Dynamic Network Biomarker

## 项目简介

本仓库是 **CG-DNB（Causal Graph–Dynamic Network Biomarker）** 方法的 Python 实现与论文配套代码，面向 **SCIS 2026** 相关研究场景。项目聚焦于临界转变发生前的关键变量模块识别：通过因果关系建模生成候选局部网络，再结合动态网络生物标志物（DNB）思想，对潜在 tipping module 进行评分、排序与定位。

与通用 tipping point 工具箱不同，本仓库当前版本以 **CG-DNB 方法本身的复现、验证和演示** 为核心目标，而不是构建一个覆盖所有临界转变指标的通用平台。

## 方法概述

CG-DNB 的核心思想是：在系统接近临界转变时，某些局部变量集合会同时表现出更强的波动、更高的模块内相关性，以及更弱的模块外耦合。为此，仓库中的实现采用以下流程：

1. **数据预处理**：对多变量时间序列进行缺失值填补、标准化与离散化；
2. **因果邻接估计**：基于转移熵等信息量方法构建变量之间的有向关联；
3. **候选模块生成**：从因果图中提取候选局部模块；
4. **DNB 指标计算**：计算模块内标准差、模块内相关性、模块外相关性等分量；
5. **风险评分与定位**：输出候选模块评分，并识别最可能对应临界转变前兆的关键模块。

## 仓库结构

- `cgdnb/`：CG-DNB 核心源码目录。
- `cgdnb/cgdnb.py`：CG-DNB 主要实现，包括候选模块构造、评分与定位逻辑。
- `cgdnb/network.py`：网络分析与 DNB 相关辅助接口。
- `examples/demo_dnb.py`：CG-DNB 基础演示脚本。
- `examples/demo_scis_cgdnb_validation.py`：面向 SCIS 场景的验证脚本。
- `run_all_demos.py`：批量运行主要 Python 示例。
- `run_all_everything.py`：项目级回归入口，适合集中检查关键脚本是否可运行。
- `paper/`：论文图表、输出文件及配套实验材料。

## 安装

建议在项目根目录中使用可编辑安装：

```bash
pip install -e .
```

如需最小运行环境，至少需要以下依赖：

- `numpy`
- `pandas`
- `scipy`
- `matplotlib`
- `statsmodels`

## 快速开始

下面给出一个最小示例，展示如何计算给定模块的 DNB 分数：

```python
import pandas as pd
from cgdnb import compute_dnb_scores

# df: 行表示时间点，列表示变量
# module_idx: 目标模块或候选节点索引
scores = compute_dnb_scores(df, module_idx, window_size=50)
print(scores.head())
```

运行仓库内置演示：

```bash
python examples/demo_dnb.py
python examples/demo_scis_cgdnb_validation.py
```

如需批量执行项目中的主要示例：

```bash
python run_all_demos.py
```

## 输入与输出

### 输入

CG-DNB 相关接口通常接受以下数据形式：

- `pandas.DataFrame`：多变量时间序列数据；
- `numpy.ndarray`：节点 × 时间 的二维数值矩阵；
- `module` / `module_idx`：候选模块或节点索引集合。

### 输出

典型输出包括：

- 候选模块集合；
- 因果邻接矩阵或转移熵矩阵；
- DNB 评分序列；
- 最优候选模块；
- 定位效果指标，如 hit rate、IoU 等。

## 核心接口

### `cgdnb.cgdnb`

该模块负责实现 CG-DNB 主流程，主要包括：

- 缺失值处理与标准化；
- 离散化与转移熵编码；
- 因果候选模块生成；
- DNB 分量计算；
- 候选模块评分与定位。

### `cgdnb.network`

该模块提供与网络和 DNB 相关的辅助接口，例如：

- `compute_dnb_scores`
- `spectral_radius`
- `giant_component_size`

## 演示与验证脚本

### 1. 基础演示

```bash
python examples/demo_dnb.py
```

该脚本生成一个合成系统，并展示模块方差与模块内/外相关性的变化趋势。

### 2. SCIS 验证脚本

```bash
python examples/demo_scis_cgdnb_validation.py
```

该脚本构造合成转变场景，用于评估 CG-DNB 在关键模块定位任务中的表现，并生成对应结果文件。

## 项目定位说明

本仓库当前定位为：

- **CG-DNB 方法实现**
- **论文配套代码仓库**
- **示例与验证脚本集合**

因此，仓库优先保证以下内容清晰、可运行、可复现：

- 核心算法实现；
- 演示脚本；
- 验证脚本；
- 论文图表与实验输出。

## 许可证

MIT License

## Contact

zyliang1994@tju.edu.cn

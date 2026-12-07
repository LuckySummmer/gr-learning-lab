# Phase 1 验收与云端运行手册

本压缩包直接对应 `gr-learning-lab` 仓库目录，解压覆盖进仓库根目录即可与你原有的 `scripts/doctor.py`、`src/gr_lab/data.py`、`tests/test_data.py` 共存。

## 一、新增与升级文件清单
- `src/gr_lab/amazon_beauty.py`：Amazon Beauty 交互与元数据加载、k-core 过滤、Leave-One-Out 切分、`train/valid/test.jsonl` 及严格基于训练集频次的前 20% / 后 80% `item_group.json`。
- `src/gr_lab/rq_kmeans.py`：**升级原有原型**——修复残差方向（`X - X_hat`）、改用分批矩阵距离防爆内存、兼容 NumPy 1.x/2.x、支持 3 层×256 残差聚类与第 4 位消歧码。
- `src/gr_lab/rq_vae.py`：PyTorch 版 3 层×256 RQ-VAE（含 K-means 码本初始化防坍缩 + 第 4 位消歧）。
- `src/gr_lab/embeddings.py`：`BGE-small` 商品文本编码 + **RedGR 创新点 1（文本 + SASRec 协同向量加权融合）**。
- `src/gr_lab/codebook_eval.py`：自动产出 `sid_rqkmeans.json`、`sid_rqvae.json` 与 **4 指标对比 Markdown 表**（码本利用率、碰撞率、重构 MSE、耗时）。
- `src/gr_lab/metrics.py`：全项目唯一权威评测器（整体 / 热门 / 长尾 `Recall@5/10`、`NDCG@5/10`）。
- `scripts/prepare_beauty.py`：里程碑 1 一键切分入口。
- `scripts/run_codebook_exp.py`：里程碑 2 一键码本对比入口。
- `scripts/run_sasrec_recbole.py`：里程碑 3a SASRec 基线评测 + 导出 `sasrec_item_emb.npy`（供融合消融）。
- `scripts/run_tiger_t5.py`：里程碑 3b TIGER-T5 基线 + Trie 约束 Beam Search 评测。
- `tests/test_phase1.py`：Phase 1 核心逻辑单测（已在沙盒实测全部通过）。

## 二、晚上验收 & 云端一键跑通步骤（魔搭 Notebook / Colab / AutoDL）

### 1. 拉取仓库并合并本次 Phase 1 代码
```bash
git clone https://github.com/LuckySummmer/gr-learning-lab.git
cd gr-learning-lab
# 将 gr-learning-lab-phase1.zip 解压覆盖到当前目录后，先跑单测验证
PYTHONPATH=src pytest -v
```

### 2. 安装 Phase 1 云端依赖
```bash
pip install numpy scikit-learn torch transformers sentence-transformers recbole pytest pyyaml
```

### 3. 里程碑 1：生成唯一权威切分
将下载好的 Amazon Beauty 交互文件与元数据放到 `data/raw/`（如 `Beauty_5.json.gz` 与 `meta_Beauty.json.gz`）：
```bash
PYTHONPATH=src python scripts/prepare_beauty.py \
  --interactions data/raw/Beauty_5.json.gz \
  --metadata data/raw/meta_Beauty.json.gz \
  --output-dir data/processed/beauty
```

### 4. 里程碑 2：跑通码本对比实验（RQ-Kmeans vs RQ-VAE）
```bash
PYTHONPATH=src python scripts/run_codebook_exp.py \
  --data-dir data/processed/beauty \
  --output-dir outputs/phase1_codebook \
  --run-rqvae
```

### 5. 里程碑 3：跑通 SASRec 与 TIGER-T5 基线（及文本+协同融合消融）
```bash
# 1) 跑 SASRec（同时导出 outputs/phase1_sasrec/sasrec_item_emb.npy）
PYTHONPATH=src python scripts/run_sasrec_recbole.py \
  --data-dir data/processed/beauty \
  --output-dir outputs/phase1_sasrec

# 2) 用 SASRec 协同向量做 RedGR 创新点 1 融合消融（对比碰撞率下降）
PYTHONPATH=src python scripts/run_codebook_exp.py \
  --data-dir data/processed/beauty \
  --output-dir outputs/phase1_codebook \
  --collab-emb-path outputs/phase1_sasrec/sasrec_item_emb.npy

# 3) 跑 TIGER-T5 生成式基线（自带 Trie 树约束 Beam Search）
PYTHONPATH=src python scripts/run_tiger_t5.py \
  --data-dir data/processed/beauty \
  --sid-path outputs/phase1_codebook/sid_rqkmeans.json \
  --output-dir outputs/phase1_tiger
```

# 解耦 RoPE 持久化 KV 循环 Transformer —— 完整技术与可复现报告

**状态：** 截至 2026-06-24，核心假设**成立**（附带若干注意事项）。
**本文档范围：** 涵盖每一个设计决策、每一个代码模块（含完整清单）、每一份配置、
每一次集群运行、每一项数值结果，以及每一个已诊断的 bug 及其修复，目标是让第三方
能够从零完整复现本研究。

> 本文档为英文版 `REPORT.md` 的中文翻译版，内容、数字、代码与命令完全一致。

---

## 0. 摘要（TL;DR）

我们在 **RoPE** 主干上研究**带持久化键/值（KV）通道的循环 Transformer**
（RT，arXiv:2604.21215；LRT，arXiv:2605.26797）。已有工作使用 ALiBi，因为在持久化
KV 场景下 RoPE 表现欠佳。我们诊断出**原因**并提出修复方案。

- **诊断（RoPE 冲突）：** RoPE 旋转 Q/K 但不旋转 V。从某层**输出** `o_j` 投影得到的
  持久化键，是多个源位置内容的混合体；对该混合体施加单一旋转 `R(j)` 会把多源内容
  打上同一个相位，导致后续 query 以错误的相对角度读取它。
- **修复（NoPE 解耦）：** 把循环（持久化）Q/K 放进一个专门的、**永不旋转的 NoPE
  子块**，同时并行保留一条**带完整 RoPE 的局部路径**（与 DeepSeek-V2 MLA 的解耦键
  思路一致）。
- **训练：** LRT 式的**交错并行训练**（初始 pass → 用跨步子集对共享的逐层输出
  buffer 进行精炼），并推广为多轮循环 + 有界 BPTT。
- **方法论装置：** 一道**强制的深度对照门控**——绝不在“普通 Transformer 的分布外
  （OOD）指标本就不随深度改善”的任务/规模上测试循环机制。

**核心结果（单张 A100-80GB，下文均可复现）：**

| 探针 | 变体排序 | 结论 |
|---|---|---|
| 复制任务（CPU） | `rt_rope` 7.69 > `baseline` 7.60 > `nope_recurrent` 7.37 ≈ `lrt_gated` 7.35 | RoPE 冲突与修复均可见 |
| 深度门控，cycle-nav k=12（GPU） | horizon L6=154 > L12=102, L18=107 | **失败**（深度有害 → 任务不合适） |
| 深度门控，字节 LM OOD bpb（GPU） | bpb L6=1.096 > L12=1.034 > L18=1.014 | **通过**（深度有益 → 任务合适） |
| 循环矩阵，算力对齐（GPU） | 所有循环变体**劣于** baseline | 负面，但被**欠训练混淆** |
| **等步数混淆校验（GPU）** | `nope_recurrent` **1.0417** < `baseline` **1.0488** bpb | **修复方案胜过 baseline** |

算力对齐下的负面结果，是循环单元跑了约 3 倍更少优化步数所致的假象。在**等步数**下，
NoPE 解耦循环通道在真实 LM 的 OOD 每字节比特（bits-per-byte）上**胜过**强 RoPE
baseline（−0.0071 bpb）。**注意事项：** 单一随机种子；每步约 4 倍墙钟时间（胜在
每步、而非每 FLOP）；仅测了 R=1。详见 §9。

---

## 1. 背景与假设

### 1.1 两篇参考论文

- **Recurrent Transformer（RT），arXiv:2604.21215** —— 逐层循环：位置 `j` 的持久化
  键/值由该层的**输出** `o_j`（经过注意力+MLP 后）投影得到，因此后续 query 关注的是
  一个已被处理、循环聚合后的状态。RT 的贡献是一种精确分块（tiling）算法，使持久化
  KV 的串行揭示可在 `O(N²/M)` HBM 流量下训练。**它使用 ALiBi**（附录 D.1），而非
  RoPE。
- **Latent Recurrent Transformer（LRT），arXiv:2605.26797** —— 跨 token、跨层循环：
  记忆是上一个 token 的源层状态，通过加性**门控 KV 投影** + 残差注入引入，使用
  **交错并行训练**（初始 pass → 跨步奇/偶子集对共享 buffer 精炼，`S=2`）。LRT 使用
  RoPE，但把循环键锚定到*当前* token 的单一位置（因为其记忆是上一个 token 的状态，
  所以可行）。
- **Soulos 等（OpenReview 6PjZA4Jvge）** —— 在正则语言上能做长度泛化的逐层循环模型
  使用 **NoPE**。这促使我们把 NoPE 循环通道视为一项长度泛化资产，而不仅是补丁。

### 1.2 RoPE 冲突（精确机制）

RoPE 对 Q 和 K 施加与位置相关的旋转 `R(p)`，但不改动 V。RT 的持久化键为：

```
K_j^persist = R(j) · W_k · o_j ，  其中  o_j = x_j + Σ_{k<j} a_jk V_k + MLP(·)
```

`o_j` 是**源位置 `k ≤ j` 内容的混合体**。对该混合体施加单一旋转 `R(j)`，**不等于**
把每个源分量按各自位置旋转：

```
R(j) · Σ_k a_k V_k   ≠   Σ_k a_k · R(k) V_k
```

后续 query `q_i` 以相对旋转 `R(i−j)` 读取存储的键，但其中嵌入的内容“本应”以
`R(i−k)` 被读取。相位误差 `(j−k)` 在 RoPE 的高频分量上具有破坏性。ALiBi 不存在此
问题（它只在 logit 上加标量 `−m·(i−j)`，从不触碰内容）——这正是 RT/LRT 式工作依赖
ALiBi 的原因。

### 1.3 修复方案（解耦 RoPE / NoPE 循环子块）

将每个头的通道拆分为：

- **局部** Q/K：来自 token 自身输入 `x_j`，正常旋转（保留精确相对位置）；
- **循环** Q/K：来自缓存的输出 `o_j`，**永不旋转**（NoPE 子块）——使聚合状态不会被
  打上错误的单一位置相位。值（V）自由重投影（RoPE 本就不触碰 V）。

两条注意力流相加。关闭循环流时，该层**恰好就是一个普通 RoPE Transformer 层**。

### 1.4 对比的四个变体

| 变体 | 循环通道 | 持久化键的位置编码方式 |
|---|---|---|
| `baseline` | **关闭** | —（普通 RoPE Transformer） |
| `rt_rope` | 开启（在 `o_j` 上复用局部投影） | **按绝对位置施加 RoPE**（*失效的对照组*） |
| `nope_recurrent` | 开启（专用投影进入 NoPE 子块） | **无 / NoPE**（*修复方案*） |
| `lrt_gated` | `nope_recurrent` + 逐头 sigmoid 门控 | 无 / NoPE，带门控（初始化时关闭） |

---

## 2. 环境与精确复现前置条件

### 2.1 主机与文件系统

- 项目根目录（可写）：`…/INS/ruanjunhao04/recurrent_transformer`
- 参考项目（只读，HOPE 模板）：`…/INS/ruanjunhao04/FDP`
- 共享存储：dolphinfs（FUSE 挂载；**对大量小/随机写入不可靠**——因此运行先写本地磁盘
  再在结束时 `cp` 到 dolphinfs）。

### 2.2 Python 环境（两个，刻意分开）

| 环境 | 路径（解释器） | torch | 用途 |
|---|---|---|---|
| `tofu` | `…/ruanjunhao04/miniforge3/envs/tofu/bin/python` | **2.12.1+cpu** | 本地开发、pytest、CPU 验证运行 |
| `rtgpu` | `…/ruanjunhao04/miniforge3/envs/rtgpu/bin/python` | **2.5.1+cu121**（cuda 12.1）+ numpy | GPU 集群运行 |

**为 CPU 环境安装 torch**（此处 pip 强制 `require-virtualenv`，故必须覆盖该选项）：

```bash
PIP_REQUIRE_VIRTUALENV=false \
  …/miniforge3/envs/tofu/bin/python -m pip install "torch>=2.0" \
  --index-url https://download.pytorch.org/whl/cpu
```

**配置 GPU 环境**（刻意锁定 cu121 以匹配 cuda12.2 docker 镜像；裸装 `torch` 会解析到
2.10.0+cu128，存在驱动不匹配风险）：

```bash
CB=…/ruanjunhao04/miniforge3
"$CB/bin/conda" create -y -n rtgpu python=3.12
PIP_REQUIRE_VIRTUALENV=false "$CB/envs/rtgpu/bin/pip" install \
  "torch==2.5.1" numpy --index-url https://download.pytorch.org/whl/cu121
```

### 2.3 仓库结构

```
recurrent_transformer/
├── rt/
│   ├── __init__.py            # 包导出
│   ├── config.py              # GPTConfig dataclass + VARIANTS
│   ├── model.py               # 主干 + RecurrentAttention（四个变体）
│   ├── interleaved.py         # 交错训练 + 多轮 + 有界 BPTT + 增量反向
│   ├── data.py                # 复制任务 + 随机字节任务
│   ├── regular.py             # parity / cycle-nav 状态追踪 + 长度泛化评测
│   └── lm.py                  # 字节级 LM 语料 + OOD bits-per-byte 指标
├── train.py                   # CPU 扫描入口（copy/random）
├── eval_lengthgen.py          # 正则语言长度泛化扫描入口
├── gpu_experiment.py          # 分阶段 GPU 驱动：深度门控 → 循环矩阵 / 等步数
├── tests/                     # 38 个 pytest 测试（见 §7）
├── hope/
│   ├── run_rt_gpu.sh          # 容器启动器（环境配置、门控流程、输出拷贝）
│   ├── rt_gpu.hope            # 通用 cycle 任务 Stage1+2 配置
│   ├── rt_gpu_stage1.hope     # cycle 仅 Stage-1
│   ├── rt_lm_stage1.hope      # 字节 LM 仅 Stage-1（深度门控）
│   ├── rt_lm_matrix.hope      # 字节 LM Stage1+2 循环矩阵
│   ├── rt_lm_equalsteps.hope  # 字节 LM 等步数混淆校验
│   └── README.md              # 配置 + 提交文档
├── rt_runs/<timestamp>/       # 每次运行的产物（driver.log、*.json、stdout.log）
└── JOURNAL.md                 # 时间序开发日志（本报告的来源）
```

### 2.4 如何运行测试套件

```bash
cd recurrent_transformer
…/miniforge3/envs/tofu/bin/python -m pytest tests/ -q
# 预期：38 passed
```

---

## 3. 模型（完整清单：`rt/config.py`、`rt/model.py`）

### 3.1 主干选择（nanochat 风格，精简版）

主干镜像 nanochat 的 GPT：**RoPE**、**QK-norm**（对 Q、K 做 RMS-norm 后再 ×1.2）、
**无参数 RMSNorm**（`F.rms_norm`）、**无偏置 Linear**（权重转为激活 dtype）、
**平方 ReLU MLP**（`relu(x)²`，4 倍隐藏维）、**logit 软上限**
（`15·tanh(logits/15)`）、**非绑定 embedding**、**lm_head 零初始化**。nanochat 的
生产级扩展（value embeddings、smear、backout、x0-blend、滑动窗口注意力、GQA、
FlashAttention-3）被**刻意省略**，以使循环通道成为唯一变化的部件。

> **复现要点 —— lm_head 零初始化：** 在优化第 0 步，logits 恒为 0，因此**没有**任何
> 上游参数在第一步收到梯度。这不是 bug；约 2 步后所有投影（包括循环
> `r_q/r_k/r_v/r_proj`）收到的梯度量级与局部 `c_q` 相当（≈0.004）。断言梯度流的测试
> 会先热身几步。

### 3.2 `rt/config.py`（完整）

```python
"""解耦 RoPE 持久化 KV 循环 Transformer 的配置。"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

VARIANTS = ("baseline", "rt_rope", "nope_recurrent", "lrt_gated")


@dataclass
class GPTConfig:
    vocab_size: int = 256          # 默认字节级
    sequence_len: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    rope_base: float = 10000.0
    softcap: float = 15.0
    # RoPE 缓存长度。必须超过最长评测序列（长度泛化评测在 > sequence_len 处运行）。
    # None -> 16x sequence_len。
    rotary_seq_len: Optional[int] = None

    # --- 循环 / 变体 旋钮 ---
    variant: str = "nope_recurrent"
    rec_head_dim: Optional[int] = None        # 每头 NoPE 子块维度；None -> head_dim
    recurrent_layers: Optional[Tuple[int, ...]] = None   # None -> 所有层
    n_subsets: int = 2                        # S 个跨步精炼子集（LRT=2）
    n_rounds: int = 1                         # R 个精炼轮（1 == 原始方案）
    bptt_window: int = 0                      # W：保留梯度的写回轮数（0<=W<=R）
    final_loss_weight: float = 1.0            # 最后一轮子集损失的权重

    def __post_init__(self):
        assert self.variant in VARIANTS, f"variant must be one of {VARIANTS}"
        assert self.n_embd % self.n_head == 0, "n_embd must divide n_head"
        assert self.n_rounds >= 1, "n_rounds must be >= 1"
        assert 0 <= self.bptt_window <= self.n_rounds, "require 0 <= bptt_window <= n_rounds"
        if self.rec_head_dim is None:
            self.rec_head_dim = self.head_dim
        if self.rotary_seq_len is None:
            self.rotary_seq_len = self.sequence_len * 16
        if self.variant == "rt_rope":
            assert self.rec_head_dim % 2 == 0, "rt_rope rotates the rec block -> even dim"

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def recurrent_on(self) -> bool:
        return self.variant != "baseline"

    def layer_has_recurrence(self, layer_idx: int) -> bool:
        if not self.recurrent_on:
            return False
        if self.recurrent_layers is None:
            return True
        return layer_idx in self.recurrent_layers
```

### 3.3 `rt/model.py` —— 关键组件

完整文件见仓库；承重部分如下：

**带两种因果模式的融合注意力**（`_sdpa`）：分派到
`F.scaled_dot_product_attention`（FlashAttention / 显存高效后端）。
`causal_offset=0`（局部流，`Tq==Tk`）走快速 `is_causal=True` 路径，不实例化掩码。
`causal_offset=1`（循环流，**严格在先**——位置 `i` 只能关注 `j < i`，因为 `i` 处的
持久化对尚未形成）构造加性 `-inf` 掩码；首行（位置 0 无前驱）被全掩，会导致 softmax
NaN，故为其分配一个虚拟键并将其输出置零。**已验证与之前手写
`matmul+masked_fill+softmax` 逐位相等**（≈1e-16），对两种 offset 与相等/不等的
`Tq,Tk` 均成立（§8.1）。

```python
def _sdpa(q, k, v, causal_offset):
    Tq = q.shape[2]; Tk = k.shape[2]
    if causal_offset == 0 and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    qi = torch.arange(Tq, device=q.device).view(Tq, 1)
    kj = torch.arange(Tk, device=q.device).view(1, Tk)
    allowed = kj <= (qi - causal_offset)            # (Tq, Tk) bool
    empty_rows = ~allowed.any(dim=-1)
    if empty_rows.any():
        allowed = allowed.clone(); allowed[empty_rows, 0] = True
    attn_mask = torch.zeros(Tq, Tk, dtype=q.dtype, device=q.device)
    attn_mask.masked_fill_(~allowed, float("-inf"))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    if empty_rows.any():
        out = out.masked_fill(empty_rows.view(1, 1, Tq, 1), 0.0)
    return out
```

**`RecurrentAttention.forward`** 始终计算局部流（完整 RoPE、QK-norm、
`causal_offset=0`），随后在该层为循环层**且**提供了 `rec_source` buffer 时，*加上*
循环流：

- `rt_rope`：持久化 K/V = 在缓存输出 `o` 上应用局部投影，**按绝对位置旋转**，
  `causal_offset=1`（无新增参数）。
- `nope_recurrent` / `lrt_gated`：用专用 `r_q(x), r_k(o), r_v(o)` 投影进 NoPE 子块
  （每头 `rec_head_dim`），**永不旋转**，QK-norm，`causal_offset=1`，由 `r_proj`
  投影输出。
- `lrt_gated` 把循环输出乘以逐头 sigmoid 门 `sigmoid(W_g·x + b)`，`b = −4`（即
  `sigmoid(−4) ≈ 0.018`，初始化时通道**关闭** ⇒ 模型 ≈ baseline），在 fp32 中计算，
  权重零初始化。这是偏置平移的 sigmoid（而非硬 clamp），故门保持可训练。

**`GPT.forward(idx, targets, rec_buffer, return_states, loss_positions)`**：
embedding + RMSNorm，运行各 block（每个 block 把 `rec_buffer[i]` 作为其循环源），
末尾 RMSNorm，`lm_head`，软上限。`loss_positions`（`(B,T)` 布尔掩码）将交叉熵限制到
某跨步子集（供交错训练使用）。`return_states` 额外返回逐层输出状态以供 buffer 写回。
旋转缓存预计算到 `rotary_seq_len`，并有断言保证 `T <= cache`，使 OOD 评测不会静默回绕。

---

## 4. 交错训练、多轮循环、有界 BPTT、增量反向（`rt/interleaved.py`）

### 4.1 方案

一个优化步：

1. **初始 pass** —— 全序列前向，**无**记忆；构建第 0 轮的逐层输出状态 buffer；贡献
   `init_loss`。
2. **R 个精炼轮。** 每轮通过 `S` 个跨步子集 `P_s = {t : t % S == s}` 精炼**所有**
   位置：某子集在读取**当前** buffer 时被计分，然后其刷新后的状态被写回。经过 `R`
   轮，某位置的持久化 KV 状态反映约 `R` 个循环跳。
3. **损失** = `{init}` ∪ `{每个 (轮, 子集)}` 上的加权平均；最后一轮的子集损失权重为
   `final_loss_weight`（其余为 1.0）。当 `R=1, final_loss_weight=1` 时，这正好是 LRT
   Eq. 6。

**有界 BPTT（`W = bptt_window`）：** 最后 `W` 轮把它们的 buffer 写回**保留在计算图
中**（梯度跨轮边界流动——真正的“迭代到深度”梯度）；更早的轮**分离（detach）**其写回
（截断 BPTT，激活显存约 `O(W)`）。`W=0` ⇒ 每轮 buffer 都是纯分离读取（原始 LRT
行为）。`R=1, W=0` 逐字节重现原始单 pass 方案。

### 4.2 增量反向（显存修复）

`interleaved_step(model, idx, targets, do_backward=False, use_amp=False)`：

- `do_backward=False`（测试 / 小规模 CPU）：返回加权平均损失**张量**，所有前向图存活；
  调用方做一次反向。
- `do_backward=True`（GPU 规模）：**增量反向**——前向图相互独立的项（init + BPTT
  窗口**之外**、读取*已分离* buffer 的每一轮）会被立即反向并**释放**，使激活显存为
  **关于 R 的 O(1)** 而非 `O(1+S·R)`。带窗口（`W>0`）的轮组成一个连通的 BPTT 图，
  在循环结束后做一次合并反向（`O(W·S)`）。由于 `grad(Σ 项) = Σ grad(项)` 且各项之间
  无 `zero_grad`，累积的 `.grad` 与对加权平均做一次反向**数学上完全相同**——已在
  `R/W ∈ {(1,0),(2,0),(4,0),(2,2),(3,1)}` 上**验证到 atol 1e-5**（§7，
  `test_incremental_backward.py`）。此修复正是 R≥2 矩阵单元不再 OOM 的原因。

### 4.3 评测读取（`recurrent_eval_logits`）

推理期循环读取：初始 pass → `R` 个全序列精炼轮（每轮读取上一轮的 buffer），返回最后
一轮的 logits，使**评测深度与训练深度一致**。显存精简：`@torch.no_grad`，同时只保留
一个活跃 buffer，每轮丢弃陈旧状态列表（这是评测 OOM 修复的一部分）。

---

## 5. 任务与指标

### 5.1 复制任务（`rt/data.py`）
`[prompt][SEP][prompt]`（奇数 seq_len），仅在复制后半段计损。探查位置正确性 + 状态
携带。对循环与 RoPE 均敏感。

### 5.2 正则语言（`rt/regular.py`）—— 状态追踪
逐 token 转写，位置 `t` 的目标是整段前缀的函数，输入与标签**使用不相交的 id 区间**，
使共享 LM head 无歧义：

- **parity（奇偶）：** 输入 `{0,1}`；目标 `{2,3} = 2 + running_parity`；词表 4。
- **cycle-nav k（环形导航）：** 输入 `{0,1,2}`（停/+1/−1）；目标
  `{3..3+k−1} = 3 + (运行位置 mod k)`；词表 `3+k`。

指标：逐 token 准确率、末位 token 准确率，以及**逐位置衰减曲线**，其 **horizon** =
准确率首次跌破 0.70 的位置（深度-horizon 探针）。训练 batch 在无种子时**在设备上**
生成（无逐步 CPU→GPU 拷贝）；评测 batch 用 CPU 种子以保证可复现。混合长度训练：
`sample_train_length(min,max)` 每步抽一个新长度（每个 batch 长度统一，无 padding）。

### 5.3 字节级 LM（`rt/lm.py`）—— 深度有益的任务
下一字节预测，语料由某根目录下的 UTF-8 `.py/.txt/.md` 文件拼接而成（默认：**rtgpu
环境 site-packages 的 Python 源码**，约 86 MB 真实文本，始终存在于挂载上，**无外部
数据集依赖**），上限为 `max_bytes`。词表 = 256 个原始字节。留出评测集 = 字节流的最后
`eval_frac=0.05`（连续、从未训练）。训练时在设备上采样随机连续窗口；**OOD
bits-per-byte** = `交叉熵(nats) / ln(2)`，在**比任何训练窗口都长**的窗口上测量。评测
batch 以 **≤32 的微批**处理，使峰值显存与 `eval_bs` 无关（评测 OOM 修复的一部分）。
**bpb 越低越好。**

---

## 6. 分阶段 GPU 驱动与深度对照门控（`gpu_experiment.py`）

### 6.1 为何需要门控

最惨痛的教训（见 JOURNAL）：我们曾先构建多轮/BPTT 循环装置，*之后*才通过一个上界
对照发现普通深度在 cycle-nav 上并不改善 OOD——这让整个循环对比变得无法解释。门控让该
错误**结构上不可能再犯**：在某任务/规模上，必须先有一个**普通** Transformer 证明深度
确实转化为更好的 OOD 指标，才允许进入循环矩阵。

### 6.2 Stage 1 —— 深度对照（强制）

在 `--depths`（默认 6,12,18）各深度训练普通 `baseline`，混合长度训练，OOD 评测。门控
**对指标方向敏感**：每次 `train_one` 返回 `metric` + `metric_better ∈ {higher,
lower}`。定义“改善”使其为正即更好（bpb 用 `gain = shallow − deep`；horizon 用
`deep − shallow`）。**当且仅当** `gain ≥ --depth_margin` **且**近单调（每步在
`--depth_slack` 内）时**通过**。失败时驱动写入 `stage2_skipped=depth_control_failed`
并退出，不运行 Stage 2。`--force_stage2` 可覆盖但会记录该覆盖。

### 6.3 Stage 2 —— 循环矩阵（算力对齐）或等步数

- **矩阵：** `--matrix_variants` × `--matrix_rounds` × `{W=0, W=R}`，在
  `--matrix_layer`。**算力对齐：** 循环单元每步耗 `1+S·R` 次前向，故其步数为
  `round(steps / (1 + S·R))`，以与 baseline（跑满 `--steps`）对齐总前向次数。
- **等步数（`--equal_steps`）：** 仅训练 `baseline` 与 `nope_recurrent` R1，二者用
  **相同**的 `--steps`（非算力对齐）。这是对算力对齐负面结果的混淆校验。

### 6.4 每次运行写出的产物
`stage1_depth_control.json`、`stage2_recurrence_matrix.json` **或**
`stage2_equal_steps.json`、`results.json`、`driver.log`、`stdout.log`。序列化 JSON
前会剔除私有（`_` 前缀）参数（例如缓存的语料张量）。

### 6.5 冒烟测试（在 CPU 上验证整条流水线）
```bash
PYTHONPATH=$PWD …/tofu/bin/python gpu_experiment.py --smoke --out_dir /tmp/s        # cycle
PYTHONPATH=$PWD …/tofu/bin/python gpu_experiment.py --smoke --task lm --out_dir /tmp/s2
PYTHONPATH=$PWD …/tofu/bin/python gpu_experiment.py --smoke --task lm --equal_steps --out_dir /tmp/s3
# 门控失败路径：  加 --depth_margin 99   -> stage2_skipped=depth_control_failed
# 强制覆盖：      加 --depth_margin 99 --force_stage2
```

---

## 7. 测试套件（38 个测试；`…/tofu/bin/python -m pytest tests/ -q`）

| 文件 | 测试数 | 锁定的内容 |
|---|---|---|
| `test_smoke.py` | 6 | 四变体前/反向；logits 形状；**`lrt_gated` 初始化时 ≈ baseline**（门关闭）；局部流因果；`S∈{2,4}` 可运行 |
| `test_regular.py` | 7 | parity/cycle 标签正确；**不相交 id 区间**；OOD 评测全变体可运行；**旋转缓存越界守卫触发断言**；混合长度采样器范围 |
| `test_multistep.py` | 7 | 默认=单 pass；多轮 `R/W` 可运行；`0≤W≤R` 校验；**BPTT W>0 增加跨轮梯度**；评测 logits 形状；逐位置曲线长度 |
| `test_lm.py` | 4 | 语料切分；batch 位移 + 种子确定性；**bpb 有限且未训练时 < 12 比特**；OOD 长度评测可运行 |
| `test_incremental_backward.py` | 2 | **增量反向梯度 == 传统单次反向（atol 1e-5）** 跨 `R/W`；baseline 路径 |

让数字可信的两条最重要的正确性保证：
- **`test_incremental_backward.py`** —— 显存修复不改变梯度。
- **SDPA 逐位相等校验**（§8.1）—— 融合注意力等价于手写版本。

---

## 8. 时间序实验记录

所有 GPU 运行：单张 **NVIDIA A100-SXM4-80GB**，`torch 2.5.1+cu121`，环境 `rtgpu`，
队列 `root.zw05_training_cluster.hadoop-aipnlp.llm_second`，AMP bf16，TF32 开启。
每次运行的 `driver.log` 逐字重现。运行目录位于 `rt_runs/` 下。

### 8.1 CPU 阶段（环境 `tofu`）

**复制任务扫描**（`python train.py --sweep --task copy --steps 800 --bs 64
--seq_len 65 --vocab 64 --n_layer 4 --n_embd 128`）：

| 变体 | 评测损失（CE） | 参数量 |
|---|---|---|
| baseline | 7.6025 | 0.803 M |
| **rt_rope** | **7.6932**（劣于 baseline） | 0.803 M |
| **nope_recurrent** | **7.3667**（胜过 baseline） | 1.065 M |
| **lrt_gated** | **7.3540**（胜过 baseline） | 1.067 M |

> 仅为方向性（800 CPU 步，远高于随机下界）；**排序**
> `rt_rope > baseline > nope_recurrent ≈ lrt_gated` 才是信号，它同时确认了冲突与
> 修复。

**正则语言长度泛化（cycle-nav、parity）** 在宽度 ≤128 CPU 上：流水线工作正常（混合
长度训练将 horizon 15→31 提升），但**普通深度在固定*或*混合长度训练下都不改善 OOD
horizon**（如混合阶梯 L3=31, L6=29, L9=28；固定阶梯 L3=15, L6=13, L9=7）。结论：
该规模下 cycle-nav **无法奖励深度**，故无法展示循环收益。这正是深度对照门控的动机。

**融合 SDPA 数值等价性**（高风险重构），float64 下相对手写注意力的最大绝对差：

| causal_offset | Tq,Tk | 最大差 |
|---|---|---|
| 0 | 16,16 | 4.44e-16 |
| 0 | 8,16 | 4.44e-16 |
| 1 | 16,16 | 4.44e-16 |
| 1 | 8,16 | 2.22e-16 |

### 8.2 GPU 深度门控 on cycle-nav k=12 —— **失败**（运行 `20260623_1558`）

配置：宽度 512，头 8，混合训练 `{64,96,128,192,256}`，OOD 评测长度 512，每深度 20000
步，`RT_STAGE1_ONLY=1`。

```
baseline L6    horizon=154  ood_acc=0.461  18.9M  (1511.9s)
baseline L12   horizon=102  ood_acc=0.388  37.8M  (2975.5s)
baseline L18   horizon=107  ood_acc=0.398  56.6M  (4441.7s)
-> horizons [154,102,107] | gain=-47 (need >=2) monotonic=False => FAIL
```

深度在此**损害** OOD——方向与所有 CPU 运行一致，如今在约 100× 规模上重现 ⇒ 这是
cycle-nav 的尺度稳健属性，而非小模型假象。门控正确地**阻断**了 Stage 2，省下了矩阵的
A100 开销。**决定：** 转向已知深度有益的任务——真实 LM 的 OOD bpb。

> **提交陷阱（已记录）：** 首次提交因照抄 FDP 的 `worker.memory=400000`（一个 64-vcore
> CPU 节点）被拒（`state=UNSUBMITTED`）；单 GPU worker 上限约 237 GB。降到 `200000`
> 后被接受。

### 8.3 GPU 深度门控 on 字节 LM —— **通过**（运行 `20260623_1916`）

配置：宽度 512，头 8，混合训练 `{128,192,256,384,512}`，**OOD 评测长度 1024**，每深度
8000 步，语料 64 MB，`RT_STAGE1_ONLY=1`。

```
baseline L6    ood_bpb=1.0962  19.1M  (464.8s)
baseline L12   ood_bpb=1.0338  38.0M  (904.7s)
baseline L18   ood_bpb=1.0144  56.9M  (1347.8s)
-> ood_bpb [1.0962,1.0338,1.0144] | gain=0.0819 (need >=0.05) monotonic=True => PASS
```

与 §8.2 在*相同*的 harness/规模/OOD 协议下形成**决定性反差**：cycle-nav 上深度越深越
差，字节 LM 上深度越深越**好**。这（a）证明 harness 是健全的（cycle-nav 的失败是真实
任务属性），（b）提供了一个**深度有益的测试平台**——循环问题的必要前提。流水线修复
得到确认：每深度比 cycle 运行快约 3×。

> 一次中途**节点抢占**（`20260623_1903` 尝试约 13 分钟后被弹出）在新 A100 上干净地
> 重启（`20260623_1916`），尽管 AFO `max.retry=0`——worker 级重启会写入一个**新的**
> 时间戳输出目录，所以务必读**最新**目录，而非首个。

### 8.4 GPU 循环矩阵运行 1 —— 门控重过、捕获 rt_rope、随后 OOM（运行 `20260623_2012`）

```
gate: ood_bpb [1.0938,1.0383,1.0188] gain=0.0751 => PASS
baseline L12      ood_bpb=1.0365  (912.7s)
rt_rope R1/W0     ood_bpb=1.1439   ← 劣于 baseline（GPU 规模上确认 RoPE 冲突）
→ 下一单元 torch.OutOfMemoryError
```

**根因：** 传统 `interleaved_step` 在单次反向前累积了全部 `1+S·R` 个前向图 → 显存随 R
线性增长；R2 单元撑爆 80 GB 卡。**修复：** 增量反向路径（§4.2），梯度等价（已验证）。
评测改为 bf16 autocast；矩阵 `.hope` 降到 `bs=48/eval_bs=128`。

### 8.5 GPU 循环矩阵运行 2 —— 完整表格随后评测 OOM（运行 `20260623_2159`）

增量修复使**所有训练单元**完成（rt_rope 的 R1、R2、R4），暴露出**评测**路径上的第二个
OOM（长度 1024 下 R=4 全序列轮）。崩溃前捕获的数据确认 RoPE 冲突**随循环轮数复合
放大**：

```
baseline L12     ood_bpb=1.0487
rt_rope R1/W0    ood_bpb=1.1746
rt_rope R2/W0    ood_bpb=1.2985
rt_rope R2/W2    ood_bpb=1.2382
rt_rope R4/W0    ood_bpb=1.7131   ← 越多 RoPE 旋转的轮 = 灾难性更差
```

**修复：** `recurrent_eval_logits` 改为显存精简（单一活跃 buffer，丢弃陈旧状态）；
`bits_per_byte` 将评测 batch 切到 ≤32；启动器导出
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 以对抗碎片化。

### 8.6 GPU 循环矩阵运行 3 —— **完整**（运行 `20260624_0019`）

门控重过（`ood_bpb [1.1097,1.0488,1.0299] gain=0.0798 PASS`）。完整 Stage-2 矩阵在
**L12，OOD bpb @ 长度 1024，算力对齐**（`steps = 8000/(1+S·R)`，`S=2`），越低越好：

| 变体 | R/W | 步数 | OOD bpb | 参数量 |
|---|---|---|---|---|
| **baseline** | — | 8000 | **1.0491** | 38.0 M |
| lrt_gated | R1/W0 | 2667 | 1.1475 | 50.6 M |
| rt_rope | R1/W0 | 2667 | 1.1815 | 38.0 M |
| nope_recurrent | R1/W0 | 2667 | 1.1977 | 50.6 M |
| lrt_gated | R2/W2 | 1600 | 1.2329 | 50.6 M |
| rt_rope | R2/W2 | 1600 | 1.2382 | 38.0 M |
| lrt_gated | R2/W0 | 1600 | 1.2419 | 50.6 M |
| nope_recurrent | R2/W2 | 1600 | 1.2673 | 50.6 M |
| rt_rope | R2/W0 | 1600 | 1.2985 | 38.0 M |
| nope_recurrent | R2/W0 | 1600 | 1.4691 | 50.6 M |

**观察：**（1）算力对齐下**每个**循环变体都劣于 baseline；（2）轮数越多越差；
（3）**在 R2 内 BPTT 有帮助**（每个变体 `W2 < W0`）；（4）rt_rope 负对照成立且随轮数
复合放大。**混淆因素：** 循环单元跑了**3× 更少步数**（2667/1600 vs 8000）——“循环更
差”与“欠训练”混淆在一起。

### 8.7 GPU 等步数混淆校验 —— **修复方案胜过 baseline**（运行 `20260624_1007`）

门控重过（`ood_bpb [1.1078,1.0500,1.0280] gain=0.0798 PASS`）。等步数 Stage 2
（`--equal_steps`，两个单元都 **8000 步**，L12，OOD bpb @ 长度 1024）：

```
baseline         R1/W0  steps 8000  ood_bpb=1.0488  (695.7s)
nope_recurrent   R1/W0  steps 8000  ood_bpb=1.0417  (2729.0s)   → 更好 −0.0071
```

对比算力对齐矩阵中 `nope_recurrent R1`（2667 步）为 1.1977。**算力对齐下的全部劣势
都是这 3× 步数缺口造成的。** 在等量优化下，NoPE 解耦循环通道**胜过** baseline——与复制
任务结果一致（§8.1）。

---

## 9. 最终结论

### 9.1 已确立的内容
1. **RoPE 冲突真实存在**，并在真实任务上以 GPU 规模确认：`rt_rope`（按绝对位置重新
   旋转持久化键）持续劣于 baseline（1.18 vs 1.05 bpb），且**随循环轮数复合放大**
   （R1→R4：1.17→1.71）。
2. **NoPE 解耦是修复方案**，且在*公平训练*（等步数）下，`nope_recurrent` 在 OOD bpb
   上**改善了强 RoPE baseline**（1.0417 vs 1.0488）。方向与复制任务一致。
3. **方法论：** 深度对照门控有效——它在 cycle-nav（深度损害 OOD）上失败、在字节 LM
   （深度有益）上通过，避免了无法解释的循环对比并节省了算力。
4. **工程：** 融合 SDPA（逐位相等）、设备端数据、增量反向（梯度等价、显存关于 R 为
   O(1)）、显存精简评测——全部已验证。

### 9.2 诚实的注意事项（引用时请勿省略）
- **幅度小且单种子：** −0.0071 bpb，单一随机种子。在称“稳健”之前需要 2–3 个种子来
  给出误差棒。
- **每步胜、非每 FLOP 胜：** 等步数下 `nope_recurrent` 耗约 4× 墙钟（2729 s vs 696
  s）。它**每优化步**胜出，而在算力对齐下**落败**。“便宜的额外深度”这一说法需要这个
  星号注脚。
- **等步数仅测了 R=1；** R≥2 等步数未测。算力对齐下 R≥2 始终更差（但那是被混淆的
  区间）。
- 所有结果为宽度 512、L12、8000 步、64 MB 字节语料、单张 A100。

### 9.3 端到端复现决定性结果
```bash
# 1. 配置 rtgpu（见 §2.2）
# 2. 通过 HOPE MCP 工具（或 `hope run`）提交等步数混淆校验：
#    workdir = recurrent_transformer/hope ; usergroup = hadoop-aipnlp
#    conf    = rt_lm_equalsteps.hope
#    include = [run_rt_gpu.sh, rt_lm_equalsteps.hope]
# 3. 读取 rt_runs/<latest>/stage2_equal_steps.json ：
#    baseline ood_bpb ~ 1.049 ; nope_recurrent ood_bpb ~ 1.042 （越低越好）
```

### 9.4 推荐的后续步骤
1. **多种子**（种子 1–3）跑两个等步数单元 → 给 −0.0071 加误差棒。（驱动目前固定
   `args.seed=0`；需加一个 `RT_SEED` 旋钮。）
2. **`nope_recurrent` R2 等步数**（公平训练时更多循环是否有帮助？），外加
   **`lrt_gated` 等步数** + 门开启度读数。
3. **精确分块 RT vs 交错近似**对比（最后一个机制缺口）。
4. 若写论文：以“RoPE–持久化 KV 冲突诊断 + NoPE 解耦修复 + 等步数 OOD-bpb 胜出”为主
   线，并始终附上每 FLOP 成本的注意事项。

---

## 10. 附录 —— 精确配置与命令

### 10.1 HOPE 作业配置（字节 LM 等步数；`hope/rt_lm_equalsteps.hope`）
关键字段（完整文件见仓库）：`type=ml-easy-job`、`usergroup=hadoop-aipnlp`、
`queue=root.zw05_training_cluster.hadoop-aipnlp.llm_second`、
`worker.memory=200000`、`worker.vcore=32`、`worker.gcores80g=1`、cuda12.2 镜像、
dolphinfs 读写挂载。实验环境变量：
```
RT_CONDA_BIN  = …/miniforge3/envs/rtgpu/bin
RT_TASK       = lm
RT_EQUAL_STEPS= 1
RT_LM_MAX_BYTES = 64000000
RT_TRAIN_LENS = 128,192,256,384,512
RT_EVAL_LEN   = 1024
RT_WIDTH      = 512
RT_HEADS      = 8
RT_BS         = 48
RT_EVAL_BS    = 128
RT_STEPS      = 8000
RT_DEPTHS     = 6,12,18
RT_DEPTH_MARGIN = 0.05
RT_DEPTH_SLACK  = 0.02
RT_MATRIX_LAYER = 12
RT_COMPILE    = 0
```

### 10.2 启动器不变量（`hope/run_rt_gpu.sh`）
- 硬前置：`torch.cuda.is_available()`（否则退出码 7）。
- `PIP_REQUIRE_VIRTUALENV=false`、`PYTHONNOUSERSITE=1`，在本次运行期间禁用 SWE-bench
  的 `__editable__.sympy-1.1.2.dev0.pth` 钩子（它通过 Py2 时代的
  `from collections import Mapping` 破坏 torch 导入），若存在则前置 FDP
  `op2_site_libs`，并把项目根目录前置到 `PYTHONPATH`。
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（碎片化）。
- `RT_STAGE1_ONLY=1` → `--stage1_only`；`RT_EQUAL_STEPS=1` → `--equal_steps`；
  `RT_COMPILE=1` → `--compile`。
- 输出先写 `/tmp/rt_runs/<ts>`，再 `cp -r` 到 dolphinfs `rt_runs/<ts>/`。

### 10.3 torch.compile 说明
`torch.compile` 在该镜像上**默认关闭**（`RT_COMPILE=0`）：cuda12.2 容器的
Inductor/Triton 路径无法用 gcc 构建其 CUDA helper（缺开发头文件）。启用时通过
`torch._dynamo.config.suppress_errors=True` 使其非致命（回退到 eager）。TF32 +
设备端数据 + 融合 SDPA 已承担吞吐提升。

### 10.4 运行目录索引（`rt_runs/`）
| 目录 | 任务 | 内容 | 结论 |
|---|---|---|---|
| `20260623_1558` | cycle k=12 | 深度门控 | 失败（horizon 154→102→107） |
| `20260623_1916` | 字节 LM | 深度门控 | 通过（bpb 1.096→1.034→1.014） |
| `20260623_2012` | 字节 LM | 矩阵运行 1 | rt_rope R1（1.1439）后 OOM |
| `20260623_2159` | 字节 LM | 矩阵运行 2 | 评测 OOM；捕获 rt_rope R1..R4 |
| `20260624_0019` | 字节 LM | 矩阵运行 3 | 完整（完整表格，§8.6） |
| `20260624_1007` | 字节 LM | 等步数 | **nope_recurrent 1.0417 < baseline 1.0488** |

*本报告自成体系；文中各处命名路径下的完整源文件位于仓库中。`JOURNAL.md` 保存了未删
节的时间序日志。*

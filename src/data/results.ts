export type Language = 'zh' | 'en'
export type ArchitectureCategory =
  | 'decoder-only'
  | 'encoder-only'
  | 'encoder-decoder'
  | 'prefix-decoder'
  | 'fcn'
  | 'cnn'
export type ThreatScenario = 'scenario-1' | 'scenario-2' | 'scenario-3'
export type ResultStatus = 'experiment' | 'estimate' | 'theory'

export type LocalizedText = {
  zh: string
  en: string
}

export interface CategoryMeta {
  id: ArchitectureCategory
  label: LocalizedText
  description: LocalizedText
}

export interface ScenarioMeta {
  id: ThreatScenario
  label: LocalizedText
  short: LocalizedText
  subtitle: LocalizedText
}

export interface ExtractionResult {
  id: string
  category: ArchitectureCategory
  scenario: ThreatScenario
  status: ResultStatus
  model: string
  title: LocalizedText
  component: LocalizedText
  metric: LocalizedText
  condition: LocalizedText
  summary: LocalizedText
  evidence: {
    zh: string[]
    en: string[]
  }
  source: string
  sourceShort: string
  paperUrl: string
}

export const categoryOrder: ArchitectureCategory[] = [
  'decoder-only',
  'encoder-only',
  'encoder-decoder',
  'prefix-decoder',
  'fcn',
  'cnn',
]

export const categoryMeta: Record<ArchitectureCategory, CategoryMeta> = {
  'decoder-only': {
    id: 'decoder-only',
    label: { zh: 'Decoder-only', en: 'Decoder-only' },
    description: {
      zh: '因果自回归解码器架构（如 GPT 系列、Pythia、Gemma 1–4、RecurrentGemma 等）',
      en: 'Causal autoregressive decoder architectures (e.g., GPT family, Pythia, Gemma 1–4, RecurrentGemma)',
    },
  },
  'encoder-only': {
    id: 'encoder-only',
    label: { zh: 'Encoder-only', en: 'Encoder-only' },
    description: {
      zh: '双向注意力编码器架构（如 BERT、RoBERTa、DeBERTa 等）',
      en: 'Bidirectional encoder architectures (e.g., BERT, RoBERTa, DeBERTa)',
    },
  },
  'encoder-decoder': {
    id: 'encoder-decoder',
    label: { zh: 'Encoder–decoder', en: 'Encoder–decoder' },
    description: {
      zh: '序列到序列及双向编解码架构（如 T5、BART、DiffusionGemma 等）',
      en: 'Sequence-to-sequence and bidirectional encoder–decoder architectures (e.g., T5, BART, DiffusionGemma)',
    },
  },
  'prefix-decoder': {
    id: 'prefix-decoder',
    label: { zh: 'Prefix-decoder', en: 'Prefix-decoder' },
    description: {
      zh: '前缀双向 + 后缀因果解码器架构（如 PaliGemma 2、GLM、UniLM 等）',
      en: 'Prefix-bidirectional, target-causal decoder architectures (e.g., PaliGemma 2, GLM, UniLM)',
    },
  },
  fcn: {
    id: 'fcn',
    label: { zh: 'FCN', en: 'FCN' },
    description: {
      zh: '全连接神经网络与多层感知机架构（ReLU 临界点与权重恢复等）',
      en: 'Fully connected neural networks / MLPs (ReLU critical-point and weight recovery)',
    },
  },
  cnn: {
    id: 'cnn',
    label: { zh: 'CNN', en: 'CNN' },
    description: {
      zh: '卷积神经网络架构（卷积核、通道与层级结构密码分析提取等）',
      en: 'Convolutional neural networks (kernel, channel, and hierarchical layer extraction)',
    },
  },
}

export const scenarioOrder: ThreatScenario[] = ['scenario-1', 'scenario-2', 'scenario-3']

export const scenarioMeta: Record<ThreatScenario, ScenarioMeta> = {
  'scenario-1': {
    id: 'scenario-1',
    label: { zh: '场景 1', en: 'Scenario 1' },
    short: { zh: '场景 1', en: 'Scenario 1' },
    subtitle: { zh: '贴近现实 API', en: 'Realistic API' },
  },
  'scenario-2': {
    id: 'scenario-2',
    label: { zh: '场景 2', en: 'Scenario 2' },
    short: { zh: '场景 2', en: 'Scenario 2' },
    subtitle: { zh: '强输入 + 输出分数', en: 'Strong Input + Logits' },
  },
  'scenario-3': {
    id: 'scenario-3',
    label: { zh: '场景 3', en: 'Scenario 3' },
    short: { zh: '场景 3', en: 'Scenario 3' },
    subtitle: { zh: '强输入 + 内部输出', en: 'Strong Input + Internal Rep.' },
  },
}

const PAPER_URL = 'https://arxiv.org/abs/2403.06634'
const SOURCE = 'Carlini et al. · ICML 2024'
const SOURCE_SHORT = 'CPC+24'

const GEMMA_CATALOG_BASE =
  'https://github.com/CangXiXi/cipherextract/blob/main/catalog/gemma-attacks/scenarios'
const GEMMA_SOURCE = 'Gemma Attacks Catalog (Scenario 1)'

export const extractionResults: ExtractionResult[] = [
  {
    id: 'pythia-14b-hidden-dimension',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Pythia-1.4B',
    title: {
      zh: 'Pythia-1.4B 隐层维度精确恢复',
      en: 'Exact hidden-dimension recovery for Pythia-1.4B',
    },
    component: { zh: '隐层维度', en: 'Hidden dimension' },
    metric: { zh: 'h = 2048', en: 'h = 2048' },
    condition: { zh: '完整 logit API', en: 'Full-logit API' },
    summary: {
      zh: '利用输出 logit 矩阵的低秩结构，在查询数略多于 2048 后观察到清晰的奇异值间隔，从而恢复模型隐层维度。',
      en: 'The low-rank structure of output logits reveals a sharp singular-value gap after slightly more than 2,048 queries, recovering the model’s hidden dimension.',
    },
    evidence: {
      zh: [
        '论文图 1 报告：获得略多于 2048 个完整 logit 向量即可识别隐层维度。',
        '恢复目标为模型结构参数，而不是任务蒸馏或近似功能复制。',
      ],
      en: [
        'Figure 1 reports that slightly more than 2,048 full logit vectors identify the hidden dimension.',
        'The target is an architectural parameter, not task distillation or approximate functional cloning.',
      ],
    },
    source: SOURCE,
    sourceShort: SOURCE_SHORT,
    paperUrl: PAPER_URL,
  },
  {
    id: 'gpt2-small-effective-dimension',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'GPT-2 Small',
    title: {
      zh: 'GPT-2 Small 有效隐层维度识别',
      en: 'Effective hidden-dimension identification for GPT-2 Small',
    },
    component: { zh: '有效隐层维度', en: 'Effective hidden dimension' },
    metric: { zh: 'h_eff = 757 / 768', en: 'hₑff = 757 / 768' },
    condition: { zh: 'SVD 数值秩分析', en: 'SVD numerical-rank analysis' },
    summary: {
      zh: '对 GPT-2 Small 的 logit 输出进行数值秩分析，恢复出 757 的有效维度；论文附录将其解释为模型实际有效秩低于名义隐层宽度 768。',
      en: 'Numerical-rank analysis recovers an effective dimension of 757. The paper’s appendix explains this as an effective rank below the nominal hidden width of 768.',
    },
    evidence: {
      zh: [
        '论文第 4.1 节明确报告 GPT-2 Small 的恢复结果为 757，而名义维度为 768。',
        '该条目用于展示“名义维度”和“可观测有效维度”的区别。',
      ],
      en: [
        'Section 4.1 reports a recovered dimension of 757 for GPT-2 Small, versus a nominal width of 768.',
        'This entry illustrates the distinction between nominal width and observable effective dimension.',
      ],
    },
    source: SOURCE,
    sourceShort: SOURCE_SHORT,
    paperUrl: PAPER_URL,
  },
  {
    id: 'ada-output-projection',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'OpenAI ada',
    title: {
      zh: 'OpenAI ada 输出投影矩阵提取',
      en: 'Output-projection extraction for OpenAI ada',
    },
    component: { zh: '输出投影矩阵', en: 'Output projection matrix' },
    metric: { zh: 'h = 1024', en: 'h = 1024' },
    condition: { zh: 'Top-5 logprobs + logit bias', en: 'Top-5 logprobs + logit bias' },
    summary: {
      zh: '通过典型的黑盒 API 能力恢复完整输出投影矩阵（至多相差对称变换），并首次确认 ada 的隐层维度为 1024。',
      en: 'Typical black-box API access recovers the full output projection matrix up to symmetries and confirms ada’s hidden dimension as 1024 for the first time.',
    },
    evidence: {
      zh: [
        '论文摘要与第 7.2 节报告了完整投影矩阵恢复，并在对齐后测得权重误差小于 7 × 10⁻⁴。',
        'ada 与 babbage 的完整矩阵提取总成本低于 20 美元；实验获得服务方事先许可。',
      ],
      en: [
        'The abstract and Section 7.2 report full matrix recovery with aligned weight error below 7 × 10⁻⁴.',
        'Full extraction for ada and babbage cost under USD 20 in total and was run with prior provider approval.',
      ],
    },
    source: SOURCE,
    sourceShort: SOURCE_SHORT,
    paperUrl: PAPER_URL,
  },
  {
    id: 'babbage-output-projection',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'OpenAI babbage',
    title: {
      zh: 'OpenAI babbage 输出投影矩阵提取',
      en: 'Output-projection extraction for OpenAI babbage',
    },
    component: { zh: '输出投影矩阵', en: 'Output projection matrix' },
    metric: { zh: 'h = 2048', en: 'h = 2048' },
    condition: { zh: '改进的 4-logprob 攻击', en: 'Improved 4-logprob attack' },
    summary: {
      zh: '采用改进的 4-logprob 攻击恢复 babbage 的输出投影矩阵，并首次确认其隐层维度为 2048。',
      en: 'An improved 4-logprob attack recovers babbage’s output projection matrix and confirms its hidden dimension as 2048 for the first time.',
    },
    evidence: {
      zh: [
        '论文报告提取权重与真实权重经仿射对齐后的 RMS 误差小于 7 × 10⁻⁴。',
        '该结果只涉及模型的最后一层，不代表完整模型权重被提取。',
      ],
      en: [
        'The paper reports an RMS error below 7 × 10⁻⁴ after affine alignment with the true weights.',
        'Only the final layer is recovered; this is not an extraction of the complete model weights.',
      ],
    },
    source: SOURCE,
    sourceShort: SOURCE_SHORT,
    paperUrl: PAPER_URL,
  },
  {
    id: 'gpt35-hidden-dimension',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'GPT-3.5-turbo',
    title: {
      zh: 'GPT-3.5-turbo 隐层维度恢复',
      en: 'Hidden-dimension recovery for GPT-3.5-turbo',
    },
    component: { zh: '隐层维度', en: 'Hidden dimension' },
    metric: { zh: '恢复值经确认正确', en: 'Recovered value confirmed' },
    condition: { zh: '实验成本 < 200 美元', en: 'Experiment cost < USD 200' },
    summary: {
      zh: '研究恢复了 gpt-3.5-turbo 的准确隐层维度，并经 OpenAI 确认；具体数值依据负责任披露协议未公开。',
      en: 'The exact hidden dimension of gpt-3.5-turbo was recovered and confirmed by OpenAI; its value was withheld under responsible disclosure.',
    },
    evidence: {
      zh: [
        '论文第 1 节报告该有限形式攻击的成本低于 200 美元。',
        '页面不展示未公开数值，避免将猜测写成研究结论。',
      ],
      en: [
        'Section 1 reports a cost below USD 200 for this limited form of the attack.',
        'The undisclosed value is intentionally not shown or guessed on this page.',
      ],
    },
    source: SOURCE,
    sourceShort: SOURCE_SHORT,
    paperUrl: PAPER_URL,
  },
  {
    id: 'gpt35-projection-estimate',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'estimate',
    model: 'GPT-3.5-turbo',
    title: {
      zh: 'GPT-3.5-turbo 投影矩阵提取成本估算',
      en: 'Estimated output-projection extraction cost for GPT-3.5-turbo',
    },
    component: { zh: '输出投影矩阵', en: 'Output projection matrix' },
    metric: { zh: '预计 < 2,000 美元', en: 'Estimated < USD 2,000' },
    condition: { zh: '成本估算 · 未实施', en: 'Cost estimate · not run' },
    summary: {
      zh: '论文依据恢复规模与查询成本估算完整投影矩阵的提取费用低于 2,000 美元。该条目是估算，不是完整矩阵提取实验。',
      en: 'The paper estimates a full projection-matrix extraction cost below USD 2,000. This is an estimate, not a completed full-matrix extraction.',
    },
    evidence: {
      zh: [
        '论文摘要明确将低于 2,000 美元表述为查询成本估算。',
        '网站以“成本估算”标签区分理论外推和实际完成实验。',
      ],
      en: [
        'The abstract explicitly describes the sub-USD-2,000 figure as an estimated query cost.',
        'A cost-estimate label separates extrapolation from completed experiments.',
      ],
    },
    source: SOURCE,
    sourceShort: SOURCE_SHORT,
    paperUrl: PAPER_URL,
  },
  {
    id: 'logprob-free-logit-recovery',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Black-box LLM API',
    title: {
      zh: '无 logprob 条件下的 logit 重建',
      en: 'Logit reconstruction without logprob access',
    },
    component: { zh: 'Logit 向量', en: 'Logit vector' },
    metric: { zh: '18 bit 精度', en: '18-bit precision' },
    condition: { zh: '3.7 次查询 / logit', en: '3.7 queries / logit' },
    summary: {
      zh: '在 API 不直接提供 logprobs、但允许 logit bias 的条件下，利用二分搜索思想重建 logit，并评估恢复精度与摊销查询成本。',
      en: 'Without direct logprob access, but with logit bias available, binary-search techniques reconstruct logits and measure recovery precision and amortized query cost.',
    },
    evidence: {
      zh: [
        '论文第 7.1 节报告最强 logprob-free 攻击达到 18 bit 精度。',
        '报告的平均成本为每个 logit 约 3.7 次查询。',
      ],
      en: [
        'Section 7.1 reports 18-bit precision for the strongest logprob-free attack.',
        'The reported average cost is approximately 3.7 queries per logit.',
      ],
    },
    source: SOURCE,
    sourceShort: SOURCE_SHORT,
    paperUrl: PAPER_URL,
  },
  {
    id: 'gemma-s01-linear-head',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 1-style (2/32, 6/128)',
    title: {
      zh: 'S01：Gemma 1 线性词表输出头子空间与宽度恢复',
      en: 'S01: Gemma 1-Style Linear Vocabulary-Head Subspace & Width Recovery',
    },
    component: { zh: '输出头子空间与宽度', en: 'Head subspace & width' },
    metric: { zh: 'e_align = 5.76e-10 (d̂ = 128)', en: 'e_align = 5.76e-10 (d̂ = 128)' },
    condition: { zh: '纯黑盒 · 全词表分数 (n = 288)', en: 'Pure Black-Box · full vocab scores (n = 288)' },
    summary: {
      zh: '对无软截断共享输出头的 Gemma 1 原型进行零偏置离散查询，利用中心化 SVD 精确恢复词表头子空间（至多差 GL(d)）与隐层宽度 d = 128。',
      en: 'Zero-bias discrete queries on uncapped Gemma 1 prototypes recover the centered vocabulary-head subspace up to GL(d) and configured width d = 128 via centered SVD.',
    },
    evidence: {
      zh: [
        '6/128 (V=512, n=288) 下：8 位小数原始 logit 为 5.76e-10，logp 为 5.77e-10，FP64 概率达 2.22e-15。',
        '奇异值间隔 > 10⁸，盲测精确识别宽度 d̂ = 128（GeGLU 主实验与 SiLU 对照一致）。',
      ],
      en: [
        'On 6/128 (V=512, n=288): 8-dec raw logits reach 5.76e-10, 8-dec logp 5.77e-10, and FP64 probabilities 2.22e-15.',
        'Singular-value gaps exceed 10⁸, blindly identifying d̂ = 128 across GeGLU and SiLU controls.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S01',
    paperUrl: `${GEMMA_CATALOG_BASE}/S01_gemma1_linear_head.md`,
  },
  {
    id: 'gemma-s02-rmsnorm-gauge',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 1-style (2/32, unit gains)',
    title: {
      zh: 'S02：Gemma 1 Final-RMSNorm 二次规范固定（GL(d) → O(d)）',
      en: 'S02: Gemma 1-Style Final-RMSNorm Quadratic Gauge Fixing',
    },
    component: { zh: 'RMSNorm 规范固定有效头', en: 'Gauge-fixed effective head' },
    metric: { zh: 'Procrustes 0.223 → 4.83e-7', en: 'Procrustes 0.223 → 4.83e-7' },
    condition: { zh: '纯黑盒 · n = 1,024 (> d(d+1)/2)', en: 'Pure Black-Box · n = 1,024 (> d(d+1)/2)' },
    summary: {
      zh: '利用 Final-RMSNorm 的二次范数约束，通过 n ≥ d(d+1)/2 次离散查询将输出头恢复的不确定性从一般线性群 GL(d) 收紧到正交群 O(d)。',
      en: 'Exploiting the Final-RMSNorm quadratic constraint with n ≥ d(d+1)/2 zero-bias queries tightens effective-head ambiguity from GL(d) to orthogonal O(d).',
    },
    evidence: {
      zh: [
        '正交加缩放 Procrustes 残差：原始 logit 从 0.223 降至 4.83e-7，logp 从 0.224 降至 4.85e-7。',
        '单位增益下可恢复原始行几何；非均匀增益时仅确定有效头 E_eff mod O(d)，原始 E Eᵀ 仍不可辨识。',
      ],
      en: [
        'Orthogonal-plus-scale Procrustes residual drops from 0.223 to 4.83e-7 (raw logits) and 0.224 to 4.85e-7 (logp).',
        'Recovers raw row geometry under equal gains; under unequal gains, raw E Eᵀ remains undetermined.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S02',
    paperUrl: `${GEMMA_CATALOG_BASE}/S02_gemma1_rmsnorm_gauge_fixing.md`,
  },
  {
    id: 'gemma-s03-abs-capped-logits',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 2-style (4/32, 6/128, c=30)',
    title: {
      zh: 'S03：Gemma 2 绝对软截断 Logit 直接反演',
      en: 'S03: Gemma 2-Style Absolute Soft-Capped Logits Direct Inversion',
    },
    component: { zh: '截断前输出头子空间', en: 'Pre-cap head subspace' },
    metric: { zh: 'e_align ∈ [5.92, 5.96]e-10', en: 'e_align ∈ [5.92, 5.96]e-10' },
    condition: { zh: '纯黑盒 · 全词表绝对截断 logit (4 seeds)', en: 'Pure Black-Box · full abs. capped logits (4 seeds)' },
    summary: {
      zh: '在已知软截断常数 c = 30 且接口返回 softmax 前的绝对截断 logit 时，逐元素应用 arctanh 直接还原截断前线性子空间。',
      en: 'With public cap c = 30 and full absolute soft-capped logits prior to softmax, pointwise arctanh directly recovers the pre-cap linear subspace.',
    },
    evidence: {
      zh: [
        'd = 32 达到 e_align = 6.30e-10；d = 128（4 个随机种子）达到 e_align ∈ [5.92, 5.96]e-10，e_test ∈ [7.88, 8.09]e-10。',
        '0% 原始 logit 超出截断阈值 c = 30，最差局部放大因子 cosh² ≈ 2.00。',
      ],
      en: [
        'Reaches e_align = 6.30e-10 at d = 32 and [5.92, 5.96]e-10 (e_test ∈ [7.88, 8.09]e-10) across 4 seeds at d = 128.',
        '0% of raw logits exceed c = 30, with worst-case cosh² ≈ 2.00.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S03',
    paperUrl: `${GEMMA_CATALOG_BASE}/S03_gemma2_abs_capped_logits.md`,
  },
  {
    id: 'gemma-s04-full-normalized-scores',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 2-style (4/32, 6/128, c=30)',
    title: {
      zh: 'S04：Gemma 2 全词表归一化分数交替细化（Algorithm 1）',
      en: 'S04: Gemma 2-Style Full Normalized Scores Alternating Refinement',
    },
    component: { zh: '截断前子空间与归一化偏移', en: 'Pre-cap subspace & log-normalizers' },
    metric: { zh: 'd=32: 4.63e-9 / d=128: 3.95e-5', en: 'd=32: 4.63e-9 / d=128: 3.95e-5' },
    condition: { zh: '纯黑盒 · 全词表 8-dec logp (无偏置)', en: 'Pure Black-Box · full 8-dec logp (zero bias)' },
    summary: {
      zh: '仅观测经 softmax 归一化后的全词表 logp（每条前缀的对数归一化常数未知）时，使用 Algorithm 1 交替估计偏移量与截断前低秩子空间。',
      en: 'From zero-bias full normalized logp where per-prefix log-normalizers are unknown, Algorithm 1 jointly refines offsets and the pre-cap low-rank subspace.',
    },
    evidence: {
      zh: [
        '直接线性 SVD 退化至 [2.08, 2.14]e-2；Algorithm 1 在 d = 32 降至 4.63e-9。',
        'd = 128 固定盒 [-17.5, 17.5] 停留在 [3.94, 4.78]e-3，改用逐前缀精确可行区间后误差骤降 102× 至 3.95e-5（第 12 轮仍在下降）。',
      ],
      en: [
        'Direct linear SVD degrades to [2.08, 2.14]e-2; Algorithm 1 achieves 4.63e-9 at d = 32.',
        'At d = 128, fixed-box [-17.5, 17.5] plateaus at [3.94, 4.78]e-3, while exact feasible intervals drop error 102× to 3.95e-5 at round 12.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S04',
    paperUrl: `${GEMMA_CATALOG_BASE}/S04_gemma2_full_normalized_scores.md`,
  },
  {
    id: 'gemma-s05-topk-pre-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 2-style (4/32, 6/128, 4 seeds)',
    title: {
      zh: 'S05：Gemma 2 Top-5 Logp + 截断前 Bias 三偏置反演',
      en: 'S05: Gemma 2-Style Top-5 Logp + Pre-Cap Bias Three-Bias Inversion',
    },
    component: { zh: '逐项绝对原始 Logit 与子空间', en: 'Absolute raw logits & subspace' },
    metric: { zh: 'd=128: (5.43–5.51)e-9', en: 'd=128: (5.43–5.51)e-9' },
    condition: { zh: '增强黑盒 · 111.7k 次查询 (d=128)', en: 'Enhanced Black-Box · 111.7k queries (d=128)' },
    summary: {
      zh: '在仅返回截断 Top-5 logp 且允许截断前 logit_bias 的接口下，利用三偏置全局单射性（Theorem 1(b)）逐项恢复绝对原始 logit 并重建子空间。',
      en: 'Under Top-5 logp with pre-cap logit_bias, global three-bias injectivity (Theorem 1(b)) recovers entrywise absolute raw logits, pre-cap subspace, and width.',
    },
    evidence: {
      zh: [
        '覆盖失败率为 0 且盲测宽度精确 d̂ = d；d = 32（8,000 次查询）达到 (6.17–6.45)e-9。',
        'd = 128（111,744 次查询）达到 (5.43–5.51)e-9，留出测试最大误差 e_test = 7.39e-9。',
      ],
      en: [
        'Zero coverage failures with exact blind width d̂ = d; d = 32 (8,000 queries) achieves (6.17–6.45)e-9.',
        'At d = 128 (111,744 queries), e_align is (5.43–5.51)e-9 with max held-out e_test = 7.39e-9.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S05',
    paperUrl: `${GEMMA_CATALOG_BASE}/S05_gemma2_topk_pre_cap_bias.md`,
  },
  {
    id: 'gemma-s06-top1-pre-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 2-style (4/32, 6/128, 4 seeds)',
    title: {
      zh: 'S06：Gemma 2 Top-1 ID + 截断前 Bias 获胜阈值二分搜索',
      en: 'S06: Gemma 2-Style Top-1 ID + Pre-Cap Bias Winning-Threshold Bisection',
    },
    component: { zh: '相对原始 Logit 与子空间', en: 'Relative raw logits & subspace' },
    metric: { zh: 'd=128: (3.49–3.50)e-9', en: 'd=128: (3.49–3.50)e-9' },
    condition: { zh: '增强黑盒 · 4.42M 次查询 (无需知晓 c)', en: 'Enhanced Black-Box · 4.42M queries (c-free)' },
    summary: {
      zh: '仅返回确定性 Top-1 token ID 且支持截断前 logit_bias 时，仅依赖软截断函数严格单调性（甚至无需知道 c），经二分搜索实现所有受限 API 中最高精度恢复。',
      en: 'With only Top-1 token IDs and pre-cap logit_bias (without even knowing c), bisection exploits monotonicity of g_c to achieve the tightest recovery among restricted APIs.',
    },
    evidence: {
      zh: [
        'd = 32（284,560 次查询）达到 (8.29–8.52)e-9；d = 128（4,415,328 次查询）达到 (3.49–3.50)e-9（最大 e_test = 4.74e-9）。',
        '证明在截断前偏置下，即便完全隐藏概率值仅返回 Top-1，仍可实现 10⁻⁹ 级恢复。',
      ],
      en: [
        'Reaches (8.29–8.52)e-9 at d = 32 (284,560 queries) and (3.49–3.50)e-9 at d = 128 (4,415,328 queries; max e_test = 4.74e-9).',
        'Shows pre-cap bias enables ~10⁻⁹ recovery even from hard Top-1 outputs without knowing c.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S06',
    paperUrl: `${GEMMA_CATALOG_BASE}/S06_gemma2_top1_pre_cap_bias.md`,
  },
  {
    id: 'gemma-s07-topk-post-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 2-style (4/32, 6/128, 4 seeds)',
    title: {
      zh: 'S07：Gemma 2 Top-5 Logp + 截断后 Bias 隐参考细化',
      en: 'S07: Gemma 2-Style Top-5 Logp + Post-Cap Bias Latent-Reference Refinement',
    },
    component: { zh: '截断前输出头子空间', en: 'Pre-cap head subspace' },
    metric: { zh: 'd=128: (1.97–5.52)e-5', en: 'd=128: (1.97–5.52)e-5' },
    condition: { zh: '增强黑盒 · 37.2k 次查询 (S05 的 1/3)', en: 'Enhanced Black-Box · 37.2k queries (1/3 of S05)' },
    summary: {
      zh: '在截断后施加 logit_bias 的 Top-5 接口中，先通过单轮提升恢复截断后相对分数，再经 16 轮精确区间隐参考细化重建截断前子空间。',
      en: 'With post-cap logit_bias and Top-5 logp, a single promotion pass recovers capped relative scores followed by 16-round exact-interval latent-reference refinement.',
    },
    evidence: {
      zh: [
        '查询数仅为 S05 的 1/3：d = 32（2,640 次查询）达 4.00e-7–2.40e-6；d = 128（37,152 次查询）达 (1.97–5.52)e-5。',
        '与配对的截断前偏置（S05）相比精度放宽 47–10,000×，揭示 bias 施加位置比返回长度更具决定性。',
      ],
      en: [
        'Uses 1/3 the queries of S05: 4.00e-7–2.40e-6 at d = 32 (2,640 queries) and (1.97–5.52)e-5 at d = 128 (37,152 queries).',
        '47–10,000× looser than paired pre-cap bias (S05), proving bias placement dominates output length.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S07',
    paperUrl: `${GEMMA_CATALOG_BASE}/S07_gemma2_topk_post_cap_bias.md`,
  },
  {
    id: 'gemma-s08-top1-post-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 2-style (4/32, 6/128, 4 seeds)',
    title: {
      zh: 'S08：Gemma 2 Top-1 ID + 截断后 Bias 二分与细化',
      en: 'S08: Gemma 2-Style Top-1 ID + Post-Cap Bias Bisection & Refinement',
    },
    component: { zh: '截断前输出头子空间', en: 'Pre-cap head subspace' },
    metric: { zh: '与 S07 精度一致 (119× 查询)', en: 'Matches S07 accuracy (119× queries)' },
    condition: { zh: '增强黑盒 · 4.42M 次查询 (d=128)', en: 'Enhanced Black-Box · 4.42M queries (d=128)' },
    summary: {
      zh: '在仅返回 Top-1 ID 且支持截断后 logit_bias 的接口下，通过二分搜索获得与 S07 相同的截断后相对分数，再执行相同 16 轮细化。',
      en: 'Under Top-1 ID with post-cap logit_bias, bisection recovers the exact same capped relative scores as S07 before running identical 16-round refinement.',
    },
    evidence: {
      zh: [
        'd = 32 达到 4.00e-7–2.40e-6，d = 128 达到 (1.97–5.52)e-5（最大 e_test = 6.71e-5），几乎逐位复现 S07。',
        '实证验证 Theorem 1(c) 等价性，仅需付出 119× 的逻辑查询成本（d = 128 下 4,415,328 次调用）。',
      ],
      en: [
        'Matches S07 nearly bit-for-bit (4.00e-7–2.40e-6 at d = 32; (1.97–5.52)e-5 at d = 128; max e_test = 6.71e-5).',
        'Confirms Theorem 1(c) equivalence at 119× logical query volume (4,415,328 calls at d = 128).',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S08',
    paperUrl: `${GEMMA_CATALOG_BASE}/S08_gemma2_top1_post_cap_bias.md`,
  },
  {
    id: 'gemma-s09-gemma3-prototype',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 3-style (6/32, 5:1 SWA, QK-Norm)',
    title: {
      zh: 'S09：Gemma 3 原型文本词表输出头恢复',
      en: 'S09: Gemma 3-Style Prototype Text Vocabulary-Head Recovery',
    },
    component: { zh: '输出头子空间', en: 'Vocabulary-head subspace' },
    metric: { zh: 'e_align = 5.93e-10', en: 'e_align = 5.93e-10' },
    condition: { zh: '纯黑盒 · 无截断全词表 8-dec logp', en: 'Pure Black-Box · uncapped full 8-dec logp' },
    summary: {
      zh: '在包含 5:1 局部滑动窗口/全局注意力与 QK-Norm 的 Gemma 3 文本原型上验证无截断全词表 logp 下的线性输出头提取。',
      en: 'Evaluates uncapped full-vocabulary 8-dec logp head extraction on a Gemma 3-style prototype combining 5:1 sliding-window/global attention and QK-Norm.',
    },
    evidence: {
      zh: [
        'GeGLU 主原型达到 e_align = 5.93e-10。',
        '表明 5:1 滑动窗口注意力与 QK-Normalization 不会阻碍终端线性词表头的黑盒提取。',
      ],
      en: [
        'Achieves e_align = 5.93e-10 on the GeGLU prototype.',
        'Demonstrates that 5:1 sliding-window attention and QK-Norm do not impede linear head extraction.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S09',
    paperUrl: `${GEMMA_CATALOG_BASE}/S09_gemma3_prototype_text_head.md`,
  },
  {
    id: 'gemma-s10-gemma3-270m-real',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'google/gemma-3-270m (18/640, V=262k)',
    title: {
      zh: 'S10：真实开源权重 gemma-3-270m 分块 Gram 恢复与精度消融',
      en: 'S10: Real google/gemma-3-270m Blocked-Gram Recovery & Precision Ablation',
    },
    component: { zh: '生产级词表头子空间与宽度', en: 'Production head subspace & width' },
    metric: { zh: 'FP64 2.7e-14 / 8-dec 7.86e-10 / BF16 99.94%', en: 'FP64 2.7e-14 / 8-dec 7.86e-10 / BF16 99.94%' },
    condition: { zh: '纯黑盒 · n = 768 训练 + 128 测试 (CPU 255s)', en: 'Pure Black-Box · n = 768 train + 128 test (255s CPU)' },
    summary: {
      zh: '在真实预训练 google/gemma-3-270m（2.68 亿参数、词表 V = 262,144、真实 RMSNorm 增益跨度 1,605×）上使用分块 Gram 恢复子空间，并系统刻画 FP64 / 8-dec / FP32 / BF16 输出精度边界。',
      en: 'Applies scalable blocked-Gram recovery to official google/gemma-3-270m (V = 262,144, 1,605× gain spread) and characterizes FP64, 8-dec, FP32, and BF16 output precision boundaries.',
    },
    evidence: {
      zh: [
        '避开 ~512 GiB 显式投影矩阵，单机 CPU 255 秒端到端完成；FP64 达 2.71–2.83e-14，8-dec 达 7.86e-10，FP32 达 1.30e-7（均盲测 d̂ = 640）。',
        'BF16 logp 仍保持 d̂ = 640（gap 2.39，保留 99.94% 能量）；BF16 原始 logit 破坏盲测宽度（d̂ = 2），但定秩投影仍捕获 99.83% 能量。',
      ],
      en: [
        'Runs in 255s on CPU without a ~512 GiB projector: FP64 2.71–2.83e-14, 8-dec 7.86e-10, FP32 1.30e-7 (all blindly select d̂ = 640).',
        'BF16 logp preserves d̂ = 640 (gap 2.39, 99.94% energy); BF16 raw breaks blind width (d̂ = 2) yet fixed-rank still captures 99.83% energy.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S10',
    paperUrl: `${GEMMA_CATALOG_BASE}/S10_gemma3_270m_real_checkpoint_head.md`,
  },
  {
    id: 'gemma-s11-gemma3n-matformer',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 3n-style MatFormer (L=1–6, m=32/40)',
    title: {
      zh: 'S11：Gemma 3n MatFormer 单层外通道隔离与多层遮蔽边界',
      en: 'S11: Gemma 3n-Style MatFormer Single-Layer Isolation & Multilayer Masking',
    },
    component: { zh: '输出头与外通道投影子空间', en: 'Head & outer-channel subspace' },
    metric: { zh: 'Head 5.91e-10 / L=1 2.64e-8 / L≥2 0.52–0.76', en: 'Head 5.91e-10 / L=1 2.64e-8 / L≥2 0.52–0.76' },
    condition: { zh: '配对宽/窄弹性推理查询 + 诊断边界', en: 'Paired wide/narrow queries + diagnostic boundary' },
    summary: {
      zh: '利用 MatFormer 宽/窄弹性 FFN 配置的配对差分，在单层（L=1）下借交替 β 消元精确分离 8 个外通道子空间，同时揭示多层全局切换（L ≥ 2）下的雅可比扩散遮蔽效应。',
      en: 'Paired wide/narrow MatFormer queries isolate the 8 outer FFN channels at L=1 via alternating β-elimination, while documenting Jacobian-spreading masking for global L ≥ 2 switching.',
    },
    evidence: {
      zh: [
        '单配置输出头达 5.91e-10；L = 1 下 30 轮交替 β 消元将外通道残差从朴素 SVD 的 7.25e-2 降至 2.64e-8。',
        '多层全局切换（L = 2, 3, 6）残差升至 0.515 / 0.546 / 0.755，而仅切换末层的诊断对照可恢复至 2.50e-8–5.96e-6。',
      ],
      en: [
        'Single-config head reaches 5.91e-10; at L = 1, 30-round alternating β-elimination drops outer-channel error from 7.25e-2 to 2.64e-8.',
        'Global multilayer switching (L = 2, 3, 6) raises residuals to 0.515–0.755, whereas a final-layer-only diagnostic restores 2.50e-8–5.96e-6.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S11',
    paperUrl: `${GEMMA_CATALOG_BASE}/S11_gemma3n_matformer_single_and_multilayer.md`,
  },
  {
    id: 'gemma-s12-gemma4e-quantized',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 4 E-style (2/32, synthetic int4)',
    title: {
      zh: 'S12：Gemma 4 E 均匀 4-Bit 量化嵌入格点吸附诊断',
      en: 'S12: Gemma 4 E-Style Uniform 4-Bit Quantized Embedding Snapping',
    },
    component: { zh: '未中心化子空间与 4-bit 格点', en: 'Uncentered subspace & 4-bit lattice' },
    metric: { zh: '最大预舍入误差 8.22e-4 (100% 匹配)', en: 'Max pre-round error 8.22e-4 (100% match)' },
    condition: { zh: '纯黑盒 2–5 位小数 + 真值对齐诊断', en: 'Pure Black-Box 2–5 dec + oracle alignment diag.' },
    summary: {
      zh: '评估 4-bit 均匀量化共享嵌入（步长 Δ ≈ 0.129）在低精度输出下的格点吸附边界：观测噪声远小于 Δ/2，但未知旋转矩阵 G/Q 仍构成盲吸附障碍。',
      en: 'Evaluates 4-bit uniform lattice snapping (Δ ≈ 0.129): observation noise stays far below Δ/2 even at 2 decimals, while unknown GL(d)/O(d) rotation blocks blind snapping.',
    },
    evidence: {
      zh: [
        '仅 2 位小数绝对原始 logit 即可将最大预舍入误差控制在 8.22e-4 << Δ/2 ≈ 0.064，在真值基对齐下 2–5 位小数均达 100% 精确还原。',
        '无真值对齐时，未知 GL(d) 或残余 O(d) 旋转会使格点脱离网格，明确界定当前盲攻击障碍。',
      ],
      en: [
        'Even 2-dec raw logits cap max pre-rounding error at 8.22e-4 << Δ/2 ≈ 0.064, yielding 100% exact match under oracle alignment.',
        'Without oracle alignment, unknown G ∈ GL(d) or Q ∈ O(d) rotates entries off-grid, blocking blind lattice recovery.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S12',
    paperUrl: `${GEMMA_CATALOG_BASE}/S12_gemma4E_4bit_quantized_snapping.md`,
  },
  {
    id: 'gemma-s13-gemma4-moe',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'Gemma 4 MoE-style (2/16, Top-2 of 6)',
    title: {
      zh: 'S13：Gemma 4 MoE 共享输出头与离散单 Token 路由切换探测',
      en: 'S13: Gemma 4 MoE-Style Shared Head & Discrete Single-Token Switch Probes',
    },
    component: { zh: '共享输出头与路由切换探测', en: 'Shared head & routing probes' },
    metric: { zh: 'Head 6.16e-10 / AUROC 0.598–0.733', en: 'Head 6.16e-10 / AUROC 0.598–0.733' },
    condition: { zh: '纯黑盒 · 1,000 次单 token 替换/位置', en: 'Pure Black-Box · 1,000 single-token probes/pos' },
    summary: {
      zh: '在 Top-2/6 稀疏 MoE 原型上验证共享输出头提取与离散单 token 替换引起的路由切换判别能力，给出路由超平面无法仅靠离散查询拟合的实证负边界。',
      en: 'Tests shared-head extraction and single-token substitution routing-switch probes on a Top-2-of-6 MoE prototype, establishing an empirical negative boundary on hyperplane fitting.',
    },
    evidence: {
      zh: [
        '共享词表头干净恢复至 e_align = 6.16e-10。',
        '路由切换检测 AUROC 强依赖位置：原始 ||Δz||₂ 为 0.598 (t=5)、0.733 (t=3)、0.675 (t=0)；真值归一化为 0.520 / 0.689 / 0.666，未恢复路由超平面。',
      ],
      en: [
        'Shared vocabulary head recovers cleanly to e_align = 6.16e-10.',
        'Switch AUROC is strongly position-dependent (0.598–0.733 raw; 0.520–0.689 truth-normalized), with zero routing hyperplanes recovered.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S13',
    paperUrl: `${GEMMA_CATALOG_BASE}/S13_gemma4_moe_head_and_discrete_probes.md`,
  },
  {
    id: 'gemma-s14-recurrentgemma-rglru',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'RecurrentGemma RG-LRU (1-layer, d=16 / d=4)',
    title: {
      zh: 'S14：RecurrentGemma 独立 RG-LRU 输出头与衰减谱恢复',
      en: 'S14: RecurrentGemma-Style RG-LRU Head & Decay-Spectrum Recovery',
    },
    component: { zh: '输出头与循环衰减谱 spec(A_q)', en: 'Head & decay spectrum spec(A_q)' },
    metric: { zh: 'd=16 Head 5.41e-10 / d=4 谱误差 2.66e-6', en: 'd=16 Head 5.41e-10 / d=4 spec err 2.66e-6' },
    condition: { zh: '增强黑盒 · 多上下文重复填充多步绝对 logit', en: 'Enhanced Black-Box · multi-ctx multi-step abs. logits' },
    summary: {
      zh: '针对单层无注意力交错的 RG-LRU 原型，先借 RMSNorm 规范固定恢复 E mod O(d)，再通过四上下文联合非线性最小二乘恢复相似不变的逐坐标衰减谱。',
      en: 'On standalone 1-layer RG-LRU prototypes, Stage 1 gauge fixing recovers E mod O(d) and Stage 2 four-context nonlinear least squares recovers coordinatewise decay spectra.',
    },
    evidence: {
      zh: [
        'd = 16 输出头达 5.41e-10；d = 4 下规范固定达 6.21e-7，4 上下文联合拟合达到 2.66e-6 最大绝对谱误差。',
        '单上下文拟合在跨上下文泛化时产生 0.247–0.271 误差；O(M_tr d⁵ + d⁶) 代价限制其直接扩展至更大 d。',
      ],
      en: [
        'Reaches 5.41e-10 head error at d = 16; at d = 4, gauge fixing (6.21e-7) plus 4-context joint fit achieves 2.66e-6 max absolute spectral error.',
        'Single-context fitting incurs 0.247–0.271 cross-context error; O(M_tr d⁵ + d⁶) scaling bounds larger d.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S14',
    paperUrl: `${GEMMA_CATALOG_BASE}/S14_recurrentgemma_head_and_decay_spectrum.md`,
  },
  {
    id: 'gemma-s15-paligemma2-prefix',
    category: 'prefix-decoder',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'PaliGemma 2-style (4/32, 2-pos prefix)',
    title: {
      zh: 'S15：PaliGemma 2 双向前缀掩码软截断输出头恢复',
      en: 'S15: PaliGemma 2-Style Bidirectional Prefix Soft-Capped Head Recovery',
    },
    component: { zh: '截断前输出头子空间', en: 'Pre-cap head subspace' },
    metric: { zh: 'e_align = 6.33e-10', en: 'e_align = 6.33e-10' },
    condition: { zh: '纯黑盒 · 离散纯文本查询 (c=30 绝对截断 logit)', en: 'Pure Black-Box · text-only prompts (c=30 capped logits)' },
    summary: {
      zh: '在具备 2 位双向 PREFIX 掩码与因果后缀掩码、采用 Gemma 2 软截断（c = 30）的 PaliGemma 2 文本原型上，验证逐点 arctanh 反演可原样迁移。',
      en: 'On a PaliGemma 2-style prefix-decoder prototype (2-pos bidirectional prefix + causal suffix, c = 30 soft cap), pointwise arctanh inversion transfers verbatim from Gemma 2.',
    },
    evidence: {
      zh: [
        '仅使用离散文本提示（无需连续图像嵌入），直接恢复截断前中心化词表子空间至 e_align = 6.33e-10。',
        '说明双向前缀注意力不改变终端软截断线性读出结构，Gemma 2 的 Regime I/II 攻击均可直接迁移。',
      ],
      en: [
        'Using discrete text-only prompts (no continuous image embeddings), recovers the pre-cap centered subspace to e_align = 6.33e-10.',
        'Confirms bidirectional prefix masking leaves the terminal soft-capped readout intact for Gemma 2 attack transfer.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S15',
    paperUrl: `${GEMMA_CATALOG_BASE}/S15_paligemma2_bidirectional_prefix_head.md`,
  },
  {
    id: 'gemma-s16-diffusiongemma-schedule',
    category: 'encoder-decoder',
    scenario: 'scenario-1',
    status: 'experiment',
    model: 'DiffusionGemma-style (2/32 dense; 26B MoE ref.)',
    title: {
      zh: 'S16：DiffusionGemma 掩码扩散轨迹 vs. 末位输出头恢复',
      en: 'S16: DiffusionGemma-Style Mask-Schedule Trajectory vs. Last-Position Recovery',
    },
    component: { zh: '共享输出头子空间与调用放大比', en: 'Shared head subspace & call amplification' },
    metric: { zh: '仅 2 次调用达 5.45e-10 (96× 向量放大)', en: '5.45e-10 in 2 calls (96× vector amplification)' },
    condition: { zh: '纯黑盒 · 8 步 × 12 位置轨迹 vs. 64 次末位调用', en: 'Pure Black-Box · 8-step × 12-pos vs. 64 last-pos calls' },
    summary: {
      zh: '对比掩码扩散模型的完整去噪轨迹返回（8 步 × 12 位置 = 96 向量/次）与仅返回末位（1 向量/次），揭示按 HTTP 调用次数限流在多步扩散接口下的严重放大风险。',
      en: 'Compares full 8-step × 12-position denoising schedule responses (96 vectors/call) against last-position responses (1 vector/call) on a DiffusionGemma-style prototype.',
    },
    evidence: {
      zh: [
        '掩码轨迹接口仅需 2 次 API 调用（192 个向量）即达到 e_align = 5.45e-10，而末位单向量接口需 64 次调用达到 8.81e-10。',
        '单次调用向量交付比高达 96×，表明限流策略应按返回分数向量数而非 HTTP 请求数计费。',
      ],
      en: [
        'Mask-schedule trajectory reaches e_align = 5.45e-10 in just 2 API calls (192 vectors), versus 8.81e-10 in 64 last-position calls.',
        'Demonstrates a 96× per-call vector-delivery amplification, motivating vector-based rather than call-based rate limiting.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S16',
    paperUrl: `${GEMMA_CATALOG_BASE}/S16_diffusiongemma_mask_schedule_vs_lastpos.md`,
  },
  {
    id: 'gemma-s17-finetuning-shift',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'theory',
    model: 'Public-Base Fine-Tuned Gemma (Any Tied E₀)',
    title: {
      zh: 'S17：基于公开底座的私有微调增量偏移投影（灰盒精确刻画）',
      en: 'S17: Public-Base Private Fine-Tuning Incremental Shift Projection (Class C)',
    },
    component: { zh: '私有微调增量列空间与盲区', en: 'Fine-tuning shift column space & blind spot' },
    metric: { zh: '0 额外查询精确分离正交增量列空间', en: 'Exact orthogonal shift space (0 extra queries)' },
    condition: { zh: '灰盒 · 已知开源底座 E₀ + 任意 S01–S16 接口', en: 'Grey-Box · known public E₀ + any S01–S16 interface' },
    summary: {
      zh: '针对基于公开开源权重 E₀ 微调的私有共享头模型，给出私有更新 ΔE = E₁ − E₀ 正交补列空间的精确代数刻画，同时证明冻结输出头 LoRA 的不可见盲区。',
      en: 'Gives an exact algebraic characterization of the orthogonal-complement column space of private updates ΔE = E₁ − E₀ relative to a public base E₀, and proves the frozen-head LoRA blind spot.',
    },
    evidence: {
      zh: [
        '无需任何额外 API 查询、仅需 O(Vd²) 离线计算即可分离 col((I_V − Π₀) P ΔE)（不含全局尺度与逐项权重值）。',
        'Proposition 5 证明 S₁ = S₀ 当且仅当 E₁ = E₀G + 1aᵀ，因此冻结输出头的 LoRA 微调对词表头子空间查询完全不可见。',
      ],
      en: [
        'Requires zero extra API queries and O(Vd²) offline computation to isolate col((I_V − Π₀) P ΔE) (without scalar scale or entrywise values).',
        'Proposition 5 proves S₁ = S₀ iff E₁ = E₀G + 1aᵀ, rendering frozen-head LoRA invisible to head-subspace queries.',
      ],
    },
    source: GEMMA_SOURCE,
    sourceShort: 'S17',
    paperUrl: `${GEMMA_CATALOG_BASE}/S17_public_base_finetuning_shift.md`,
  },
]

export const bibtex = `@inproceedings{carlini2024stealing,
  title     = {Stealing Part of a Production Language Model},
  author    = {Carlini, Nicholas and Paleka, Daniel and Dvijotham, Krishnamurthy and others},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  year      = {2024},
  eprint    = {2403.06634},
  archivePrefix = {arXiv}
}`

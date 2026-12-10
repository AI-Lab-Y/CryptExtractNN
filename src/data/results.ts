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
  isRealModel: boolean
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
  articleUrl?: string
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
      zh: '因果自回归解码器架构（如 Gemma 1–4、Pythia、GPT-2、LLaMA/DeepSeek/Baichuan、Qwen2.5 等）',
      en: 'Causal autoregressive decoder architectures (e.g., Gemma 1–4, Pythia, GPT-2, LLaMA/DeepSeek/Baichuan, Qwen2.5)',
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

const GEMMA_CATALOG_BASE =
  'https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/gemma-attacks/scenarios'
const GEMMA_SOURCE = 'Gemma Attacks Catalog (Scenario 1)'
const GEMMA_PAPER_URL = 'https://arxiv.org/abs/2612.04026'

const BERT_CATALOG_BASE =
  'https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/bert-attacks/scenarios'
const BERT_SOURCE = 'BERT Attacks Catalog'

const MULTILAYER_REPORT_URL =
  'https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/multilayer-transformers/README.md'
const MULTILAYER_SOURCE = 'Lin et al. · Cryptology ePrint 2026/3082'
const MULTILAYER_PAPER_URL = 'https://eprint.iacr.org/2026/3082.pdf'

const DEEP_FP64_REPORT_URL =
  'https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/deep-transformers-fp64/README.md'
const DEEP_FP64_SOURCE = 'Lin et al. · arXiv:2612.10685'
const DEEP_FP64_PAPER_URL = 'https://arxiv.org/abs/2612.10685'

const GPT2_FP64_REPORT_URL =
  'https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/gpt2-small-fp64-extraction/README.md'
const GPT2_FP64_SOURCE = 'Tang & Wang · arXiv:2612.10948'
const GPT2_FP64_PAPER_URL = 'https://arxiv.org/abs/2612.10948'

export const extractionResults: ExtractionResult[] = [
  {
    id: 'gemma-s01-linear-head',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 1 style (2/32, 6/128)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s02-rmsnorm-gauge',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 1 style (2/32, unit gains)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s03-abs-capped-logits',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 2 style (4/32, 6/128, c=30)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s04-full-normalized-scores',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 2 style (4/32, 6/128, c=30)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s05-topk-pre-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 2 style (4/32, 6/128, 4 seeds)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s06-top1-pre-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 2 style (4/32, 6/128, 4 seeds)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s07-topk-post-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 2 style (4/32, 6/128, 4 seeds)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s08-top1-post-cap-bias',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 2 style (4/32, 6/128, 4 seeds)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s09-gemma3-prototype',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 3 style (6/32, 5:1 SWA, QK-Norm)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s10-gemma3-270m-real',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: true,
    model: 'google/gemma-3-270m (18L, d=640, V=262k)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s11-gemma3n-matformer',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 3n (MatFormer) style (L=1–6, m=32/40)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s12-gemma4e-quantized',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 4 E (4-bit) style (2/32, synthetic int4)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s13-gemma4-moe',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Gemma 4 MoE style (2/16, Top-2 of 6)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s14-recurrentgemma-rglru',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'RecurrentGemma (RG-LRU) style (1L, d=16 / d=4)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s15-paligemma2-prefix',
    category: 'prefix-decoder',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'PaliGemma 2 style (4/32, 2-pos prefix)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s16-diffusiongemma-schedule',
    category: 'encoder-decoder',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'DiffusionGemma style (2/32 dense; 26B MoE ref.)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'gemma-s17-finetuning-shift',
    category: 'decoder-only',
    scenario: 'scenario-1',
    status: 'theory',
    isRealModel: false,
    model: 'Gemma style (Public-Base Fine-Tuned E₀)',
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
    articleUrl: GEMMA_PAPER_URL,
  },
  {
    id: 'bert-b01-preln-continuous-e2e',
    category: 'encoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    isRealModel: false,
    model: 'Pre-LN BERT style (L=1,2, d=16)',
    title: {
      zh: 'B01：Pre-LN 双向 BERT 连续残差状态端到端主干提取',
      en: 'B01: Pre-LN Bidirectional BERT Continuous Residual-State End-to-End Extraction',
    },
    component: { zh: '完整等效主干参数 (Attn + FFN + 层序)', en: 'Full effective backbone (Attn + FFN + order)' },
    metric: { zh: 'L=1: 2.09e-7 / L=2: 7.25e-7 (参数误差)', en: 'L=1: 2.09e-7 / L=2: 7.25e-7 (param err)' },
    condition: { zh: '连续输入黑盒 FP64 · 查询 Θ(d²q_θ + d³)，受限于 m ≤ d−2', en: 'Continuous FP64 oracle · Θ(d²q_θ + d³) queries, m ≤ d−2' },
    summary: {
      zh: '在允许直接输入任意连续嵌入矩阵并观测核心网络最终 FP64 残差表示（场景 3）的条件下，在中心化坐标下端到端恢复注意力、FFN、子层顺序与常数参数。',
      en: 'Under arbitrary continuous post-embedding inputs and full FP64 final residual outputs (Scenario 3), recovers functionally equivalent attention, FFN, sublayer order, and constants in centered coordinates.',
    },
    evidence: {
      zh: [
        'L=1 (d=16, H=4, d_ff=8) 最大对齐参数误差 2.088e-7、输出误差 5.462e-7；L=2 (d=16, H=2, d_ff=4) 参数误差 7.246e-7、输出误差 1.074e-6。',
        '存在明确边界：硬约束 m = L·d_ff ≤ d−2，时间复杂度 O(d⁷ + H_tot d⁶)，在 L=3、d=20 或 ≥6 头处停滞。',
      ],
      en: [
        'L=1 (d=16, H=4, d_ff=8): max param error 2.088e-7, output 5.462e-7; L=2 (d=16, H=2, d_ff=4): param 7.246e-7, output 1.074e-6.',
        'Explicit failure boundaries: hard cap m = L·d_ff ≤ d−2, O(d⁷ + H_tot d⁶) time, stalling at L=3, d=20, or ≥6 heads.',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B01',
    paperUrl: `${BERT_CATALOG_BASE}/B01_preln_continuous_end_to_end.md`,
  },
  {
    id: 'bert-b02-postln-toy-mlm-head',
    category: 'encoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Post-LN BERT style (2/12, V=32)',
    title: {
      zh: 'B02：Post-LN BERT 离散 Token 仿射 MLM 输出头恢复（K0）',
      en: 'B02: Post-LN BERT Discrete-Token Base Affine MLM Head Recovery (K0)',
    },
    component: { zh: '融合仿射 MLM 输出头与偏移', en: 'Fused affine MLM head & offset' },
    metric: { zh: '对齐误差 1.08–1.85e-15 (秩 12/11)', en: 'Aligned 1.08–1.85e-15 (ranks 12/11)' },
    condition: { zh: '纯离散黑盒 (K0) · N = 64 训练 / 16 测试 (3 seeds)', en: 'Pure Discrete Black-Box (K0) · N = 64 train / 16 test (3 seeds)' },
    summary: {
      zh: '对原始 Post-LN BERT 原型发起离散 [MASK] 提示查询（返回完整 FP64 原始 MLM logit），精确恢复融合仿射头 B = EΓ_m T (mod GL(d−1)) 与偏移补空间。',
      en: 'Pure discrete [MASK] prompts returning full FP64 raw MLM logits recover the fused affine head B = EΓ_m T mod GL(d−1), offset complement, and exact raw/centered ranks (12/11).',
    },
    evidence: {
      zh: [
        '3 个随机种子均精确识别原始秩 12 与中心化秩 11（谱间隔 6.45e12–8.19e13）。',
        '对齐头误差 1.082e-15–1.847e-15，正交偏移误差 4.747e-15–5.519e-15，留出投影残差 3.716e-16–7.329e-16。',
      ],
      en: [
        'Across 3 seeds: exact raw rank 12 and centered rank 11 with spectral gap 6.45e12–8.19e13.',
        'Aligned head error 1.082e-15–1.847e-15, orthogonal offset error 4.747e-15–5.519e-15, held-out residual 3.716e-16–7.329e-16.',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B02',
    paperUrl: `${BERT_CATALOG_BASE}/B02_postln_toy_affine_mlm_head.md`,
  },
  {
    id: 'bert-b03-tiny-real-fp64-raw',
    category: 'encoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: true,
    model: 'google/bert_uncased_L-2_H-128_A-2 (BERT-Tiny)',
    title: {
      zh: 'B03：真实开源 BERT-Tiny FP64 原始 MLM 分数输出头恢复',
      en: 'B03: Real Pretrained BERT-Tiny FP64 Full Raw Scores MLM Head Recovery',
    },
    component: { zh: '复合 MLM 输出头 B (30522×127)', en: 'Composite MLM head B (30522×127)' },
    metric: { zh: '等效误差 4.58e-15 (秩 127/127)', en: 'Equiv. error 4.58e-15 (rank 127/127)' },
    condition: { zh: '纯离散黑盒 · 192 次训练查询 (SVD 1.00s)', en: 'Pure Discrete Black-Box · 192 train queries (1.00s SVD)' },
    summary: {
      zh: '在官方预训练 BERT-Tiny（443 万参数、V = 30,522）上使用 192 条随机离散 [MASK] 提示恢复 30,522×127 复合 MLM 输出头（权重仅事后验证加载）。',
      en: 'Recovers the 30,522×127 composite MLM head B = EΓ_m T mod GL(127) on official google/bert_uncased_L-2_H-128_A-2 from 192 random discrete [MASK] prompts.',
    },
    evidence: {
      zh: [
        '精确识别数值秩 127/127（谱间隔 1.10e11），事后等效误差 4.58e-15，留出相对残差 3.29e-15，偏移补误差 1.29e-13。',
        '训练分数矩阵仅占 44.71 MiB，CPU 瘦 SVD 耗时 1.00 秒（总计 2.93 秒）。',
      ],
      en: [
        'Exact numerical rank 127/127 (spectral gap 1.10e11), equivalence error 4.58e-15, held-out residual 3.29e-15, offset error 1.29e-13.',
        'Training score matrix is 44.71 MiB; CPU thin SVD completes in 1.00 s (2.93 s total).',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B03',
    paperUrl: `${BERT_CATALOG_BASE}/B03_bert_tiny_real_fp64_raw.md`,
  },
  {
    id: 'bert-b04-tiny-real-fp64-probs',
    category: 'encoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: true,
    model: 'google/bert_uncased_L-2_H-128_A-2 (BERT-Tiny)',
    title: {
      zh: 'B04：真实开源 BERT-Tiny FP64 完整概率输出头恢复',
      en: 'B04: Real Pretrained BERT-Tiny FP64 Full Probabilities MLM Head Recovery',
    },
    component: { zh: '词表中心化复合 MLM 头 P_V B', en: 'Vocab-centered MLM head P_V B' },
    metric: { zh: '等效误差 3.31e-15 (秩 127/127)', en: 'Equiv. error 3.31e-15 (rank 127/127)' },
    condition: { zh: '纯离散黑盒 · 192 次查询 (0 概率下溢)', en: 'Pure Discrete Black-Box · 192 queries (0 underflows)' },
    summary: {
      zh: '当 BERT-Tiny 仅返回完整 FP64 概率分布（softmax 抹除每条查询的词表公共常数）时，精确恢复词表中心化复合 MLM 头 P_V B (mod GL(127))。',
      en: 'From complete FP64 probabilities on official BERT-Tiny (where softmax erases per-query vocabulary-common scalars), recovers vocab-centered P_V B mod GL(127).',
    },
    evidence: {
      zh: [
        '精确识别中心化秩 127/127（谱间隔 2.49e11，0 次 FP64 下溢），事后等效误差 3.31e-15，留出残差 3.39e-15。',
        '沿全 1 向量 1_V 的词表公共偏移在概率接口下被严格抹除且不可恢复。',
      ],
      en: [
        'Exact centered rank 127/127 (gap 2.49e11, 0 underflows), equivalence error 3.31e-15, held-out residual 3.39e-15, offset error 1.17e-13.',
        'Vocabulary-common shifts along 1_V are strictly erased by softmax and unrecoverable.',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B04',
    paperUrl: `${BERT_CATALOG_BASE}/B04_bert_tiny_real_fp64_probs.md`,
  },
  {
    id: 'bert-b05-tiny-real-fp32-bf16',
    category: 'encoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: true,
    model: 'google/bert_uncased_L-2_H-128_A-2 (BERT-Tiny)',
    title: {
      zh: 'B05：真实开源 BERT-Tiny FP32 与 BF16 输出精度舍入消融',
      en: 'B05: Real Pretrained BERT-Tiny FP32 & BF16 Output-Precision Rounding Ablation',
    },
    component: { zh: '量化输出下的复合 MLM 头边界', en: 'Quantized-output MLM head boundary' },
    metric: { zh: 'FP32 通过 (4.68e-8) / BF16 泄漏 0.31%', en: 'FP32 PASS (4.68e-8) / BF16 leaks 0.31%' },
    condition: { zh: '纯离散黑盒 · 192 次查询 (定秩 r = 127)', en: 'Pure Discrete Black-Box · 192 queries (fixed rank 127)' },
    summary: {
      zh: '隔离测试 IEEE FP32 与 BF16 输出舍入对 BERT-Tiny 输出头恢复的影响：FP32 通过严格 <1e-6 门槛，BF16 虽破坏谱间隔但仍泄漏 0.31% 近似头。',
      en: 'Isolates IEEE FP32 and BF16 output rounding on BERT-Tiny: FP32 passes the strict <1e-6 bar, while BF16 collapses the spectral gap yet still leaks a 0.31% approximate head.',
    },
    evidence: {
      zh: [
        'FP32 RNE 通过严格阈值（E = 4.68e-8，H = 1.00e-7，谱间隔 1.81e4，偏移误差 4.61e-6）。',
        'BF16 RNE 未通过 <1e-6 门槛（谱间隔塌缩至 1.007），但定秩仍以 E = 3.08e-3（0.31%）、H = 6.27e-3 保留 99.9995% 能量。',
      ],
      en: [
        'FP32 RNE passes (<1e-6): E = 4.68e-8, H = 1.00e-7, spectral gap 1.81e4, offset error 4.61e-6.',
        'BF16 RNE fails <1e-6 (gap collapses to 1.007) yet still leaks E = 3.08e-3 (0.31%), H = 6.27e-3, retaining 99.9995% energy.',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B05',
    paperUrl: `${BERT_CATALOG_BASE}/B05_bert_tiny_real_fp32_bf16_rounding.md`,
  },
  {
    id: 'bert-b06-postln-ffn-bias-update',
    category: 'encoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Post-LN BERT style (2/12, V=32)',
    title: {
      zh: 'B06：Post-LN BERT 冻结底座末层 FFN 偏置更新恢复（K1 灰盒）',
      en: 'B06: Post-LN BERT Frozen-Baseline Final-FFN Bias Update Recovery (K1)',
    },
    component: { zh: '末层 FFN 中心化偏置更新 Pδ', en: 'Centered final-FFN bias update Pδ' },
    metric: { zh: '相对误差 6.31e-15–2.81e-14 (12 次查询)', en: 'Rel. err 6.31e-15–2.81e-14 (12 queries)' },
    condition: { zh: '强先验灰盒 (K1) · 12 次查询 / 6 次 LM 评估', en: 'Strong-Prior Grey-Box (K1) · 12 queries / 6 LM evals' },
    summary: {
      zh: '在已知完整冻结底座与 MLM 头的前提下，仅通过 12 条离散 MLM 查询即可机器精度恢复末层 FFN 偏置的零均值更新 Pδ，而公共均值被紧随其后的 LN_2 严格湮灭。',
      en: 'Given the full frozen baseline and MLM head, 12 discrete MLM queries recover the centered final-FFN bias update Pδ to machine precision, while its common mean is annihilated by trailing LN_2.',
    },
    evidence: {
      zh: [
        '3 个随机种子均在 6 次 LM 评估内收敛：中心化更新相对误差 6.305e-15–2.813e-14，恢复后 logit 误差 ≤ 3.514e-16。',
        '真实均值分量（0.193–0.222）因紧随的 Post-LN 严格不可恢复。',
      ],
      en: [
        'Converges in 6 LM evaluations across 3 seeds: centered rel. error 6.305e-15–2.813e-14, post-recovery logit error ≤ 3.514e-16.',
        'True mean components (0.193–0.222) remain strictly unrecoverable due to trailing Post-LN.',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B06',
    paperUrl: `${BERT_CATALOG_BASE}/B06_postln_frozen_baseline_ffn_bias_update.md`,
  },
  {
    id: 'bert-b07-postln-dual-readout-cls',
    category: 'encoder-only',
    scenario: 'scenario-1',
    status: 'experiment',
    isRealModel: false,
    model: 'Post-LN BERT style (2/12, V=32)',
    title: {
      zh: 'B07：借助冻结 [CLS] 读出头打破 MLM 盲区恢复完整编码器 LN 偏移（K2）',
      en: 'B07: Recovering MLM-Blind Final Encoder LN Shift via Frozen [CLS] Head (K2)',
    },
    component: { zh: '完整编码器 LN 偏移 δ（含均值）', en: 'Full encoder LN shift δ (incl. mean)' },
    metric: { zh: '相对误差 9.25e-14–1.05e-12 (MLM 差 ~1.5e-15)', en: 'Rel. err 9.25e-14–1.05e-12 (MLM blind)' },
    condition: { zh: '双读出强先验灰盒 (K2) · 16 次查询', en: 'Dual-Readout Grey-Box (K2) · 16 queries' },
    summary: {
      zh: '针对经跨模块精确补偿而对 MLM 保持数学不变的末层编码器 LN 偏移 δ，利用并行暴露的冻结 [CLS] 分类头在 16 次查询内恢复完整 d 维向量（含公共均值）。',
      en: 'Breaks exact MLM invariance (diff ~1.5e-15) by querying an auxiliary frozen [CLS] sentence-classifier readout over 16 prompts, recovering full δ including its common mean.',
    },
    evidence: {
      zh: [
        'MLM 最大绝对差异保持机器零（1.33e-15–1.55e-15），[CLS] 拟合（7–10 次评估）将完整 δ 恢复至 9.251e-14–1.052e-12。',
        '均值分量绝对误差仅 7.618e-16–1.585e-14，揭示多任务共享底座并行暴露多个读出头的隐私风险。',
      ],
      en: [
        'While MLM max abs diff stays at machine zero (1.33e-15–1.55e-15), [CLS] fitting recovers full δ to 9.251e-14–1.052e-12.',
        'Mean-component abs error is 7.618e-16–1.585e-14, showing dual-readout endpoints break single-head blind spots.',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B07',
    paperUrl: `${BERT_CATALOG_BASE}/B07_postln_dual_readout_cls_encoder_beta.md`,
  },
  {
    id: 'bert-b08-preln-vs-postln-controls',
    category: 'encoder-only',
    scenario: 'scenario-1',
    status: 'theory',
    isRealModel: false,
    model: 'Pre-LN / Post-LN BERT style (2/12, V=32)',
    title: {
      zh: 'B08：Pre-LN vs. Post-LN 精确不可辨识对称性、双向探测与条件特征反演',
      en: 'B08: Pre-LN vs. Post-LN Exact Symmetries, Context Probes & Feature Inversion',
    },
    component: { zh: '7 类精确对称性与结构边界', en: '7 exact symmetries & structural bounds' },
    metric: { zh: '7 类对称 ≤ 2.67e-15 / Pre vs Post 0.584 vs 2.2e-15', en: '7 symmetries ≤ 2.67e-15 / 0.584 vs 2.2e-15' },
    condition: { zh: '模型方结构审计与条件数学边界', en: 'Owner structural audit & conditional bounds' },
    summary: {
      zh: '系统验证 BERT 中的 7 类精确不可辨识对称性、双向右上下文 TV 距离泄漏、Pre-LN 与 Post-LN 对均匀 FFN 偏置的分化，以及已知输出头下的后 GELU 特征反演边界。',
      en: 'Verifies 7 exact non-identifiability symmetries, bidirectional cross-sentence TV leakage, Pre-LN vs. Post-LN divergence on uniform FFN bias shifts, and conditional post-GELU feature inversion.',
    },
    evidence: {
      zh: [
        '7 类精确对称性全部验证至机器零（0 到 2.67e-15）；双向跨句 TV 达 0.00153–0.25934 (Post-LN) 与 0.11301–0.75104 (Pre-LN)。',
        '均匀末层 FFN 偏置偏移在 Pre-LN 引发 0.584 logit 变化，而在 Post-LN 仅 2.22e-15；绑定词/位置迁移仅在原始 logit 可见（0.249–0.306），对 logp 不可见。',
      ],
      en: [
        'All 7 exact symmetries hold to machine zero (≤ 2.67e-15); bidirectional cross-sentence TV reaches 0.0015–0.259 (Post-LN) and 0.113–0.751 (Pre-LN).',
        'Uniform final-FFN shift changes Pre-LN logits by 0.584 vs. 2.22e-15 in Post-LN; tied word-position transfer is visible in raw logits (0.249–0.306) but invisible to logprobs.',
      ],
    },
    source: BERT_SOURCE,
    sourceShort: 'B08',
    paperUrl: `${BERT_CATALOG_BASE}/B08_preln_vs_postln_structural_controls.md`,
  },
  {
    id: 'multilayer-m01-2-to-6-layers',
    category: 'decoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    isRealModel: false,
    model: 'LLaMA/DeepSeek/Baichuan style (2–6L, d=12–20, RoPE+SwiGLU)',
    title: {
      zh: 'M01：2–6 层无偏置因果 Transformer 全层投影权重黑盒恢复（最高 24,000 参数，ePrint 2026/3082）',
      en: 'M01: Full-Layer Black-Box Recovery of 2–6-Layer Bias-Free Causal Transformers (up to 24,000 Weights, ePrint 2026/3082)',
    },
    component: {
      zh: '全 2–6 层 7 类投影矩阵 (Q/K/V/O + Gate/Up/Down，最高 24,000 参数)',
      en: 'All 7 projection families across 2–6 layers (up to 24,000 weights)',
    },
    metric: {
      zh: '2–5L 权重 3.51e-9–3.50e-7 / 6L 权重 2.16e-4 (输出 2.39e-5)',
      en: '2–5L weight 3.51e-9–3.50e-7 / 6L weight 2.16e-4 (output 2.39e-5)',
    },
    condition: {
      zh: '连续输入 + 最终残差 (binary128) · 0.67M–4.99M 次序列查询',
      en: 'Continuous input + final residual (binary128) · 0.67M–4.99M queries',
    },
    summary: {
      zh: '首次针对带 pre-RMSNorm、RoPE 因果多头注意力与 SwiGLU FFN 的 2–6 层无偏置因果 Transformer 实现全层全部 7 类投影矩阵黑盒提取，基于尺度缩放层解耦与次阶交互重建，最深在 6 层（d=20、2×10 头、FFN=40）完成全部 24,000 个权重端到端等价重建。',
      en: 'First black-box recovery of all seven projection families across 2–6 layers of bias-free causal Transformers (pre-RMSNorm, RoPE, SwiGLU) via input-scaling layer decoupling and next-order interaction reconstruction, scaling up to 6 layers (d=20, 2×10 heads, FFN=40, 24,000 weights).',
    },
    evidence: {
      zh: [
        'Table 5 覆盖 7 组 2–6 层合成配置：2L/d=12 (668k 查询，权重误差 3.508e-9)、2L/d=16 (1.31M，1.181e-8)、3L/d=12 (944k/929k，3.955e-9/1.467e-8)、4L/d=16 (1.65M，1.556e-8)、5L/d=20 (2.74M，3.504e-7)，以及最深 6L/d=20（24,000 权重，4.99M 查询，对齐后最大权重误差 2.164e-4）。',
        '在 1,220 条长度 ≤ 11 独立测试序列上，2–5L 最大输出残差为 5.293e-9 至 5.513e-7，6L 为 2.392e-5；前向与差分采用 binary128，插值与矩阵分解采用 binary64，查询与算术复杂度对维度呈多项式级。',
      ],
      en: [
        'Table 5 spans seven 2–6-layer synthetic targets: 2L/d=12 (668k queries, 3.508e-9), 2L/d=16 (1.31M, 1.181e-8), 3L/d=12 (944k/929k, 3.955e-9/1.467e-8), 4L/d=16 (1.65M, 1.556e-8), 5L/d=20 (2.74M, 3.504e-7), and 6L/d=20 (24,000 weights, 4.99M queries, max weight error 2.164e-4).',
        'Over 1,220 held-out test sequences (len ≤ 11), max output error is 5.293e-9 to 5.513e-7 for 2–5L and 2.392e-5 for 6L; forward evaluations use binary128 and linear algebra uses binary64, with polynomial query and arithmetic complexity.',
      ],
    },
    source: MULTILAYER_SOURCE,
    sourceShort: 'M01',
    paperUrl: MULTILAYER_REPORT_URL,
    articleUrl: MULTILAYER_PAPER_URL,
  },
  {
    id: 'deep-fp64-d01-deep-and-wide-transformers',
    category: 'decoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    isRealModel: false,
    model: 'LLaMA/DeepSeek/Baichuan style (12–24L d=32 & 8–12L d=128)',
    title: {
      zh: 'D01：深度/宽因果 Transformer Float64 端到端全层恢复（最高 24 层 / 197 万参数）',
      en: 'D01: Float64 End-to-End Recovery of Deep & Wide Causal Transformers (up to 24L / 1.97M Weights)',
    },
    component: {
      zh: '全 8–24 层投影权重与层级归属（最高 1,966,080 参数）',
      en: 'All 8–24-layer projections & layer order (up to 1.97M weights)',
    },
    metric: {
      zh: '24L(d=32) 权重 8.10e-6 / 12L(d=128) 权重 3.93e-7 (输出 1.04e-6)',
      en: '24L(d=32) weight 8.10e-6 / 12L(d=128) weight 3.93e-7 (output 1.04e-6)',
    },
    condition: {
      zh: '纯 Float64 前向 · 4.49M–15.69M 次序列查询',
      en: 'Float64 forward · 4.49M–15.69M sequence queries',
    },
    summary: {
      zh: '无需 binary128 高精度，仅用标准 float64 前向评估结合低秩值-输出映射分离注意力头、一/二阶变分识别 SwiGLU 神经元与无矩阵层序求解，在深度维度推进至 24 层（d=32，208.9k 权重），在宽度维度扩展至 d=128、12 层共 1,966,080 个投影权重并准确归层。',
      en: 'Using standard float64 forward evaluations only, separates attention heads via low-rank value-output maps, identifies SwiGLU neurons via 1st/2nd-order variation, and assigns layers matrix-free—scaling to 24 layers at d=32 (208.9k weights) and 12 layers at d=128 (1,966,080 weights).',
    },
    evidence: {
      zh: [
        'Table 6 深度系列（d=32，4 头×8 维，FFN=48）：12L (104k 权重，4.49M 查询，权重 1.21e-6)、16L (139k，7.51M，1.92e-6)、20L (174k，11.18M，3.66e-6)、24L (208,896 权重，15.69M 查询，权重 8.10e-6 / 输出 4.99e-7)。',
        'Table 6 宽度系列（d=128，8 头×16 维，FFN=256）：8L (1,310,720 权重，6.99M 查询，权重 1.31e-7 / 输出 2.01e-7)、12L (1,966,080 权重，13.72M 查询，权重 3.93e-7 / 输出 1.04e-6)；全部配置在随机高斯权重下满足 10⁻⁵ 误差门槛，训练后权重仍待开放研究。',
      ],
      en: [
        'Table 6 deep series (d=32, 4×8 heads, FFN=48): 12L (104k weights, 4.49M queries, 1.21e-6), 16L (139k, 7.51M, 1.92e-6), 20L (174k, 11.18M, 3.66e-6), 24L (208,896 weights, 15.69M queries, 8.10e-6 weight / 4.99e-7 output).',
        'Table 6 wide series (d=128, 8×16 heads, FFN=256): 8L (1,310,720 weights, 6.99M queries, 1.31e-7 weight / 2.01e-7 output), 12L (1,966,080 weights, 13.72M queries, 3.93e-7 weight / 1.04e-6 output); all runs meet the 10⁻⁵ criterion on 1,220 held-out sequences under random Gaussian weights.',
      ],
    },
    source: DEEP_FP64_SOURCE,
    sourceShort: 'D01',
    paperUrl: DEEP_FP64_REPORT_URL,
    articleUrl: DEEP_FP64_PAPER_URL,
  },
  {
    id: "lp-pythia14m-real-fp32-e2e",
    category: "decoder-only",
    scenario: "scenario-3",
    status: "experiment",
    isRealModel: true,
    model: "EleutherAI/pythia-14m (6L, d=128, 1.18M backbone)",
    title: {
      zh: "LP01：真实预训练 Pythia-14M（Pre-Final-LN 接口）在线原生 FP32 完全参数恢复",
      en: "LP01: Full Parameter Recovery of Real Pretrained Pythia-14M (Pre-Final-LN) in Native FP32",
    },
    component: {
      zh: "全 6 层主干规范参数（24 头 + 3,072 FFN，1,179,067 参）",
      en: "Full 6-layer canonical backbone (24 heads + 3,072 FFN, 1.18M params)",
    },
    metric: {
      zh: "L∞ M_OV ≤ 9.97e-5 / n=1024 ≤ 6.88e-4 / RealTok Top-1 99.55%",
      en: "L∞ M_OV ≤ 9.97e-5 / n=1024 ≤ 6.88e-4 / RealTok Top-1 99.55%",
    },
    condition: {
      zh: "在线原生 FP32 / 离线 FP64 · 双种子 ~2.13M 次查询（3.39M 断言）",
      en: "Online Native FP32 / Offline FP64 · Dual seeds, ~2.13M queries (3.39M ops)",
    },
    summary: {
      zh: "在严格在线原生 FP32（23-bit，零静默升精）下，对 100% 未修改官方真实预训练 EleutherAI/pythia-14m 的 pre-Final-LN 残差接口完成双独立种子全主干端到端功能等价恢复，正面解决深层 FP64 基线（D01）留下的真实权重开放难题并彻底攻克真实低尺度级联放大障碍。",
      en: "Under strict online native FP32 (23-bit, zero silent upcasting), recovers the full 6-layer pre-Final-LN backbone of unmodified pretrained EleutherAI/pythia-14m end-to-end across two independent attack seeds, solving the open pretrained-checkpoint challenge from deep FP64 baseline D01 and breaking the real-embedding cascade barrier.",
    },
    evidence: {
      zh: [
        "双种子均恢复 24/24 头与 3,072/3,072 (100%) FFN（100% 精确符号、6 层归层及 35/35 反平行对）；零翻号严格 L∞ 误差：核心权重 M_OV ≤ 9.97e-5、W_eff ≤ 9.94e-3、A_eff ≤ 8.31e-3、b_eff ≤ 3.63e-2，操作滞后 M_0/M_1 ≤ 9.34e-4（慢频基 bk_C3 = 3.80–9.22 在操作滞后抵消 >5,700×）。",
        "16/16 未见评估组合全过（B=16 n=1024 达 6.77–6.88e-4），真实词嵌入 Top-1 达 99.55%/99.41%（2,304-tok n=512 达 99.18%/99.35%，Top-5 = 100%）；接口为连续 pre-Final-LN，不含未绑定词表。",
      ],
      en: [
        "Both seeds recover 24/24 heads and 3,072/3,072 (100%) FFN neurons (100% signs, exact 6-layer order, 35/35 anti-parallel pairs); strict zero-flip L∞ errors reach M_OV ≤ 9.97e-5, W_eff ≤ 9.94e-3, A_eff ≤ 8.31e-3, b_eff ≤ 3.63e-2, and operational lags M_0/M_1 ≤ 9.34e-4 (slow-RoPE basis bk_C3 = 3.80–9.22 cancels >5,700× operationally).",
        "Passes 16/16 unseen evaluation splits (B=16, n=1024 at 6.77–6.88e-4) and achieves 99.55%/99.41% real-token Top-1 (99.18%/99.35% at n=512, 100% Top-5); uses continuous pre-Final-LN outputs without untied embeddings.",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP01",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP01_pythia14m_real_fp32_e2e.md",
    articleUrl: "https://arxiv.org/pdf/2612.13092",
  },
  {
    id: "lp-pythia70m-real-fp64-e2e",
    category: "decoder-only",
    scenario: "scenario-3",
    status: "experiment",
    isRealModel: true,
    model: "EleutherAI/pythia-70m (6L, d=512, 18.87M backbone)",
    title: {
      zh: "LP02：真实预训练 Pythia-70M（Pre-Final-LN 接口，18.87M 参）在线原生 FP64 完全参数恢复",
      en: "LP02: Full Parameter Recovery of Real Pretrained Pythia-70M (Pre-Final-LN, 18.87M) in Native FP64",
    },
    component: {
      zh: "全 6 层主干规范参数（48 头 + 12,288 FFN + 8 频 RoPE，18,872,059 参）",
      en: "Full 6-layer canonical backbone (48 heads + 12,288 FFN + 8-freq RoPE, 18.87M params)",
    },
    metric: {
      zh: "L∞ M_OV ≤ 9.44e-10 / W ≤ 3.80e-8 / RealTok Top-1 100.00%",
      en: "L∞ M_OV ≤ 9.44e-10 / W ≤ 3.80e-8 / RealTok Top-1 100.00%",
    },
    condition: {
      zh: "在线原生 FP64 / 离线 FP64 · 双种子 ~4.68M 次查询（0.25 次/参，~3.2 h）",
      en: "Online Native FP64 / Offline FP64 · Dual seeds, ~4.68M queries (0.25/param, ~3.2 h)",
    },
    summary: {
      zh: "在严格在线原生 IEEE-754 FP64 下对 100% 未修改真实预训练 EleutherAI/pythia-70m 完成双不断点种子全主干端到端恢复（18.87M 规范参，为宽模型 FP64 基线 D01 随机权重规模的 9.6 倍），零漏检锁死全部 48 头、12,288 神经元与 8 频超慢 RoPE。",
      en: "Under strict online IEEE-754 FP64, recovers all 18.87M canonical backbone parameters of unmodified pretrained EleutherAI/pythia-70m end-to-end across two unbroken seeds (9.6× the size of wide FP64 baseline D01 on real weights), locking all 48 heads, 12,288 FFN neurons, and 8 RoPE frequencies.",
    },
    evidence: {
      zh: [
        "双种子均达 48/48 头与 12,288/12,288 (100.000%) FFN（min_cos = 1.0，100% 符号与 6 层归层）；50 块严格 L∞：核心权重 M_OV ≤ 9.44e-10、W_eff ≤ 3.80e-8、A_eff ≤ 1.31e-8、b_eff ≤ 1.19e-7、偏置 c_p ≤ 2.93e-5；操作滞后 M_1 ≤ 1.65e-8、bk_1024 ≤ 4.48e-6；最慢频基 bk_C7 ≤ 5.18e-5（操作滞后抵消 285×–793×）。",
        "未见多长度 n=1..1024 误差 ≤ 6.27e-8 / 5.82e-7，事后真实词嵌入（n=1..256）Top-1 与 Top-5 均为 100.00%，9/9 受控消融全过；边界为在线 FP64 与 pre-Final-LN 接口。",
      ],
      en: [
        "Both seeds recover 48/48 heads and 12,288/12,288 (100.000%) FFN neurons (min_cos = 1.0, 100% signs and 6-layer order); 50-block strict L∞ reaches core weights M_OV ≤ 9.44e-10, W_eff ≤ 3.80e-8, A_eff ≤ 1.31e-8, b_eff ≤ 1.19e-7, bias c_p ≤ 2.93e-5; operational lags M_1 ≤ 1.65e-8, bk_1024 ≤ 4.48e-6; slowest-RoPE basis bk_C7 ≤ 5.18e-5 (285×–793× operational cancellation).",
        "Unseen sequences up to n=1024 stay within 6.27e-8 / 5.82e-7 and post-hoc real-token evaluation (n=1..256) hits 100.00% Top-1 and Top-5 (9/9 controlled ablations pass); uses online FP64 and continuous pre-Final-LN outputs.",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP02",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP02_pythia70m_real_fp64_e2e.md",
  },
  {
    id: "lp-pythia14m-subfp32-limits",
    category: "decoder-only",
    scenario: "scenario-3",
    status: "theory",
    isRealModel: false,
    model: "Pythia style / EleutherAI/pythia-14m (12 sub-FP32 modes)",
    title: {
      zh: "LP03：亚 FP32 在线精度下完全与部分参数恢复极限（FP16/BF16/TF32/AMP）及 200 位离线证明",
      en: "LP03: Sub-FP32 Limits of Full and Partial Parameter Recovery (FP16/BF16/TF32/AMP) & 200-Bit Offline Proof",
    },
    component: {
      zh: "亚 FP32 在线噪声标度、模块崩塌次序与纯 FP16 三重溢出壁垒",
      en: "Sub-FP32 noise scaling, module collapse order & pure-FP16 triple overflow wall",
    },
    metric: {
      zh: "200 位离线差 ≤ 3.55e-12 / 盲分头 18–19b / BF16 仍泄 6 FFN & M_OV 1.22e-2",
      en: "200-bit offline diff ≤ 3.55e-12 / Blind head split 18–19b / BF16 still leaks 6 FFN & M_OV 1.22e-2",
    },
    condition: {
      zh: "亚 FP32 非 FMA 串行算子（7–23b, FP16/BF16/AMP）/ 离线 FP64 & 200-bit",
      en: "Sub-FP32 non-FMA serial kernels (7–23b, FP16/BF16/AMP) / Offline FP64 & 200-bit",
    },
    summary: {
      zh: "建立在线尾数位宽 t ∈ [7, 23] 的噪声–截断标度律并借 200 位离线对照证明亚 FP32 失效 100% 源于在线舍入与动态范围壁垒，绘制 12 模式模块崩塌次序、双面重尾反转与纯 FP16 三重溢出墙。",
      en: "Proves online noise-truncation scaling laws for mantissa widths t ∈ [7, 23] and uses a 200-bit offline check to show sub-FP32 failures are 100% online barriers, mapping the 12-mode collapse order, heavy-tail inversion, and pure-FP16 triple overflow wall.",
    },
    evidence: {
      zh: [
        "离线升至 60 位（~200-bit）decimal 仅差 ≤ 3.55e-12（占在线误差 ≤ 2.43e-13）；真实模型崩塌次序为盲注意力分头（18–19b，含 +6b 预训练税）> 跨层归层（15–16b）≈ 全量 FFN 提取（15–18b）> RoPE 频率恢复（12–14b）> 线性 M_OV（≤ 7b 纯 BF16 仍达 1.22e-2）。",
        "t ∈ [11, 14] 出现双面重尾反转：随机模型归零而真实 Pythia-14M 在 fp16_mixed 泄漏 121/3,072、纯 BF16 仍以 100% 符号泄漏 6/3,072 FFN；GPU AMP fp16_mixed 消除纯 FP16 三重溢出墙并将联合精修的排斥漂移逆转为收敛（胜纯 10-bit 累加 5.76×）。",
      ],
      en: [
        "Raising offline precision to 60-digit (~200-bit) decimal changes solutions by ≤ 3.55e-12 (≤ 2.43e-13 of online error); real-weight collapse order is blind attention-head splitting (18–19b, +6b pretraining tax) > layer ordering (15–16b) ≈ full FFN extraction (15–18b) > RoPE recovery (12–14b) > linear M_OV (≤ 7b pure BF16 at 1.22e-2).",
        "Heavy-tail inversion appears at t ∈ [11, 14]: random weights drop to 0 FFN while real Pythia-14M leaks 121/3,072 under fp16_mixed and 6/3,072 (100% signs) under pure BF16; GPU AMP fp16_mixed removes all three FP16 overflow walls and turns joint-polish drift back into convergence (5.76× better than pure 10-bit accumulation).",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP03",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP03_subfp32_precision_limits.md",
  },
  {
    id: "lp-rope-unidentifiability-twoaxis",
    category: "decoder-only",
    scenario: "scenario-3",
    status: "theory",
    isRealModel: false,
    model: "Pythia style / EleutherAI/pythia-14m (11 RoPE archs)",
    title: {
      zh: "LP04：超慢频 RoPE 不可辨识下界与完全参数恢复预训练双轴律（理论与对照）",
      en: "LP04: Ultra-Slow RoPE Unidentifiability Bounds & Two-Axis Pretraining Law for Full Parameter Recovery",
    },
    component: {
      zh: "超慢频 RoPE Ω(Φ⁻²) 最小极大下界、三层 L∞ 评估标准与预训练双轴律",
      en: "Ultra-slow RoPE Ω(Φ⁻²) minimax lower bound, Three-Tier L∞ taxonomy & Two-Axis Law",
    },
    metric: {
      zh: "σ_min = Φ²/(12√10) / 幅值助力 121–149× vs 结构特化税 33–87×",
      en: "σ_min = Φ²/(12√10) / Amplitude help 121–149× vs Structural tax 33–87×",
    },
    condition: {
      zh: "解析定理 + 60 位数值核验 + 4 套同构原生 FP32 端到端对照（1.18M 参）",
      en: "Exact theory + 60-digit checks + 4 matched native-FP32 E2E runs (1.18M params)",
    },
    summary: {
      zh: "证明超慢频 RoPE 在有限视界 Φ = θ_min(N−1) ≲ 1 下的精确 Fisher–CRLB 与 Le Cam Ω(Φ⁻²) 不可辨识下界及无 ln N 因果稀释律，并通过四套同构原生 FP32 端到端实验确立预训练双轴律。",
      en: "Proves exact Fisher–CRLB and Le Cam Ω(Φ⁻²) minimax lower bounds plus ln-free causal dilution for ultra-slow RoPE at finite horizon Φ = θ_min(N−1) ≲ 1, and proves the Two-Axis Pretraining Law across four matched native-FP32 end-to-end runs.",
    },
    evidence: {
      zh: [
        "精确奇异值 σ_min(Ψ_unif) = Φ²/(12√10)、σ_min(Ψ_bk) = Φ²/(8√5) 在 11 架构上与 60 位验证吻合至 8–15 位有效数字；静默删频致真实词嵌入 Top-1 跌至 42.58%，由此确立核心/操作滞后/慢频基三层规范 L∞ 标准；字节同权对照剥离架构因子（1.88–5.07×）与预训练交互放大（12,360–36,277×）。",
        "四套同构完整 FP32 端到端（RMS 匹配随机 M_OV 1.15e-6、快频 RoPE 随机 1.13e-6、标准初始化 + 32 次盲校准 1.71e-4、真实模型 9.97e-5）证明：轴 1 权重幅值增长是强正助力（降误差 121–149×），轴 2 同 RMS 七维结构特化是纯负税（核心权重恶化 33–87×）。",
      ],
      en: [
        "Exact singular values σ_min(Ψ_unif) = Φ²/(12√10) and σ_min(Ψ_bk) = Φ²/(8√5) match 60-digit checks to 8–15 digits across 11 architectures; dropping slow frequencies crashes real-token Top-1 to 42.58%, motivating a Three-Tier L∞ standard (core / operational lags / slow-RoPE basis); byte-identical controls separate pure architecture (1.88–5.07×) from pretrained interaction (12,360–36,277×).",
        "Four full native-FP32 runs (RMS-matched random M_OV 1.15e-6, fast-RoPE random 1.13e-6, standard init with 32-query blind calibration 1.71e-4, real pretrained 9.97e-5) prove Axis 1 amplitude growth helps strongly (121–149× lower error) while Axis 2 iso-RMS 7D specialization adds a pure tax (33–87× worse core weights).",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP04",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP04_rope_unidentifiability_twoaxis.md",
  },
  {
    id: "lp-pythia14m-real-fp32-logits",
    category: "decoder-only",
    scenario: "scenario-2",
    status: "experiment",
    isRealModel: true,
    model: "EleutherAI/pythia-14m (6L, d=128, V=50,304, 7.63M visible)",
    title: {
      zh: "LP05：真实预训练 Pythia-14M 50k Raw Logits 本地 ≤4 GiB 原生 FP32 部分参数恢复",
      en: "LP05: Partial Parameter Recovery of Real Pretrained Pythia-14M (50k Logits, ≤4 GiB RAM) in Native FP32",
    },
    component: {
      zh: "外层 6.44M 输出头 + 全 24 头 + 98.1–99.0% FFN 与大部分归层（部分参数恢复）",
      en: "Outer 6.44M LM head + 24 heads + 98.1–99.0% FFN & majority layer order (partial recovery)",
    },
    metric: {
      zh: "A_out 8.0e-8 / 24/24 头 100% 归层 / 98.1–99.0% FFN / 常规尺度 Logits 1.74–5.33%",
      en: "A_out 8.0e-8 / 24/24 heads 100% order / 98.1–99.0% FFN / Std-scale logits 1.74–5.33%",
    },
    condition: {
      zh: "在线原生 FP32 / 离线纯 NumPy FP64 · ≤2 核 CPU / ≤2.82 GiB（~1.21M 查询）",
      en: "Online Native FP32 / Pure-NumPy FP64 · ≤2 CPU cores / ≤2.82 GiB (~1.21M queries)",
    },
    summary: {
      zh: "在本地双核笔记本 ≤4 GiB 内存下，仅经真实 Pythia-14M 官方 50,304 维 Raw Logits 接口实现高精度部分参数恢复（外层输出头、全部 24 头及 98.1–99.0% FFN），攻破慢频因果稀释障碍并定量揭示真实低尺度级联放大边界。",
      en: "On a 2-core CPU within 4 GiB RAM, achieves partial parameter recovery of unmodified Pythia-14M through its official 50,304-dim raw logits (outer LM head, all 24 heads, and 98.1–99.0% of FFN), breaking slow-RoPE causal dilution while diagnosing the real-embedding low-scale cascade barrier.",
    },
    evidence: {
      zh: [
        "双种子（58.8–72.2 min，2.22–2.82 GiB，累计 9.44M 次 float32 断言）：外层 A_out 误差 7.96–8.03e-8，24/24 有符号 M_OV（100% 6 层归层，多拷贝前缀将 S_2 提至 +0.81/+0.87、bk_50 至 +0.97/+0.98），满 127 维 FFN 召回 98.1–99.0%（A 符号 100%、归层 95.5–96.3%）。",
        "常规尺度未见 n=1..256 50k Raw Logits 相对误差 1.74–5.33%（盲测 1.58–5.18%，Top-5 99.6–100%）；属部分参数恢复（遗漏 ~1–2% 弱/反平行 FFN 与 ~4% 归层误差、不含未绑定 embed_in，且在实词极低尺度 row_rms=0.0315 受 10–33× 级联放大，完全主干恢复见 LP01）。",
      ],
      en: [
        "Across two seeds (58.8–72.2 min, 2.22–2.82 GiB, 9.44M float32 assertions): outer A_out error 7.96–8.03e-8, 24/24 signed M_OV (100% 6-layer order, multi-copy prefixes lift S_2 to +0.81/+0.87 and bk_50 to +0.97/+0.98), and 98.1–99.0% full-127d FFN recall (100% A-signs, 95.5–96.3% layer order).",
        "Standard-scale unseen n=1..256 50k raw logits reach 1.74–5.33% rel. error (blind seeds 1.58–5.18%, 99.6–100% Top-5); strictly partial parameter recovery (~1–2% FFN missed, ~4% layer swaps, untied embed_in excluded, and 10–33× cascade amplification at tiny real-token scale 0.0315; full backbone recovery is in LP01).",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP05",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP05_pythia14m_real_fp32_logits.md",
  },
  {
    id: "lp-pythia-deep24l-fp32-e2e",
    category: "decoder-only",
    scenario: "scenario-3",
    status: "experiment",
    isRealModel: false,
    model: "Pythia style (6L–24L, d=20–64, up to 158.3k params, +Final LN)",
    title: {
      zh: "LP06：Pythia style 6L–24L（含未知 Final LN）在线 FP64 & 原生 FP32 完全参数恢复",
      en: "LP06: Full Parameter Recovery of Pythia Style 6L–24L Transformers in FP64 & Native FP32",
    },
    component: {
      zh: "全 6–24 层并行主干（含全偏置、Partial RoPE、精确 GELU 与未知 Final LN）",
      en: "Full 6–24-layer parallel backbone (full biases, Partial RoPE, exact GELU, unknown Final LN)",
    },
    metric: {
      zh: "24L 全过（1/√2L 缩放 1.11–2.10e-4，2.09 查询/参）/ 6L FP64 3.70e-8",
      en: "24L 100% pass (1/√(2L)-scaled 1.11–2.10e-4, 2.09 q/param) / 6L FP64 3.70e-8",
    },
    condition: {
      zh: "在线原生 FP32 / 离线 FP64 · 24L 仅 330k–345k 查询（23.95M 断言）",
      en: "Online Native FP32 / Offline FP64 · 330k–345k queries at 24L (23.95M assertions)",
    },
    summary: {
      zh: "彻底消除前序 Pythia style 提取对 binary128/MP80 的依赖并救援失败种子 seed143，在在线原生 FP32 下将并行残差 + Partial RoPE + 未知 Final LN 的端到端恢复推至 24 层（对齐 Pythia-1.4B 深度），并证实至 48 层仍未触及 FP32 动态范围墙。",
      en: "Eliminates binary128/MP80 requirements and rescues seed143, scaling native-FP32 end-to-end extraction of Pythia style parallel Pre-LN + Partial RoPE + unknown Final LN Transformers up to 24 layers (matching Pythia-1.4B depth) at ~2.1 queries per parameter.",
    },
    evidence: {
      zh: [
        "12L (57.6k)、16L (79.5k)、24L (158.3k，含官方 1/√2L 缩放与未知带符号 Final LN) 合计 26/26 靶标与 2,808/2,808 独立留出序列全过，全部 912 头与 8,448 FFN 达 100% 原始 argmin 归层，24L 官方缩放留出误差 1.11–2.10e-4（贴近 1.3× FP32 不可约规范底线）。",
        "三支柱深层精修（累计偏置基 S_ℓ + Girard–Hutchinson 迹预条件 + 多 Token 偏置预锁）攻克 24L 残差短路墙（偏置误差降 12×）；32L/48L 前端探测证实在线 FP32 仍保持良态动态范围；均为窄宽随机权重模型。",
      ],
      en: [
        "Passes 26/26 deep targets and 2,808/2,808 held-out sequences across 12L (57.6k), 16L (79.5k), and 24L (158.3k, incl. 1/√(2L) scaling and unknown signed Final LN), with 100% raw argmin layer assignment on all 912 heads and 8,448 FFN neurons (24L 1/√(2L)-scaled error 1.11–2.10e-4, 1.3× irreducible FP32 floor).",
        "Three-pillar deep polishing (cumulative bias S_ℓ + Girard–Hutchinson trace preconditioning + multi-token pre-lock) breaks the 24L bias curvature wall (12× tighter biases); 32L/48L front-end probes show FP32 dynamic range stays healthy; all targets use narrow random weights.",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP06",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP06_pythia_deep24l_fp32_e2e.md",
  },
  {
    id: "lp-gpt2-small-real-fp32-prefln",
    category: "decoder-only",
    scenario: "scenario-3",
    status: "experiment",
    isRealModel: true,
    model: "openai-community/gpt2 (12L, d=768, 85.84M pre-ln_f)",
    title: {
      zh: "LP07：真实预训练 GPT-2 Small (124M) Pre-ln_f 原生 FP32 部分参数恢复（含 12 层头归层与个体 FFN）",
      en: "LP07: Partial Parameter Recovery of Real Pretrained GPT-2 Small (Pre-ln_f, 12-Layer Head Order & Individual FFN) in Native FP32",
    },
    component: {
      zh: "全 1,023×768 APE + 139–142/144 头完整 OV/QK + 12 层头归层 + 73–74 个体 FFN",
      en: "Full 1,023×768 APE + 139–142/144 heads OV/QK + 12-layer head order + 73–74 individual FFN",
    },
    metric: {
      zh: "APE L∞ 9.27e-4 / 142/144 头 (Exact 72.5%, ≤±1 92.3%) / 74 FFN（32.2% DOF）",
      en: "APE L∞ 9.27e-4 / 142/144 heads (Exact 72.5%, ≤±1 92.3%) / 74 FFN (32.2% DOF)",
    },
    condition: {
      zh: "在线原生 FP32 / 纯 NumPy FP64 · 纯本地单核 CPU 3.20 GiB（5.4M 查询，69.4M 断言）",
      en: "Online Native FP32 / Pure-NumPy FP64 · Local 1-core CPU, 3.20 GiB (5.4M queries, 69.4M ops)",
    },
    summary: {
      zh: "在纯本地单核 CPU（Peak RSS 3.20 GiB、零 SciPy）下，通过官方真实预训练 GPT-2 Small 的 pre-ln_f 残差流接口完成严格带符号 L∞ 全维 APE、139–142/144 头完整 OV/QK、首次 12 层头拓扑归层及 73–74 个真实个体 FFN 神经元满维闭合（部分参数与拓扑恢复，非端到端重构）。",
      en: "On a single local CPU core within 3.20 GiB RAM (zero SciPy), recovers full-768d APE, 139–142/144 attention heads (full OV/QK), 12-layer head ordering, and 73–74 individual FFN neurons with strict signed L∞ bounds on unmodified pretrained GPT-2 Small via pre-ln_f outputs (partial and topology recovery, not end-to-end).",
    },
    evidence: {
      zh: [
        "双种子 [501, 809] 严格零翻号 L∞：CM-ZCP 仅 16 查询得 1,023×768 APE 全局 9.27–9.37e-4（pos1 2.42–7.12e-5）；139–142/144 头（0 FP、100% 符号、OV med 0.079–0.098、QK A_h 0.0021–0.0038）；零额外查询 F_tot PCA 解码器达 12 层归层 Exact 69.8–72.5%（≤±1 90.7–92.3%、第 10–11 层 100%）。",
        "紧球冠 H_{v0} + KL-CHDL 闭合 73–74 个唯一真实神经元满 768×767 + 偏置 + 双符号（prec 97.3%，中位 a 0.057–0.065 / w 0.295–0.298 / b 0.042–0.048）；单接口 85.84M DOF 覆盖 31.5–32.2%（严门控 28.8–30.3%）；属部分恢复，中层 ~36.8k 体部 FFN 因信号衰减 ~300× 未个体恢复。",
      ],
      en: [
        "Strict zero-flip L∞ across seeds [501, 809]: 16-query CM-ZCP reaches 9.27–9.37e-4 max on all 1,023×768 APE (pos1 2.42–7.12e-5); 139–142/144 heads (0 FP, 100% signs, OV med 0.079–0.098, QK A_h 0.0021–0.0038); zero-extra-query F_tot PCA ordering reaches 69.8–72.5% exact layer accuracy (90.7–92.3% within ±1, 100% on Layers 10–11).",
        "Tight spherical caps + KL-CHDL close 73–74 unique real FFN neurons with full 768×767 weights, bias, and signs (97.3% prec, med a 0.057–0.065 / w 0.295–0.298 / b 0.042–0.048), covering 31.5–32.2% of 85.84M visible DOF (28.8–30.3% gated); partial recovery only (middle-layer ~36.8k bulk FFN signals are ~300× weaker).",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP07",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP07_gpt2_small_real_fp32_prefln.md",
  },
  {
    id: "lp-gpt2-small-real-fp32-logits",
    category: "decoder-only",
    scenario: "scenario-2",
    status: "experiment",
    isRealModel: true,
    model: "openai-community/gpt2 (12L, d=768, V=50,257, 124.44M)",
    title: {
      zh: "LP08：真实预训练 GPT-2 Small (124M) 官方 50k Raw Logits 原生 FP32 部分参数恢复",
      en: "LP08: Partial Parameter Recovery of Real Pretrained GPT-2 Small (Official 50k Logits) in Native FP32",
    },
    component: {
      zh: "50k 输出头 + 1,023 APE + 133–135/144 头 OV/QK + Stein 全局算子与离群 FFN",
      en: "50k LM head + 1,023 APE + 133–135/144 heads OV/QK + Stein FFN operator & outlier neurons",
    },
    metric: {
      zh: "W_head 1.6e-6 / 135/144 头 (99.6% E, OV757 0.991) / 52.0% DOF",
      en: "W_head 1.6e-6 / 135/144 heads (99.6% E, OV757 0.991) / 52.0% DOF",
    },
    condition: {
      zh: "在线原生 FP32 / 纯 NumPy FP64 · 本地 1 核 ≤2.95 GiB（~1.32M 查询，15.3M 断言）",
      en: "Online Native FP32 / Pure-NumPy FP64 · Local 1-core ≤2.95 GiB (~1.32M queries, 15.3M ops)",
    },
    summary: {
      zh: "仅经官方 50,257 维 Raw Logits 接口（不绕过 ln_f）与本地单核 ≤2.95 GiB 内存，在在线原生 FP32 下恢复真实预训练 GPT-2 Small 逾半数规范自由度（输出头、APE、133–135 头与离群流氓神经元），并定量揭示 ln_f 3,934× 增益衰减边界。",
      en: "Using only official 50,257-dim raw logits on 1 CPU core within 2.95 GiB RAM, recovers over half of the canonical DOF of unmodified GPT-2 Small in native FP32 (LM head, APE, 133–135 heads, Stein FFN operator, and rogue neurons) while quantifying the 3,934× ln_f gain attenuation barrier.",
    },
    evidence: {
      zh: [
        "双种子 [401, 709] + 2 盲测种子：W_head 相对误差 1.60e-6、b_head 4.74–4.75e-6，纯黑盒三频带谱分割将 cond(W_head) 压降 9,089×（169,485 → 18.65）；133–135/144 头（0 FP、100% 符号、OV757 cos med 0.988–0.991、EB-Ridge QK A_h med 0.870–0.898）；31 点球面 Stein 胜 z=0 雅可比 12.1×，4/4 种子锁定全网 #1 流氓神经 L2N3034（cos 0.9998）。",
        "覆盖 50k Logits 接口 124.44M 规范 DOF 的 51.69–51.99%（严门控 42.85–44.82%）；属部分参数恢复（无跨层归层），受 ln_f 10 个极弱通道与 36k 体部 FFN BBP 连续体壁制约。",
      ],
      en: [
        "Across seeds [401, 709] plus 2 blind seeds: W_head rel. error 1.60e-6, b_head 4.74–4.75e-6, black-box three-band splitting cuts cond(W_head) 9,089× (169,485 → 18.65); 133–135/144 heads (0 FP, 100% signs, OV757 cos med 0.988–0.991, EB-Ridge QK A_h med 0.870–0.898); spherical Stein beats z=0 Jacobian 12.1× and locks #1 rogue neuron L2N3034 across 4/4 seeds (cos 0.9998).",
        "Covers 51.69–51.99% of 124.44M 50k-logit interface DOF (42.85–44.82% strict-gated); partial recovery without layer ordering, limited by 10 weak ln_f channels and the 36k bulk FFN BBP continuum wall.",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP08",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP08_gpt2_small_real_fp32_logits.md",
  },
  {
    id: "lp-gpt2-realscale-synth-fp32",
    category: "decoder-only",
    scenario: "scenario-2",
    status: "experiment",
    isRealModel: false,
    model: "GPT-2 style (12L/768 124.4M & 24L/1024 354.8M, V=50,257, random weights)",
    title: {
      zh: "LP09：GPT-2 style 满尺寸 (124M & 355M) 50k Raw Logits 原生 FP32 部分参数恢复",
      en: "LP09: Partial Parameter Recovery of Full-Scale GPT-2 Style (124M & 355M, 50k Logits) in Native FP32",
    },
    component: {
      zh: "50k 输出头 + 全 1,023 APE + 144/384 全头分离与 144 头满秩 OV/QK + FFN BBP 边界",
      en: "50k LM head + 1,023 APE + all 144/384 heads & full 144-head OV/QK + FFN BBP boundary",
    },
    metric: {
      zh: "124M 144/144 完整 OV/QK (53.4% DOF) / 355M 384/384 头 (3.1 min)",
      en: "124M 144/144 full OV/QK (53.4% DOF) / 355M 384/384 heads (3.1 min)",
    },
    condition: {
      zh: "在线原生 FP32 / 离线 FP64 · 本地 1 核 CPU（20.6M 断言，29/29 靶标）",
      en: "Online Native FP32 / Offline FP64 · Local 1-core CPU (20.6M assertions, 29/29 targets)",
    },
    summary: {
      zh: "以一阶定弦 FC-R1SP 与行白化 Khatri-Rao Block-CG 破解大头数二阶 Hessian 塌缩，在官方满尺寸 124M 与 355M 随机权重 GPT-2 style 模型上仅靠单核 CPU 与在线原生 FP32 100% 分离全部 144/384 注意力头并恢复 144 头完整 OV/QK 与 53.4% 规范 DOF。",
      en: "Replaces collapsed second-order Hessians with first-order fixed-chord FC-R1SP and row-whitened Khatri-Rao Block-CG, separating 100% of all 144/384 attention heads and recovering full 144-head OV/QK (53.4% canonical DOF) on full-size random-weight GPT-2 style models in native FP32 on 1 CPU core.",
    },
    evidence: {
      zh: [
        "124.4M（12L/768）：W_head 3.56–3.60e-7、全 1,023 APE 1.10–2.29e-4（16 查询）、13.9 s 分离 144/144 头（100% 符号），旗舰 124M 运行（26 min）完整恢复 144×(767×767) 秩-64 OV（cos_min 0.99986）与 QK（cos_med 0.9924），覆 66.49M DOF（53.43%）；354.8M（24L/1024）3.1 min 分离 384/384 头。",
        "中宽 12L/24L 实现 100% FFN 满维恢复；满尺寸 M=36,864 纯黑盒分离 M_OV^sum (1.2e-3) 与 L_FFN_tf (4.2–5.7e-2)，并实证紧致切片受 BBP 相变壁制约（1×/25× 为 0/16 → 80× 为 16/16）；均为随机权重与部分参数恢复。",
      ],
      en: [
        "124.4M (12L/768): W_head 3.56–3.60e-7, all 1,023 APE 1.10–2.29e-4 (16 queries), 144/144 signed heads in 13.9 s, and the flagship 124M run (26 min) recovers full 144×(767×767) rank-64 OV (cos_min 0.99986) and QK (cos_med 0.9924), covering 66.49M DOF (53.43%); 354.8M (24L/1024) separates 384/384 heads in 3.1 min.",
        "Mid-width 12L/24L achieve 100% FFN recovery; full-width M=36,864 isolates M_OV^sum (1.2e-3) and L_FFN_tf (4.2–5.7e-2) while mapping the BBP bulk-FFN barrier (0/16 at 1×/25× vs 16/16 at 80×); random-weight models and partial recovery.",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP09",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP09_gpt2_realscale_synth_fp32.md",
  },
  {
    id: "lp-gpt2-toy-tied-fp32-e2e",
    category: "decoder-only",
    scenario: "scenario-2",
    status: "experiment",
    isRealModel: false,
    model: "GPT-2 style (1–6L, d=16–28, M≤108, APE + tanh-GELU + tied V=64)",
    title: {
      zh: "LP10：零简化 GPT-2 style（APE + tanh-GELU + 绑定词表）在线 FP64 & 原生 FP32 完全参数恢复",
      en: "LP10: Full Parameter Recovery of Zero-Simplification GPT-2 Style (APE + tanh-GELU + Tied Vocab) in FP64 & Native FP32",
    },
    component: {
      zh: "完整官方微观主干（APE + 过完备 4× FFN + Final LN + 严格未见绑定词表 E）",
      en: "Full official backbone (APE + 4× wide FFN + Final LN + unseen tied vocabulary E)",
    },
    metric: {
      zh: "FP32 未见连续 ≤ 7.08e-5 / 未见词 Logits 8.38e-6–5.70e-5（仅查 d+4 词）",
      en: "FP32 unseen cont. ≤ 7.08e-5 / Unseen-token logits 8.38e-6–5.70e-5 (d+4 discrete queries)",
    },
    condition: {
      zh: "在线 FP64 & 原生 FP32 / 离线 FP64 · 56/56 靶标全过（2.90M FP32 断言）",
      en: "Online FP64 & Native FP32 / Offline FP64 · 56/56 targets pass (2.90M FP32 ops)",
    },
    summary: {
      zh: "彻底淘汰前序 256-bit MPFR 依赖并补齐可学习 APE、官方 tanh-GELU、4× 过完备 FFN 与绑定词表，以单锚点 SA-HSI 与黎曼流形搜寻 R1-NMH 在在线原生 FP32 下实现 1L–6L GPT-2 style 模型完整端到端恢复及仅查 d+4 词的严格未见词表解耦。",
      en: "Replaces 256-bit MPFR and adds learnable APE, official tanh-GELU, 4× overcomplete FFN, and tied embeddings; using single-anchor SA-HSI and Riemannian manifold hunting R1-NMH, achieves native-FP32 end-to-end extraction on GPT-2 style models up to 6L and recovers unseen tied embeddings from only d+4 discrete words.",
    },
    evidence: {
      zh: [
        "救援全部历史失败配置（4L/H=16、2L/H=14、6L），双精度（24+3）达 3.08e-12–2.17e-9，原生 FP32（24+5）全部 100% FFN 符号与 0 归层失配，未见随机输入 ≤ 7.08e-5、过完备官方配置小方差输入 5.05e-7–1.62e-6。",
        "证明 Final LN + 绑定词表 1D 均值盲点与 b_head 救援条件，绑定词表实验仅查 d+4 词即解耦 36–40 个严格未见词（Logits 8.38e-6–5.70e-5，E_unseen 4.30e-6–6.41e-5）；为缩减尺度随机权重模型。",
      ],
      en: [
        "Rescues prior failures (4L/H=16, 2L/H=14, 6L): FP64 (24+3 runs) hits 3.08e-12–2.17e-9, and native FP32 (24+5 runs) gets 100% FFN signs, zero layer errors, unseen random inputs ≤ 7.08e-5, and overcomplete small-variance inputs 5.05e-7–1.62e-6.",
        "Proves the Final-LN + tied-vocab 1D blind-spot rescue theorem and decouples 36–40 strictly unseen tokens from d+4 discrete words (logits 8.38e-6–5.70e-5, E_unseen 4.30e-6–6.41e-5); scaled-down random-weight models.",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP10",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP10_gpt2_toy_tied_fp32_e2e.md",
  },
  {
    id: "lp-qwen25-deep24l-fp32-e2e",
    category: "decoder-only",
    scenario: "scenario-2",
    status: "experiment",
    isRealModel: false,
    model: "Qwen2.5 style (2L–24L, d=40–80, GQA + SwiGLU + RoPE 10⁶, tied V≤96)",
    title: {
      zh: "LP11：Qwen2.5 style 2L–24L（GQA + SwiGLU + 绑定词表）原生 FP32 完全参数恢复",
      en: "LP11: Full Parameter Recovery of Qwen2.5 Style 2L–24L Transformers (GQA + SwiGLU + Tied Vocab) in Native FP32",
    },
    component: {
      zh: "全 2–24 层零简化主干（Pre-RMSNorm + Full RoPE + GQA + SwiGLU + 绑定词表 E）",
      en: "Full 2–24-layer backbone (Pre-RMSNorm + Full RoPE + GQA + SwiGLU + tied vocab E)",
    },
    metric: {
      zh: "24L 未见 ≤ 1.61e-5 / RoPE[16k] ≤ 8.00e-6 / 未见 76 词 ≤ 3.30e-5（1.88–2.29 次/参）",
      en: "24L unseen ≤ 1.61e-5 / RoPE[16k] ≤ 8.00e-6 / 76 unseen tokens ≤ 3.30e-5 (1.88–2.29 q/param)",
    },
    condition: {
      zh: "在线原生 FP32 / 离线 FP64 · 零 Bottom Peeling，38/38 靶标（16.91M 断言）",
      en: "Online Native FP32 / Offline FP64 · Zero bottom peeling, 38/38 targets (16.91M ops)",
    },
    summary: {
      zh: "以二进精确幂外推、GQA 原生两阶段 LR-OV 与零查询 QKV 偏置因果归层攻克三重 FP32/GQA 失效壁，在严格在线原生 FP32 下无剥层完成 24 层 Qwen2.5 style 模型（对齐 Qwen2.5-0.5B 深度，含绑定词表 Raw Logits）的端到端恢复并测绘 L=48–64 深度墙。",
      en: "Uses exact power-of-two extrapolation, GQA-native two-stage LR-OV, and zero-query causal ordering to overcome three FP32/GQA failures, achieving single-shot native-FP32 end-to-end extraction on 24-layer Qwen2.5 style models (matching Qwen2.5-0.5B depth, tied logits) and mapping the L=48–64 depth wall.",
    },
    evidence: {
      zh: [
        "累计 38/38 靶标（含 8L 78.4k、16L 多组 GQA 242.3k、24L 197.6k 与全宽 d=896 输出头及 5.43× SwiGLU）精修前即达 100% 精确 GQA 分组、SwiGLU 符号与零查询归层（q=0）；24L 仅 453k 查询（2.29 次/参），未见连续 ≤ 1.61e-5、RoPE[16k] ≤ 8.00e-6、76 未见词 ≤ 3.30e-5、回量化 FP32 ≤ 3.83e-5。",
        "定量定位单轮原生 FP32 切向谱隙深度墙（LR-OV 谱隙自 L=32 的 12.53 降至 L=48 的 2.74 与 L=64 的 1.57 噪底）；24L 为窄宽度（d=72, d_ffn=12）随机权重模型。",
      ],
      en: [
        "Passes 38/38 targets across 2L–24L (incl. 16L multi-group GQA 242.3k, 24L 197.6k, full-width d=896 output head, and 5.43× SwiGLU) with 100% pre-polish GQA groups, SwiGLU signs, and zero-query layer order (q=0); 24L takes 453k queries (2.29/param) with unseen cont. ≤ 1.61e-5, RoPE[16k] ≤ 8.00e-6, 76 unseen tokens ≤ 3.30e-5, and FP32 copy ≤ 3.83e-5.",
        "Maps the single-shot native-FP32 tangential spectral-gap wall (LR-OV gap drops from 12.53 at 32L to 2.74 at 48L and 1.57 noise floor at 64L); 24L uses narrow random weights (d=72, d_ffn=12).",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP11",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP11_qwen25_deep24l_fp32_e2e.md",
  },
  {
    id: "lp-t5-dualstack-fp32-e2e",
    category: "encoder-decoder",
    scenario: "scenario-3",
    status: "experiment",
    isRealModel: false,
    model: "T5 style (2+2 / 2+3 / 3+3, d=12–32, Shared Rel. Bias + ReLU)",
    title: {
      zh: "LP12：T5 style 共享相对偏置 ReLU 双栈在线 FP64 & 原生 FP32 完全参数恢复",
      en: "LP12: Full Parameter Recovery of T5 Style Shared-Bias ReLU Dual-Stack Transformers in FP64 & Native FP32",
    },
    component: {
      zh: "编码器 + 解码器 + 跨栈 Cross-Attention + 全部 885 官方共享相对偏置桶",
      en: "Encoder + Decoder + Cross-Attention + all 885 official shared relative-bias buckets",
    },
    metric: {
      zh: "100% ReLU 符号 / FP64 参 ≤ 6.46e-12 / FP32 参 ≤ 5.17e-6（抗 κ ≤ 73,054）",
      en: "100% ReLU signs / FP64 param ≤ 6.46e-12 / FP32 param ≤ 5.17e-6 (survives κ ≤ 73,054)",
    },
    condition: {
      zh: "在线 FP64 & 原生 FP32 / 离线 FP64 · 38/38 靶标全过（每轮 4.2–31.1M 断言）",
      en: "Online FP64 & Native FP32 / Offline FP64 · 38/38 targets pass (4.2–31.1M ops/run)",
    },
    summary: {
      zh: "淘汰 110 位 mpmath 与 10¹⁴ 探针并彻底攻克编码器 ReLU 判号失败难题，以射影尾部 Jacobian 消去、截断白化联合特征束与单查询记忆 Cross 分头在在线 FP64 与原生 FP32 下实现 T5 style 双栈模型零硬编码端到端恢复。",
      en: "Eliminates 110-bit mpmath and 10¹⁴ probes and solves encoder ReLU sign-recovery failure; using projective Jacobian elimination, truncated-whitening joint pencils, and single-query memory cross-head splitting, achieves end-to-end dual-stack T5 style extraction in both FP64 and native FP32.",
    },
    evidence: {
      zh: [
        "38/38 靶标（2+2 d=32/16、非对称 2+3 d=12、深 3+3 d=16 含 4 高 κ 压测与 10 盲测）全部 100% ReLU 符号与 885 官方精确+对数共享偏置桶对齐；纯 FP64 最差参数 1.46–6.46e-12、未见 (24,26) ≤ 2.52e-11。",
        "在线原生 FP32 抗住 κ(B_enc[0]) = 73,054 极端病态层，最差规范参数 2.54–5.17e-6、400 条未见含 (24,26) FP32 副本 max_abs 5.62e-6–4.95e-5、精修后残差 < 1 FP32 ULP（8.48e-8–1.03e-7）；为缩减尺度随机权重双栈模型。",
      ],
      en: [
        "Across 38/38 targets (2+2 d=32/16, asymmetric 2+3 d=12, 3+3 d=16, incl. 4 ill-conditioned stress tests and 10 blind seeds), achieves 100% ReLU signs and aligns all 885 official exact+log shared buckets; FP64 worst param is 1.46–6.46e-12 (unseen (24,26) ≤ 2.52e-11).",
        "Online native FP32 survives κ(B_enc[0]) = 73,054, reaching worst canonical param 2.54–5.17e-6, unseen (24,26) FP32 copy max_abs 5.62e-6–4.95e-5, and sub-ULP post-polish residual (8.48e-8–1.03e-7); scaled-down random-weight dual-stack models.",
      ],
    },
    source: "Low-Precision Transformer Extraction Catalog",
    sourceShort: "LP12",
    paperUrl: "https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP12_t5_dualstack_fp32_e2e.md",
  },
  {
    id: 'gpt2-small-g01-full-canonical-fp64-logits',
    category: 'decoder-only',
    scenario: 'scenario-2',
    status: 'experiment',
    isRealModel: true,
    model: 'GPT-2 small (124M, 12L, d=768, V=50,257)',
    title: {
      zh: 'G01：从末位置 logits 恢复预训练 GPT-2 small（124M）的全部规范参数',
      en: 'G01: Recovering All Canonical Parameters of Pretrained GPT-2 small (124M) from Final-Position Logits',
    },
    component: {
      zh: '全部 12 层规范参数、1,024 个位置向量和 50,257 个词元的输出读出',
      en: 'Canonical parameters of all 12 blocks, 1,024 position vectors & 50,257-token readout',
    },
    metric: {
      zh: '144 头 + 36,864 神经元全归层 / WikiText-103 Top-1 100% (204,800/204,800)',
      en: '144 heads + 36,864 neurons exact block / WikiText-103 Top-1 100% (204,800/204,800)',
    },
    condition: {
      zh: '嵌入后连续向量 + 末位置 50,257 维 FP64 logits · 750,623,012 次查询（单卡 A100 ~15h）',
      en: 'Continuous post-lookup inputs + 50,257 final-position FP64 logits · 750,623,012 queries (~15h on 1×A100)',
    },
    summary: {
      zh: '在公开预训练 GPT-2 small（124M）上，嵌入查表后输入连续向量并仅读取末位置 50,257 个 FP64 logits，完整恢复全部 12 层规范参数，144 个注意力头和 36,864 个 GELU 神经元均归入原层，同时覆盖子层偏置、1,024 个位置向量和全部 50,257 个词元的输出读出。',
      en: 'On public pretrained GPT-2 small (124M), using continuous inputs after token lookup and only the 50,257 final-position FP64 logits, recovers all canonical parameters across all 12 blocks (all 144 heads and 36,864 GELU neurons assigned to their original blocks), plus sublayer biases, 1,024 position vectors, and the readout for all 50,257 tokens.',
    },
    evidence: {
      zh: [
        '层内匹配后最大相对误差：注意力头 5.5 × 10⁻⁷、GELU 神经元 8.7 × 10⁻⁵、输出层 6.2 × 10⁻¹³、位置向量 2.8 × 10⁻⁴；全部 144 个头与 36,864 个神经元均正确归层（750,623,012 次查询，单张 NVIDIA A100 约 15 小时）。',
        'WikiText-103 测试集 200 段 × 1,024 词元（204,800 个位置）首选词元全部一致；困惑度 29.019883 vs 29.019876（相对差 2.2 × 10⁻⁷），logits 相对误差中位数 7.1 × 10⁻⁷、最大值 9.5 × 10⁻³；复用原输入词嵌入表的一次 80 词元续写完全一致。',
        '与站内条目关系：LP08 在原生 FP32 下报告同一预训练模型的部分恢复（约 52% 规范自由度），LP10 在 1–6 层随机权重 GPT-2 类模型上报告完整恢复；本条目记录真实预训练 GPT-2 small 在 FP64 输出下全部 12 层的完整恢复，较低精度、受限输出及更大模型仍待验证。',
      ],
      en: [
        'After within-block matching, max relative errors are 5.5 × 10⁻⁷ for heads, 8.7 × 10⁻⁵ for GELU neurons, 6.2 × 10⁻¹³ for the output layer, and 2.8 × 10⁻⁴ for position vectors; all 144 heads and 36,864 neurons are assigned to their correct blocks (750,623,012 queries, ~15h on one NVIDIA A100).',
        'Top-1 next-token predictions match at all 204,800 WikiText-103 test positions (200 sequences × 1,024 tokens); perplexity is 29.019883 vs. 29.019876 (rel. diff 2.2 × 10⁻⁷), median/max rel. logit error is 7.1 × 10⁻⁷ / 9.5 × 10⁻³, and an 80-token continuation matches using the original input token embeddings.',
        'Related results: LP08 reports native FP32 partial recovery (~52% of canonical DoFs) on the same pretrained model, and LP10 reports full recovery on 1–6-block randomly weighted GPT-2-style models; this achieves full 12-block recovery of pretrained GPT-2 small with FP64 outputs, leaving lower precision, restricted outputs, and larger models open.',
      ],
    },
    source: GPT2_FP64_SOURCE,
    sourceShort: 'G01',
    paperUrl: GPT2_FP64_REPORT_URL,
    articleUrl: GPT2_FP64_PAPER_URL,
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

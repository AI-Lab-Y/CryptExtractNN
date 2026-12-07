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

const GEMMA_CATALOG_BASE =
  'https://github.com/CangXiXi/CryptExtraction-NN/blob/main/catalog/gemma-attacks/scenarios'
const GEMMA_SOURCE = 'Gemma Attacks Catalog (Scenario 1)'

const BERT_CATALOG_BASE =
  'https://github.com/CangXiXi/CryptExtraction-NN/blob/main/catalog/bert-attacks/scenarios'
const BERT_SOURCE = 'BERT Attacks Catalog'

const MULTILAYER_REPORT_URL =
  'https://github.com/CangXiXi/CryptExtraction-NN/blob/main/catalog/multilayer-transformers/README.md'
const MULTILAYER_SOURCE = 'Lin et al. · Cryptology ePrint 2026/3082'

const DEEP_FP64_REPORT_URL =
  'https://github.com/CangXiXi/CryptExtraction-NN/blob/main/catalog/deep-transformers-fp64/README.md'
const DEEP_FP64_SOURCE = 'Lin et al. · Deep Transformers (Float64)'

export const extractionResults: ExtractionResult[] = [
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
  {
    id: 'bert-b01-preln-continuous-e2e',
    category: 'encoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    model: 'Pre-LN BERT (L=1,2, d=16)',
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
    model: 'Synthetic Post-LN BERT (2/12, V=32)',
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
    model: 'Synthetic Post-LN BERT (2/12, V=32)',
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
    model: 'Synthetic Post-LN BERT (2/12, V=32)',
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
    model: 'Pre-LN vs. Post-LN BERT (2/12, V=32)',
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
    id: 'multilayer-m01-2-to-5-layers',
    category: 'decoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    model: 'Causal Transformer (2–5L, d=12–20, RoPE+SwiGLU)',
    title: {
      zh: 'M01：2–5 层无偏置因果 Transformer 全层投影权重黑盒恢复',
      en: 'M01: Full-Layer Black-Box Recovery of 2–5-Layer Bias-Free Causal Transformers',
    },
    component: { zh: '全层 7 类投影矩阵 (Q/K/V/O + Gate/Up/Down)', en: 'All 7 projection families across all layers' },
    metric: { zh: '最大权重误差 3.51e-9–3.50e-7', en: 'Max weight err 3.51e-9–3.50e-7' },
    condition: { zh: '连续输入 + 最终残差 (binary128) · 0.67M–2.74M 次查询', en: 'Continuous input + final residual (binary128) · 0.67M–2.74M queries' },
    summary: {
      zh: '首次针对带 pre-RMSNorm、RoPE 因果多头注意力与 SwiGLU FFN 的多层无偏置因果 Transformer 实现全层全部 7 类投影矩阵黑盒提取，核心基于尺度缩放层解耦与次阶交互重建。',
      en: 'First black-box recovery of all seven projection families across multiple layers of a bias-free causal Transformer (pre-RMSNorm, RoPE, SwiGLU) via input-scaling layer decoupling and next-order interaction reconstruction.',
    },
    evidence: {
      zh: [
        'Table 5 覆盖 6 组 2–5 层合成配置：2L/d=12 (668k 查询，权重误差 3.508e-9)、2L/d=16 (1.31M，1.181e-8)、3L/d=12 (944k/929k，3.955e-9/1.467e-8)、4L/d=16 (1.65M，1.556e-8)、5L/d=20 (2.74M，3.504e-7)。',
        '1,220 条长度 ≤ 11 独立测试序列的最大输出残差为 5.293e-9 至 5.513e-7；前向与差分采用 binary128，插值与矩阵分解采用 binary64。',
      ],
      en: [
        'Table 5 across six 2–5-layer synthetic targets: 2L/d=12 (668k queries, 3.508e-9), 2L/d=16 (1.31M, 1.181e-8), 3L/d=12 (944k/929k, 3.955e-9/1.467e-8), 4L/d=16 (1.65M, 1.556e-8), 5L/d=20 (2.74M, 3.504e-7).',
        'Max output error over 1,220 test sequences (len ≤ 11) is 5.293e-9 to 5.513e-7; forward evaluations use binary128 and linear algebra uses binary64.',
      ],
    },
    source: MULTILAYER_SOURCE,
    sourceShort: 'M01',
    paperUrl: MULTILAYER_REPORT_URL,
  },
  {
    id: 'multilayer-m02-6-layers',
    category: 'decoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    model: 'Causal Transformer (6L, d=20, 2×10, FFN=40)',
    title: {
      zh: 'M02：6 层因果 Transformer 全层 24,000 投影权重恢复（ePrint 2026/3082）',
      en: 'M02: 6-Layer Causal Transformer Full Recovery of 24,000 Weights (ePrint 2026/3082)',
    },
    component: { zh: '全 6 层 7 类投影权重 (24,000 参数)', en: 'All 6-layer projections (24,000 weights)' },
    metric: { zh: '权重误差 2.16e-4 / 输出误差 2.39e-5', en: 'Weight err 2.16e-4 / Output err 2.39e-5' },
    condition: { zh: '连续输入 + 最终残差 (binary128) · 4.99M 次序列查询', en: 'Continuous input + final residual (binary128) · 4.99M queries' },
    summary: {
      zh: '在层解耦框架下实现最深 6 层（隐层宽度 20、每层 2 头 × 10 维、FFN 宽度 40）无偏置因果 Transformer 的端到端等价网络重建。',
      en: 'Deepest target recovered under the layer-decoupling framework: a 6-layer bias-free causal Transformer (d=20, 2×10 heads, FFN=40, 24,000 projection weights) reconstructed end-to-end.',
    },
    evidence: {
      zh: [
        '使用 4,994,322 次完整序列查询恢复全部 24,000 个投影权重（至多相差函数保持对称变换）。',
        '对齐后最大权重绝对误差 2.164 × 10⁻⁴，1,220 条测试序列最大最终残差误差 2.392 × 10⁻⁵；查询与算术预算对维度呈多项式级。',
      ],
      en: [
        'Recovers all 24,000 projection weights up to function-preserving symmetries using 4,994,322 complete sequence queries.',
        'Max aligned weight error 2.164 × 10⁻⁴ and max output error 2.392 × 10⁻⁵ over 1,220 test sequences, with polynomial query and arithmetic complexity.',
      ],
    },
    source: MULTILAYER_SOURCE,
    sourceShort: 'M02',
    paperUrl: MULTILAYER_REPORT_URL,
  },
  {
    id: 'deep-fp64-d01-12-to-24-layers-d32',
    category: 'decoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    model: 'Deep Causal Transformer (12–24L, d=32, 4×8, FFN=48)',
    title: {
      zh: 'D01：12–24 层深度因果 Transformer Float64 端到端全层恢复（最高 208.9k 权重）',
      en: 'D01: Float64 End-to-End Recovery of 12–24-Layer Deep Causal Transformers (d=32)',
    },
    component: { zh: '全 12–24 层投影权重与层级归属', en: 'All 12–24-layer projections & layer order' },
    metric: { zh: '24L 权重误差 8.10e-6 / 输出 4.99e-7', en: '24L weight err 8.10e-6 / Output 4.99e-7' },
    condition: { zh: '纯 Float64 前向 · 4.49M–15.69M 次序列查询', en: 'Float64 forward · 4.49M–15.69M sequence queries' },
    summary: {
      zh: '无需 binary128 高精度，仅用标准 float64 前向评估结合低秩值-输出映射分离注意力头、一/二阶变分识别 SwiGLU 神经元与无矩阵层序求解，将全层恢复推进至 24 层深度。',
      en: 'Using standard float64 forward evaluations only, separates attention heads via low-rank value-output maps, identifies SwiGLU neurons via 1st/2nd-order variation, and assigns layers matrix-free up to 24 layers.',
    },
    evidence: {
      zh: [
        'Table 6（d=32，4 头×8 维，48 FFN 神经元）：12L (104k 权重，4.49M 查询，权重 1.21e-6)、16L (139k，7.51M，1.92e-6)、20L (174k，11.18M，3.66e-6)、24L (208,896 权重，15.69M 查询，权重 8.10e-6 / 输出 4.99e-7)。',
        '所有配置均通过结构校验与 10⁻⁵ 误差门槛；评估对象为随机高斯初始化权重，训练后权重表现仍待开放研究。',
      ],
      en: [
        'Table 6 (d=32, 4×8 heads, 48 FFN): 12L (104k weights, 4.49M queries, 1.21e-6), 16L (139k, 7.51M, 1.92e-6), 20L (174k, 11.18M, 3.66e-6), 24L (208,896 weights, 15.69M queries, 8.10e-6 weight / 4.99e-7 output).',
        'Every target meets structural checks and the 10⁻⁵ criterion under random Gaussian weights; trained checkpoints remain open.',
      ],
    },
    source: DEEP_FP64_SOURCE,
    sourceShort: 'D01',
    paperUrl: DEEP_FP64_REPORT_URL,
  },
  {
    id: 'deep-fp64-d02-8-to-12-layers-d128',
    category: 'decoder-only',
    scenario: 'scenario-3',
    status: 'experiment',
    model: 'Deep Causal Transformer (8–12L, d=128, 8×16, FFN=256)',
    title: {
      zh: 'D02：8–12 层宽深度因果 Transformer Float64 全层恢复（最高 197 万参数）',
      en: 'D02: Float64 End-to-End Recovery of 8–12-Layer Wide Transformers (up to 1.97M Weights)',
    },
    component: { zh: '全 8–12 层投影权重（最高 1,966,080 参数）', en: 'All 8–12-layer projections (up to 1.97M weights)' },
    metric: { zh: '12L 权重误差 3.93e-7 / 输出 1.04e-6', en: '12L weight err 3.93e-7 / Output 1.04e-6' },
    condition: { zh: '纯 Float64 前向 · 6.99M–13.72M 次序列查询', en: 'Float64 forward · 6.99M–13.72M sequence queries' },
    summary: {
      zh: '在标准 float64 下将全层参数恢复扩展至隐层宽度 128、每层 8 注意力头与 256 FFN 神经元规模，完整恢复 12 层共 1,966,080 个投影权重并将全部头与神经元准确归层。',
      en: 'Scales float64 end-to-end parameter recovery to hidden width 128 (8×16 heads, 256 FFN neurons), recovering all 1,966,080 projection weights across 12 layers with exact layer assignment.',
    },
    evidence: {
      zh: [
        'Table 6（d=128）：8 层（1,310,720 权重，6.99M 查询）最大权重误差 1.31 × 10⁻⁷、输出误差 2.01 × 10⁻⁷；12 层（1,966,080 权重，13.72M 查询）最大权重误差 3.93 × 10⁻⁷、输出误差 1.04 × 10⁻⁶。',
        'd = 128 配置跳过组件层序前的联合预拟合，仅在组装后执行最终微调，全部满足 10⁻⁵ 误差标准。',
      ],
      en: [
        'Table 6 (d=128): 8L (1,310,720 weights, 6.99M queries) reaches 1.31e-7 weight / 2.01e-7 output error; 12L (1,966,080 weights, 13.72M queries) reaches 3.93e-7 weight / 1.04e-6 output error.',
        'Width-128 runs skip pre-assembly joint refinement and use a single final fit, satisfying the 10⁻⁵ criterion across 1,220 held-out sequences.',
      ],
    },
    source: DEEP_FP64_SOURCE,
    sourceShort: 'D02',
    paperUrl: DEEP_FP64_REPORT_URL,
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

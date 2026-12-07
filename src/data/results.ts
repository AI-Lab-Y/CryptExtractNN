export type Language = 'zh' | 'en'
export type ArchitectureCategory =
  | 'decoder-only'
  | 'encoder-only'
  | 'encoder-decoder'
  | 'prefix-decoder'
export type ThreatScenario = 'scenario-1' | 'scenario-2' | 'scenario-3'
export type ResultStatus = 'experiment' | 'estimate'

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
]

export const categoryMeta: Record<ArchitectureCategory, CategoryMeta> = {
  'decoder-only': {
    id: 'decoder-only',
    label: { zh: 'Decoder-only', en: 'Decoder-only' },
    description: {
      zh: '因果自回归解码器架构（如 GPT 系列、Pythia、LLaMA 等）',
      en: 'Causal autoregressive decoder architectures (e.g., GPT family, Pythia, LLaMA)',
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
      zh: '序列到序列编解码架构（如 T5、BART、Flan-T5 等）',
      en: 'Sequence-to-sequence encoder–decoder architectures (e.g., T5, BART, Flan-T5)',
    },
  },
  'prefix-decoder': {
    id: 'prefix-decoder',
    label: { zh: 'Prefix-decoder', en: 'Prefix-decoder' },
    description: {
      zh: '前缀双向 + 后缀因果解码器架构（如 GLM、UniLM、U-PaLM 等）',
      en: 'Prefix-bidirectional, target-causal decoder architectures (e.g., GLM, UniLM, U-PaLM)',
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
]

export const bibtex = `@inproceedings{carlini2024stealing,
  title     = {Stealing Part of a Production Language Model},
  author    = {Carlini, Nicholas and Paleka, Daniel and Dvijotham, Krishnamurthy and others},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  year      = {2024},
  eprint    = {2403.06634},
  archivePrefix = {arXiv}
}`

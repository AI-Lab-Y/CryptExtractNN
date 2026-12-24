import type { Language } from '../data/results'

interface InferenceWorkflowDiagramProps {
  lang: Language
}

const copy = {
  zh: {
    ariaLabel: 'Transformer 典型推理工作流程与不同威胁场景下的攻击者访问边界',
    mainTitle: 'Transformer 典型推理工作流程',
    blackboxLabel: '模型黑盒内部（核心参数区域）',
    sectionTitle: '不同威胁场景下的攻击者访问边界',
    sectionMaskX: 350,
    sectionMaskW: 420,
    b1Title: ['① 输入文字'],
    b1Sub: ['自然语言输入'],
    b2Title: ['② Token化'],
    b2Sub: ['切分为词元'],
    b3Title: ['③ 连续向量'],
    b3Sub: ['词嵌入向量'],
    b4Title: ['④ 模型核心计算'],
    b4Sub: ['单栈 / 双栈', '参数网络处理'],
    pill: '内部表示',
    b5Title: ['⑤ 输出表示 /', '任务分数 / 概率'],
    b5Sub: ['依任务与输出头而定'],
    b6Title: ['⑥ 任务输出'],
    b6Sub: ['表示、分类', '或文字'],
    baseline: '常规接口（对照）：输入自然语言文字，仅可见最终任务输出（表示、分类或文字）',
    baselineMaskX: 168,
    baselineMaskW: 784,
    sc1Title: '场景 1',
    sc1Sub: '贴近现实 API',
    sc1InLabel: '输入端：',
    sc1InText: '选择文本 Token',
    sc1OutLabel: '输出端：',
    sc1OutText: '可获得对应输出头的分数 / 概率向量（部分模型已验证输出层恢复）',
    sc2Title: '场景 2',
    sc2Sub: '强输入 + 输出分数',
    sc2InLabel: '输入端：',
    sc2InText: '直接控制连续向量（可辅以少量 Token）',
    sc2OutLabel: '输出端：',
    sc2OutText: '可获得对应输出头的分数 / 概率向量',
    sc3Title: '场景 3',
    sc3Sub: '强输入 + 内部输出',
    sc3InLabel: '输入端：',
    sc3InText: '直接控制连续向量',
    sc3OutLabel: '输出端：',
    sc3OutText: '可获得核心网络内部输出表示（最强实验室假设）',
    legendInput: '输入控制点',
    legendOutput: '输出观测点',
    legendOrder: '自上而下，攻击者访问权限逐步增强。',
    footnote1:
      '注：三类场景表示不同的攻击者访问接口，原则上可定义于各类 Transformer；不同架构下的理论结果与实验验证覆盖范围并不相同。',
    footnote2: 'Encoder–decoder 还需分别说明 Encoder 与 Decoder 的输入控制及输出观测位置。',
  },
  en: {
    ariaLabel: 'Typical Transformer Inference Workflow and Adversary Access Boundaries Across Threat Scenarios',
    mainTitle: 'Typical Transformer Inference Workflow',
    blackboxLabel: 'Model Black-Box Interior (Core Parameters)',
    sectionTitle: 'Adversary Access Boundaries Across Threat Scenarios',
    sectionMaskX: 300,
    sectionMaskW: 520,
    b1Title: ['① Input Text'],
    b1Sub: ['Natural language', 'input'],
    b2Title: ['② Tokenization'],
    b2Sub: ['Split into', 'tokens'],
    b3Title: ['③ Continuous', 'Vectors'],
    b3Sub: ['Token embeddings'],
    b4Title: ['④ Core Model', 'Computation'],
    b4Sub: ['Single- / dual-stack', 'parameter processing'],
    pill: 'Internal Rep.',
    b5Title: ['⑤ Output Rep. /', 'Task Scores / Probs'],
    b5Sub: ['Task- & head-dependent'],
    b6Title: ['⑥ Task Output'],
    b6Sub: ['Rep., labels,', 'or text'],
    baseline: 'Standard Interface (Baseline): Natural language input, only final task output visible',
    baselineMaskX: 210,
    baselineMaskW: 700,
    sc1Title: 'Scenario 1',
    sc1Sub: 'Realistic API',
    sc1InLabel: 'Input: ',
    sc1InText: 'Choose text tokens',
    sc1OutLabel: 'Output: ',
    sc1OutText: 'Access head-dependent score / probability vectors (output-layer recovery verified on select models)',
    sc2Title: 'Scenario 2',
    sc2Sub: 'Strong Input + Logits',
    sc2InLabel: 'Input: ',
    sc2InText: 'Directly control continuous embeddings (optionally with a few tokens)',
    sc2OutLabel: 'Output: ',
    sc2OutText: 'Access head-dependent score / probability vectors',
    sc3Title: 'Scenario 3',
    sc3Sub: 'Strong Input + Internal Rep.',
    sc3InLabel: 'Input: ',
    sc3InText: 'Directly control continuous embeddings',
    sc3OutLabel: 'Output: ',
    sc3OutText: 'Access internal core-network representations (strongest lab assumption)',
    legendInput: 'Input Control Point',
    legendOutput: 'Output Observation Point',
    legendOrder: 'Adversary access increases progressively from top to bottom.',
    footnote1:
      'Note: The three scenarios define distinct adversary access interfaces applicable in principle across Transformer families, though theoretical results',
    footnote2:
      'and empirical verification coverage vary by architecture; encoder–decoder models further distinguish encoder vs. decoder control and observation points.',
  },
} as const

function renderLines(
  lines: readonly string[],
  x: number,
  singleY: number,
  multiStartY: number,
  lineGap: number,
  className: string,
) {
  const startY = lines.length === 1 ? singleY : multiStartY
  return lines.map((line, i) => (
    <text key={`${line}-${i}`} x={x} y={startY + i * lineGap} textAnchor="middle" className={className}>
      {line}
    </text>
  ))
}

export function InferenceWorkflowDiagram({ lang }: InferenceWorkflowDiagramProps) {
  const c = copy[lang]

  return (
    <svg className="workflow-svg" viewBox="0 0 1120 842" role="img" aria-label={c.ariaLabel}>
      <defs>
        <marker
          id="wf-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#182234" />
        </marker>
      </defs>

      {/* Layer 1: Canvas background & Scenario row bands */}
      <rect x="0" y="0" width="1120" height="842" rx="14" fill="#ffffff" />
      <rect x="16" y="432" width="1088" height="92" rx="8" fill="#f7f9fc" />
      <rect x="16" y="636" width="1088" height="92" rx="8" fill="#f7f9fc" />

      {/* Main Title */}
      <text x="560" y="42" textAnchor="middle" className="wf-title">
        {c.mainTitle}
      </text>

      {/* Layer 2: Black-box interior dashed container */}
      <rect x="298" y="60" width="654" height="202" rx="10" className="wf-blackbox" />
      <text x="625" y="88" textAnchor="middle" className="wf-blackbox-label">
        {c.blackboxLabel}
      </text>

      {/* Horizontal divider */}
      <line x1="24" y1="286" x2="1096" y2="286" className="wf-divider" />

      {/* Layer 3: Continuous vertical alignment guides (above row bands, behind nodes & arrows) */}
      <line x1="88" y1="242" x2="88" y2="352" className="wf-guide" />
      <line x1="230" y1="242" x2="230" y2="452" className="wf-guide" />
      <line x1="378" y1="242" x2="378" y2="660" className="wf-guide" />
      <line x1="702" y1="185" x2="702" y2="660" className="wf-guide" />
      <line x1="846" y1="242" x2="846" y2="556" className="wf-guide" />
      <line x1="1018" y1="242" x2="1018" y2="352" className="wf-guide" />

      {/* Clean white pills behind subtitle & baseline caption so guides never cut through text */}
      <rect x={c.sectionMaskX} y="298" width={c.sectionMaskW} height="28" rx="4" fill="#ffffff" />
      <text x="560" y="318" textAnchor="middle" className="wf-section-title">
        {c.sectionTitle}
      </text>

      <rect x={c.baselineMaskX} y="370" width={c.baselineMaskW} height="28" rx="4" fill="#ffffff" />

      {/* Layer 4: Workflow nodes */}
      {/* Box ① Input Text */}
      <rect x="28" y="106" width="120" height="136" rx="8" className="wf-node" />
      {renderLines(c.b1Title, 88, 154, 148, 20, 'wf-node-title')}
      {renderLines(c.b1Sub, 88, 198, 192, 18, 'wf-node-sub')}

      {/* Arrow ① -> ② */}
      <line x1="148" y1="174" x2="164" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ② Tokenization */}
      <rect x="168" y="106" width="124" height="136" rx="8" className="wf-node" />
      {renderLines(c.b2Title, 230, 154, 148, 20, 'wf-node-title')}
      {renderLines(c.b2Sub, 230, 198, 192, 18, 'wf-node-sub')}

      {/* Arrow ② -> ③ */}
      <line x1="292" y1="174" x2="308" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ③ Continuous Vectors */}
      <rect x="312" y="106" width="132" height="136" rx="8" className="wf-node" />
      {renderLines(c.b3Title, 378, 154, 148, 20, 'wf-node-title')}
      {renderLines(c.b3Sub, 378, 202, 196, 18, 'wf-node-sub')}

      {/* Arrow ③ -> ④ */}
      <line x1="444" y1="174" x2="460" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ④ Core Model Computation */}
      <rect x="464" y="106" width="184" height="136" rx="8" className="wf-node wf-node-core" />
      {renderLines(c.b4Title, 556, 154, 148, 20, 'wf-node-title')}
      {renderLines(c.b4Sub, 556, 202, 198, 18, 'wf-node-sub')}

      {/* Internal Representation badge & arrow ④ -> ⑤ */}
      <rect x="654" y="131" width="96" height="34" rx="5" className="wf-pill" />
      <text x="702" y="152" textAnchor="middle" className="wf-pill-text">
        {c.pill}
      </text>
      <line x1="648" y1="179" x2="752" y2="179" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <circle cx="702" cy="179" r="6" fill="#182234" />

      {/* Box ⑤ Output Rep. / Task Scores / Probs */}
      <rect x="756" y="106" width="180" height="136" rx="8" className="wf-node" />
      {renderLines(c.b5Title, 846, 154, 148, 20, 'wf-node-title')}
      {renderLines(c.b5Sub, 846, 204, 198, 18, 'wf-node-sub')}

      {/* Arrow ⑤ -> ⑥ */}
      <line x1="936" y1="174" x2="954" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ⑥ Task Output */}
      <rect x="958" y="106" width="120" height="136" rx="8" className="wf-node" />
      {renderLines(c.b6Title, 1018, 154, 148, 20, 'wf-node-title')}
      {renderLines(c.b6Sub, 1018, 198, 194, 18, 'wf-node-sub')}

      {/* Baseline row */}
      <circle cx="88" cy="352" r="7" fill="#182234" />
      <line
        x1="98"
        y1="352"
        x2="1003"
        y2="352"
        className="wf-arrow wf-arrow-dashed"
        markerEnd="url(#wf-arrow)"
      />
      <polygon points="1018,343 1027,352 1018,361 1009,352" fill="#182234" />
      <text x="560" y="390" textAnchor="middle" className="wf-baseline-main">
        {c.baseline}
      </text>

      {/* Scenario 1 */}
      <rect x="28" y="446" width="172" height="64" rx="7" className="wf-sc-box wf-sc-1" />
      <text x="114" y="472" textAnchor="middle" className="wf-sc-title">
        {c.sc1Title}
      </text>
      <text x="114" y="494" textAnchor="middle" className="wf-sc-sub">
        {c.sc1Sub}
      </text>
      <circle cx="230" cy="452" r="7" fill="#182234" />
      <line x1="238" y1="452" x2="831" y2="452" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <polygon points="846,443 855,452 846,461 837,452" fill="#182234" />
      <rect x="220" y="468" width="868" height="48" rx="4" fill="#f7f9fc" />
      <text x="224" y="485" className="wf-desc">
        <tspan fontWeight="700">{c.sc1InLabel}</tspan>
        {c.sc1InText}
      </text>
      <text x="224" y="510" className="wf-desc">
        <tspan fontWeight="700">{c.sc1OutLabel}</tspan>
        {c.sc1OutText}
      </text>

      {/* Scenario 2 */}
      <rect x="28" y="548" width="172" height="64" rx="7" className="wf-sc-box wf-sc-2" />
      <text x="114" y="574" textAnchor="middle" className="wf-sc-title">
        {c.sc2Title}
      </text>
      <text x="114" y="596" textAnchor="middle" className="wf-sc-sub">
        {c.sc2Sub}
      </text>
      <circle cx="378" cy="556" r="7" fill="#182234" />
      <line x1="386" y1="556" x2="831" y2="556" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <polygon points="846,547 855,556 846,565 837,556" fill="#182234" />
      <rect x="368" y="571" width="690" height="48" rx="4" fill="#ffffff" />
      <text x="372" y="588" className="wf-desc">
        <tspan fontWeight="700">{c.sc2InLabel}</tspan>
        {c.sc2InText}
      </text>
      <text x="372" y="613" className="wf-desc">
        <tspan fontWeight="700">{c.sc2OutLabel}</tspan>
        {c.sc2OutText}
      </text>

      {/* Scenario 3 */}
      <rect x="28" y="650" width="172" height="64" rx="7" className="wf-sc-box wf-sc-3" />
      <text x="114" y="676" textAnchor="middle" className="wf-sc-title wf-sc-title-dark">
        {c.sc3Title}
      </text>
      <text x="114" y="698" textAnchor="middle" className="wf-sc-sub wf-sc-sub-dark">
        {c.sc3Sub}
      </text>
      <circle cx="378" cy="660" r="7" fill="#182234" />
      <line x1="386" y1="660" x2="687" y2="660" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <polygon points="702,651 711,660 702,669 693,660" fill="#182234" />
      <text x="372" y="691" className="wf-desc">
        <tspan fontWeight="700">{c.sc3InLabel}</tspan>
        {c.sc3InText}
      </text>
      <text x="372" y="716" className="wf-desc">
        <tspan fontWeight="700">{c.sc3OutLabel}</tspan>
        {c.sc3OutText}
      </text>

      {/* Legend footer */}
      <line x1="24" y1="742" x2="1096" y2="742" className="wf-divider" />
      <circle cx="156" cy="766" r="6" fill="#182234" />
      <text x="172" y="771" className="wf-legend">
        {c.legendInput}
      </text>
      <polygon points="366,759 373,766 366,773 359,766" fill="#182234" />
      <text x="382" y="771" className="wf-legend">
        {c.legendOutput}
      </text>
      <text x="606" y="771" className="wf-legend-note">
        {c.legendOrder}
      </text>

      {/* Rigorous scope footnote */}
      <text x="560" y="802" textAnchor="middle" className="wf-footnote">
        {c.footnote1}
      </text>
      <text x="560" y="822" textAnchor="middle" className="wf-footnote">
        {c.footnote2}
      </text>
    </svg>
  )
}

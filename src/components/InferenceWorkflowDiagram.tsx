import type { Language } from '../data/results'

interface InferenceWorkflowDiagramProps {
  lang: Language
}

const diagramCopy = {
  zh: {
    ariaLabel: 'Transformer 典型推理流程与三类访问场景',
    upperTitle: '典型推理流程',
    blackboxLabel: '模型黑盒内部（核心参数区域）',
    blackboxLabelWidth: 210,
    steps: [
      { title: '输入文字', sub: '自然语言输入' },
      { title: 'Token 化', sub: '切分为文本词元' },
      { title: '连续向量', sub: '词嵌入表示' },
      { title: '模型核心计算', sub: '单栈 / 双栈参数网络处理' },
      { title: '表示 / 分数 / 概率', sub: '依任务与输出头而定' },
      { title: '任务输出', sub: '表示、分类或文字' },
    ],
    pills: {
      s1In: 'S1 输入',
      s23In: 'S2 / S3 输入',
      s3Out: 'S3 输出：内部表示',
      s12Out: 'S1 / S2 输出',
    },
    lowerTitle: '三类访问场景（输入控制 → 输出观测）',
    escalation: '攻击者访问权限逐步增强 →',
    scenarios: [
      {
        title: '场景 1 | 贴近现实 API',
        flow: '文本 Token  →  分数 / 概率',
        note: '部分模型已验证输出层恢复',
      },
      {
        title: '场景 2 | 强输入 + 输出分数',
        flow: '连续向量  →  分数 / 概率',
        note: '可辅以少量 Token',
      },
      {
        title: '场景 3 | 强输入 + 内部输出',
        flow: '连续向量  →  内部表示',
        note: '最强实验室假设',
      },
    ],
  },
  en: {
    ariaLabel: 'Typical Transformer Inference Workflow and Three Access Scenarios',
    upperTitle: 'Typical Inference Workflow',
    blackboxLabel: 'Model Black-Box Interior (Core Parameters)',
    blackboxLabelWidth: 280,
    steps: [
      { title: 'Input Text', sub: 'Natural language input' },
      { title: 'Tokenization', sub: 'Split into text tokens' },
      { title: 'Continuous Vectors', sub: 'Token embeddings' },
      { title: 'Core Computation', sub: 'Single- / dual-stack layers' },
      { title: 'Rep. / Logits / Probs', sub: 'Task- & head-dependent' },
      { title: 'Task Output', sub: 'Rep., labels, or text' },
    ],
    pills: {
      s1In: 'S1 Input',
      s23In: 'S2 / S3 Input',
      s3Out: 'S3 Output: Internal Rep.',
      s12Out: 'S1 / S2 Output',
    },
    lowerTitle: 'Three Access Scenarios (Input Control → Output Observation)',
    escalation: 'Adversary access increases progressively →',
    scenarios: [
      {
        title: 'Scenario 1 | Realistic API',
        flow: 'Text Tokens  →  Logits / Probs',
        note: 'Output-layer recovery verified on select models',
      },
      {
        title: 'Scenario 2 | Strong Input + Logits',
        flow: 'Continuous Vectors  →  Logits / Probs',
        note: 'Optionally assisted by a few tokens',
      },
      {
        title: 'Scenario 3 | Strong Input + Internal Rep.',
        flow: 'Continuous Vectors  →  Internal Rep.',
        note: 'Strongest laboratory assumption',
      },
    ],
  },
} as const

const stepBoxes = [
  { x: 12, w: 158, core: false },
  { x: 206, w: 158, core: false },
  { x: 400, w: 160, core: false },
  { x: 596, w: 166, core: true },
  { x: 798, w: 162, core: false },
  { x: 996, w: 152, core: false },
] as const

const scenarioCards = [
  { x: 12, w: 365, accent: '#0d527d', clipId: 'wf-card-clip-1' },
  { x: 397, w: 366, accent: '#c87119', clipId: 'wf-card-clip-2' },
  { x: 783, w: 365, accent: '#a60f1d', clipId: 'wf-card-clip-3' },
] as const

export function InferenceWorkflowDiagram({ lang }: InferenceWorkflowDiagramProps) {
  const c = diagramCopy[lang]
  const labelMaskX = 680 - c.blackboxLabelWidth / 2

  return (
    <svg
      className="workflow-svg"
      viewBox="0 0 1160 356"
      role="img"
      aria-label={c.ariaLabel}
    >
      <defs>
        <marker
          id="wf-arrow-head"
          viewBox="0 0 10 10"
          refX="8.2"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto"
        >
          <path
            d="M 1.5 1.5 L 8.2 5 L 1.5 8.5"
            fill="none"
            stroke="#0d527d"
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </marker>
        {scenarioCards.map((card) => (
          <clipPath key={card.clipId} id={card.clipId}>
            <rect x={card.x} y={228} width={card.w} height={114} rx={10} />
          </clipPath>
        ))}
      </defs>

      {/* Clean white canvas */}
      <rect x="0" y="0" width="1160" height="356" rx="10" fill="#ffffff" />

      {/* Upper section heading */}
      <text x="12" y="25" className="wf-section-heading">
        {c.upperTitle}
      </text>

      {/* Dashed Black-Box Interior container spanning Boxes 3–5 and their pills */}
      <rect x="382" y="38" width="596" height="138" rx="12" className="wf-blackbox" />
      <rect
        x={labelMaskX}
        y="28"
        width={c.blackboxLabelWidth}
        height="18"
        rx="4"
        fill="#ffffff"
      />
      <text x="680" y="42" textAnchor="middle" className="wf-blackbox-label">
        {c.blackboxLabel}
      </text>

      {/* 6 Workflow Nodes + Arrows */}
      {stepBoxes.map((box, index) => {
        const step = c.steps[index]
        const cx = box.x + box.w / 2
        const nextBox = stepBoxes[index + 1]
        return (
          <g key={step.title}>
            <rect
              x={box.x}
              y={56}
              width={box.w}
              height={76}
              rx={10}
              className={box.core ? 'wf-node wf-node-core' : 'wf-node'}
            />
            <text x={cx} y={88} textAnchor="middle" className="wf-node-title">
              {step.title}
            </text>
            <text x={cx} y={113} textAnchor="middle" className="wf-node-sub">
              {step.sub}
            </text>

            {nextBox && (
              <line
                x1={box.x + box.w + 7}
                y1={94}
                x2={nextBox.x - 8}
                y2={94}
                className="wf-arrow"
                markerEnd="url(#wf-arrow-head)"
              />
            )}
          </g>
        )
      })}

      {/* Input / Output access badges under the workflow boxes */}
      {/* S1 Input under Box 2 (center = 285) */}
      <rect x="228" y="142" width="114" height="24" rx="5" fill="#0d527d" />
      <text x="285" y="158" textAnchor="middle" className="wf-badge-text">
        {c.pills.s1In}
      </text>

      {/* S2 / S3 Input under Box 3 (center = 480) */}
      <rect x="420" y="142" width="120" height="24" rx="5" fill="#c87119" />
      <text x="480" y="158" textAnchor="middle" className="wf-badge-text">
        {c.pills.s23In}
      </text>

      {/* S3 Output: Internal Rep. under right side of Box 4 / 4→5 boundary */}
      <rect x="640" y="142" width="156" height="24" rx="5" fill="#a60f1d" />
      <text x="718" y="158" textAnchor="middle" className="wf-badge-text">
        {c.pills.s3Out}
      </text>

      {/* S1 / S2 Output under Box 5 */}
      <rect x="808" y="142" width="126" height="24" rx="5" fill="#0d527d" />
      <text x="871" y="158" textAnchor="middle" className="wf-badge-text">
        {c.pills.s12Out}
      </text>

      {/* Lower section header */}
      <text x="12" y="212" className="wf-section-heading">
        {c.lowerTitle}
      </text>
      <text x="1148" y="212" textAnchor="end" className="wf-escalation">
        {c.escalation}
      </text>

      {/* Three Access Scenario Cards */}
      {scenarioCards.map((card, index) => {
        const item = c.scenarios[index]
        const textX = card.x + 24
        return (
          <g key={item.title}>
            <rect
              x={card.x}
              y={228}
              width={card.w}
              height={114}
              rx={10}
              className="wf-scenario-card"
            />
            <rect
              x={card.x}
              y={228}
              width={6}
              height={114}
              fill={card.accent}
              clipPath={`url(#${card.clipId})`}
            />
            <text
              x={textX}
              y={260}
              className="wf-scenario-title"
              style={{ fill: card.accent }}
            >
              {item.title}
            </text>
            <text x={textX} y={291} className="wf-scenario-flow">
              {item.flow}
            </text>
            <text x={textX} y={321} className="wf-scenario-note">
              {item.note}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

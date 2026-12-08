export function InferenceWorkflowDiagram() {
  return (
    <svg
      className="workflow-svg"
      viewBox="0 0 1120 790"
      role="img"
      aria-label="General LLM Inference Workflow and Adversary Access Boundaries Across Threat Scenarios"
    >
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
      <rect x="0" y="0" width="1120" height="790" rx="14" fill="#ffffff" />
      <rect x="16" y="432" width="1088" height="92" rx="8" fill="#f7f9fc" />
      <rect x="16" y="636" width="1088" height="92" rx="8" fill="#f7f9fc" />

      {/* Main Title */}
      <text x="560" y="42" textAnchor="middle" className="wf-title">
        General LLM Inference Workflow
      </text>

      {/* Layer 2: Black-box interior dashed container */}
      <rect x="298" y="60" width="654" height="202" rx="10" className="wf-blackbox" />
      <text x="625" y="88" textAnchor="middle" className="wf-blackbox-label">
        LLM Black-Box Interior (Core Parameters)
      </text>

      {/* Horizontal divider */}
      <line x1="24" y1="286" x2="1096" y2="286" className="wf-divider" />

      {/* Layer 3: Continuous vertical alignment guides (above row bands, behind nodes & arrows) */}
      {/* ① center = 88 -> Baseline dot */}
      <line x1="88" y1="242" x2="88" y2="352" className="wf-guide" />
      {/* ② center = 230 -> Scenario 1 dot */}
      <line x1="230" y1="242" x2="230" y2="452" className="wf-guide" />
      {/* ③ center = 378 -> Scenario 2 & 3 dots */}
      <line x1="378" y1="242" x2="378" y2="660" className="wf-guide" />
      {/* Internal Rep dot = 702 -> Scenario 3 diamond */}
      <line x1="702" y1="185" x2="702" y2="660" className="wf-guide" />
      {/* ⑤ center = 846 -> Scenario 1 & 2 diamonds */}
      <line x1="846" y1="242" x2="846" y2="556" className="wf-guide" />
      {/* ⑥ center = 1018 -> Baseline diamond */}
      <line x1="1018" y1="242" x2="1018" y2="352" className="wf-guide" />

      {/* Clean white pill behind section subtitle so guides never cut through text */}
      <rect x="305" y="298" width="510" height="28" rx="4" fill="#ffffff" />
      <text x="560" y="318" textAnchor="middle" className="wf-section-title">
        Adversary Access Boundaries Across Threat Scenarios
      </text>

      {/* Clean white pill behind baseline caption */}
      <rect x="242" y="370" width="636" height="48" rx="4" fill="#ffffff" />

      {/* Layer 4: Workflow nodes */}
      {/* Box ① Input Text */}
      <rect x="28" y="106" width="120" height="136" rx="8" className="wf-node" />
      <text x="88" y="152" textAnchor="middle" className="wf-node-title">
        ① Input Text
      </text>
      <text x="88" y="192" textAnchor="middle" className="wf-node-sub">
        Natural language
      </text>
      <text x="88" y="210" textAnchor="middle" className="wf-node-sub">
        input
      </text>

      {/* Arrow ① -> ② */}
      <line x1="148" y1="174" x2="164" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ② Tokenization */}
      <rect x="168" y="106" width="124" height="136" rx="8" className="wf-node" />
      <text x="230" y="152" textAnchor="middle" className="wf-node-title">
        ② Tokenization
      </text>
      <text x="230" y="192" textAnchor="middle" className="wf-node-sub">
        Split into
      </text>
      <text x="230" y="210" textAnchor="middle" className="wf-node-sub">
        tokens
      </text>

      {/* Arrow ② -> ③ */}
      <line x1="292" y1="174" x2="308" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ③ Continuous Vectors */}
      <rect x="312" y="106" width="132" height="136" rx="8" className="wf-node" />
      <text x="378" y="148" textAnchor="middle" className="wf-node-title">
        ③ Continuous
      </text>
      <text x="378" y="168" textAnchor="middle" className="wf-node-title">
        Vectors
      </text>
      <text x="378" y="204" textAnchor="middle" className="wf-node-sub">
        Token embeddings
      </text>

      {/* Arrow ③ -> ④ */}
      <line x1="444" y1="174" x2="460" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ④ Core LLM Computation */}
      <rect x="464" y="106" width="184" height="136" rx="8" className="wf-node wf-node-core" />
      <text x="556" y="148" textAnchor="middle" className="wf-node-title">
        ④ Core LLM
      </text>
      <text x="556" y="168" textAnchor="middle" className="wf-node-title">
        Computation
      </text>
      <text x="556" y="202" textAnchor="middle" className="wf-node-sub">
        Multi-layer parameter
      </text>
      <text x="556" y="220" textAnchor="middle" className="wf-node-sub">
        network processing
      </text>

      {/* Internal Representation badge & arrow ④ -> ⑤ */}
      <rect x="654" y="131" width="96" height="34" rx="5" className="wf-pill" />
      <text x="702" y="152" textAnchor="middle" className="wf-pill-text">
        Internal Rep.
      </text>
      <line x1="648" y1="179" x2="752" y2="179" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <circle cx="702" cy="179" r="6" fill="#182234" />

      {/* Box ⑤ Probability / Logit Vector */}
      <rect x="756" y="106" width="180" height="136" rx="8" className="wf-node" />
      <text x="846" y="148" textAnchor="middle" className="wf-node-title">
        ⑤ Probability /
      </text>
      <text x="846" y="168" textAnchor="middle" className="wf-node-title">
        Logit Vector
      </text>
      <text x="846" y="202" textAnchor="middle" className="wf-node-sub">
        Score distribution
      </text>
      <text x="846" y="220" textAnchor="middle" className="wf-node-sub">
        over vocabulary
      </text>

      {/* Arrow ⑤ -> ⑥ */}
      <line x1="936" y1="174" x2="954" y2="174" className="wf-arrow" markerEnd="url(#wf-arrow)" />

      {/* Box ⑥ Output Text */}
      <rect x="958" y="106" width="120" height="136" rx="8" className="wf-node" />
      <text x="1018" y="152" textAnchor="middle" className="wf-node-title">
        ⑥ Output Text
      </text>
      <text x="1018" y="192" textAnchor="middle" className="wf-node-sub">
        Selected output
      </text>
      <text x="1018" y="210" textAnchor="middle" className="wf-node-sub">
        token
      </text>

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
      <text x="560" y="387" textAnchor="middle" className="wf-baseline-main">
        Standard Interface (Baseline): Natural language input, only final output text visible
      </text>
      <text x="560" y="410" textAnchor="middle" className="wf-baseline-sub">
        (Real-world commercial chat mode; full parameter extraction not yet achieved)
      </text>

      {/* Scenario 1 */}
      <rect x="28" y="446" width="172" height="64" rx="7" className="wf-sc-box wf-sc-1" />
      <text x="114" y="472" textAnchor="middle" className="wf-sc-title">
        Scenario 1
      </text>
      <text x="114" y="494" textAnchor="middle" className="wf-sc-sub">
        Realistic API
      </text>
      <circle cx="230" cy="452" r="7" fill="#182234" />
      <line x1="238" y1="452" x2="831" y2="452" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <polygon points="846,443 855,452 846,461 837,452" fill="#182234" />
      <rect x="220" y="468" width="690" height="48" rx="4" fill="#f7f9fc" />
      <text x="224" y="485" className="wf-desc">
        <tspan fontWeight="700">Input:</tspan> Choose text tokens
      </text>
      <text x="224" y="510" className="wf-desc">
        <tspan fontWeight="700">Output:</tspan> Access token logit / probability vectors (partial output-layer recovery verified)
      </text>

      {/* Scenario 2 */}
      <rect x="28" y="548" width="172" height="64" rx="7" className="wf-sc-box wf-sc-2" />
      <text x="114" y="574" textAnchor="middle" className="wf-sc-title">
        Scenario 2
      </text>
      <text x="114" y="596" textAnchor="middle" className="wf-sc-sub">
        Strong Input + Logits
      </text>
      <circle cx="378" cy="556" r="7" fill="#182234" />
      <line x1="386" y1="556" x2="831" y2="556" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <polygon points="846,547 855,556 846,565 837,556" fill="#182234" />
      <rect x="368" y="571" width="560" height="48" rx="4" fill="#ffffff" />
      <text x="372" y="588" className="wf-desc">
        <tspan fontWeight="700">Input:</tspan> Directly control continuous embeddings (optionally with a few tokens)
      </text>
      <text x="372" y="613" className="wf-desc">
        <tspan fontWeight="700">Output:</tspan> Access token logit / probability vectors
      </text>

      {/* Scenario 3 */}
      <rect x="28" y="650" width="172" height="64" rx="7" className="wf-sc-box wf-sc-3" />
      <text x="114" y="676" textAnchor="middle" className="wf-sc-title wf-sc-title-dark">
        Scenario 3
      </text>
      <text x="114" y="698" textAnchor="middle" className="wf-sc-sub wf-sc-sub-dark">
        Strong Input + Internal Rep.
      </text>
      <circle cx="378" cy="660" r="7" fill="#182234" />
      <line x1="386" y1="660" x2="687" y2="660" className="wf-arrow" markerEnd="url(#wf-arrow)" />
      <polygon points="702,651 711,660 702,669 693,660" fill="#182234" />
      <text x="372" y="691" className="wf-desc">
        <tspan fontWeight="700">Input:</tspan> Directly control continuous embeddings
      </text>
      <text x="372" y="716" className="wf-desc">
        <tspan fontWeight="700">Output:</tspan> Access internal core-network representations (strongest lab assumption)
      </text>

      {/* Legend footer */}
      <line x1="24" y1="742" x2="1096" y2="742" className="wf-divider" />
      <circle cx="170" cy="767" r="6" fill="#182234" />
      <text x="186" y="772" className="wf-legend">
        Input Control Point
      </text>
      <polygon points="396,760 403,767 396,774 389,767" fill="#182234" />
      <text x="412" y="772" className="wf-legend">
        Output Observation Point
      </text>
      <text x="646" y="772" className="wf-legend-note">
        Note: Adversary access increases progressively from top to bottom.
      </text>
    </svg>
  )
}

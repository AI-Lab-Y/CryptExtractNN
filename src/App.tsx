import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowRight,
  ArrowUp,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Copy,
  Database,
  ExternalLink,
  Github,
  Menu,
  RotateCcw,
  Search,
  ShieldCheck,
  X,
} from 'lucide-react'
import { siteConfig } from './config'
import { InferenceWorkflowDiagram } from './components/InferenceWorkflowDiagram'
import {
  bibtex,
  categoryMeta,
  categoryOrder,
  extractionResults,
  scenarioMeta,
  scenarioOrder,
  type ArchitectureCategory,
  type ExtractionResult,
  type Language,
  type ThreatScenario,
} from './data/results'
import './App.css'

type CategoryFilter = 'all' | ArchitectureCategory
type ScenarioFilter = 'all' | ThreatScenario

const PAGE_SIZE = 10

const copy = {
  zh: {
    title: 'CryptExtractNN · 神经网络密码分析提取研究',
    skip: '跳到正文',
    brandTag: 'NEURAL CRYPTANALYSIS',
    teamBadge: '清华大学杨振宁高等研究院密码团队',
    workflowNav: '推理流程与场景',
    realModelsNav: '真实模型',
    results: '研究结果',
    method: '提取方法',
    verification: '验证规范',
    repository: 'GitHub 仓库',
    menuOpen: '打开菜单',
    menuClose: '关闭菜单',
    kicker: 'CRYPTANALYTIC EXTRACTION OF NEURAL NETWORKS',
    heroSubtitle: '面向神经网络的密码分析提取',
    heroDescription:
      '从密码分析视角研究各类神经网络模型机密性（涵盖 FCN、CNN 以及各类 Transformer 架构）：收录前沿攻击，让每一个公开结果都可定位、可比较、可复核。',
    browse: '浏览研究结果',
    learn: '了解提取方法',
    sourceData: '查看完整攻击目录',
    oracle: '黑盒 Oracle',
    queries: '区分性查询',
    recovery: '参数恢复',
    evidence: '证据归档',
    workflowLabel: 'INFERENCE WORKFLOW & THREAT SCENARIOS',
    workflowTitle: '大模型通用推理流程与威胁场景',
    realModelsLabel: 'REAL PRETRAINED MODELS',
    realModelsTitle: '真实模型提取结果',
    realModelsIntro:
      '以下条目均针对公开真实预训练开源权重（Gemma-3-270M、BERT-Tiny、Pythia-14M / 70M、GPT-2 Small）实测完成，点击任意卡片可查看完整实验边界与验证证据。',
    realModelBadge: '真实模型',
    styleModelBadge: '目标架构 & 缩减模型',
    realSearch: '搜索真实模型、类别、场景、指标或攻击目标…',
    realEmptyTitle: '没有匹配的真实模型结果',
    realEmptyText: '尝试更换关键词，或清除当前筛选条件。',
    indexLabel: 'PUBLIC RESEARCH INDEX',
    resultsTitle: '提取结果',
    all: '全部',
    allScenarios: '全部场景',
    category: '架构类别',
    scenario: '威胁场景',
    search: '搜索研究对象、类别、场景、指标或攻击目标…',
    searchLabel: '搜索结果',
    target: '研究对象',
    component: '攻击目标',
    metric: '核心结果',
    condition: '实验条件 / 成本',
    source: '资源 / 论文',
    paperPending: 'Paper 待补充',
    openPaper: '阅读论文',
    openReport: '打开结果详情',
    emptyTitle: '没有匹配的结果',
    emptyText: '尝试更换关键词，或清除当前类别筛选。',
    categoryPendingTitle: '暂未收录该架构类别的实验条目',
    categoryPendingText: '该分区已按架构类别预留，后续可在 src/data/results.ts 中补充对应的密码分析提取结果与验证证据。',
    viewAllCategories: '查看全部类别',
    reset: '重置筛选',
    showing: '当前显示',
    records: '条记录',
    perPage: '每页 10 条',
    prevPage: '上一页',
    nextPage: '下一页',
    pageNav: '分页导航',
    pageLabel: '第',
    pageUnit: '页',
    export: '导出当前结果',
    exported: 'CSV 文件已生成',
    experiment: '实验结果',
    estimate: '成本估算',
    theory: '理论刻画',
    methodLabel: 'METHODOLOGY',
    methodTitle: '从 Oracle 到可验证参数',
    methodIntro:
      '将神经网络模型输出视为密码分析中的 Oracle 响应，用统一的威胁模型和评价指标描述每一次提取（适用于 Transformer、FCN、CNN 等架构）。',
    steps: [
      {
        title: '观测输出边界',
        text: '记录 logits、logprobs、logit bias、置信度向量或 hard-label 等接口能力，先明确攻击者假设。',
      },
      {
        title: '构造区分查询',
        text: '围绕低秩结构、激活临界点或数值秩设计查询，同时统计查询数、输入规模与实际成本。',
      },
      {
        title: '恢复与对齐',
        text: '通过 SVD、最小二乘或差分方法恢复参数，在处理置换与缩放等对称性后报告可比较的误差。',
      },
      {
        title: '独立验证',
        text: '固定模型版本、随机种子与输入规范，归档脚本和摘要，并区分实验结果与理论估算。',
      },
    ],
    verificationLabel: 'REPRODUCIBILITY',
    verificationTitle: '每个数字都应可复核',
    verificationText:
      '结果发布不只是给出一个指标，还需要同时公开威胁模型、评价口径与证据边界。网站将这三类信息放在同一详情视图中。',
    checks: [
      '模型架构、版本与接口能力可追溯',
      '查询复杂度、费用和恢复精度分别报告',
      '实验观察与成本估算明确分栏',
    ],
    schema: 'RESULT ENTRY / 结果条目',
    schemaTarget: '目标模型、架构类别与版本',
    schemaMetric: '恢复对象与评价指标',
    schemaCost: '查询复杂度与实验条件',
    schemaEvidence: '论文、代码与验证材料',
    readPaper: '查看详细报告',
    copyBibtex: '复制 BibTeX',
    copied: 'BibTeX 已复制到剪贴板',
    copyFailed: '复制失败，请手动复制',
    footerText: '面向神经网络（涵盖 Transformer、FCN、CNN 等）的密码分析提取研究。',
    footerData: '攻击目录索引',
    licensePrefix: '本项目基于',
    licenseName: 'MIT 许可证',
    licenseSuffix: '开源发布，允许自由使用、修改与分发。',
    repoPending: 'GitHub 仓库待关联',
    backTop: '回到顶部',
    detailLabel: 'RESULT RECORD',
    detailExperiment: '公开文献 · 实验结果',
    detailEstimate: '公开文献 · 成本估算',
    detailTheory: '公开研究 · 理论刻画',
    detailSummary: '结果摘要',
    detailEvidence: '证据与边界',
    detailCondition: '实验条件',
    detailSource: '原始来源',
    close: '关闭详情',
  },
  en: {
    title: 'CryptExtractNN · Neural Network Extraction',
    skip: 'Skip to content',
    brandTag: 'NEURAL CRYPTANALYSIS',
    teamBadge: 'Cryptography Group, C. N. Yang IAS, Tsinghua University',
    workflowNav: 'Workflow & Scenarios',
    realModelsNav: 'Real Models',
    results: 'Results',
    method: 'Methodology',
    verification: 'Verification',
    repository: 'GitHub repository',
    menuOpen: 'Open menu',
    menuClose: 'Close menu',
    kicker: 'CRYPTANALYTIC EXTRACTION OF NEURAL NETWORKS',
    heroSubtitle: 'Cryptanalytic extraction of neural networks',
    heroDescription:
      'Studying the confidentiality of diverse neural network models from a cryptanalytic perspective—covering FCN, CNN, and Transformer architectures: curating frontier attacks so every published result is traceable, comparable, and verifiable.',
    browse: 'Browse research results',
    learn: 'Explore the methodology',
    sourceData: 'View full attack catalog',
    oracle: 'Black-box oracle',
    queries: 'Differential queries',
    recovery: 'Parameter recovery',
    evidence: 'Evidence archive',
    workflowLabel: 'INFERENCE WORKFLOW & THREAT SCENARIOS',
    workflowTitle: 'General LLM Inference Workflow & Threat Scenarios',
    realModelsLabel: 'REAL PRETRAINED MODELS',
    realModelsTitle: 'Real Model Extraction Results',
    realModelsIntro:
      'Evaluated directly on unmodified pretrained open-weight checkpoints (Gemma-3-270M, BERT-Tiny, Pythia-14M / 70M, and GPT-2 Small). Click any card for full verification bounds.',
    realModelBadge: 'Real Model',
    styleModelBadge: 'Target Arch. & Scaled Model',
    realSearch: 'Search real models, categories, scenarios, metrics, or attack targets…',
    realEmptyTitle: 'No matching real-model results',
    realEmptyText: 'Try another keyword or clear the current filters.',
    indexLabel: 'PUBLIC RESEARCH INDEX',
    resultsTitle: 'Extraction results',
    all: 'All',
    allScenarios: 'All scenarios',
    category: 'Architecture',
    scenario: 'Scenario',
    search: 'Search target models, categories, scenarios, metrics, or attack targets…',
    searchLabel: 'Search results',
    target: 'Target model',
    component: 'Attack target',
    metric: 'Headline result',
    condition: 'Conditions / cost',
    source: 'Resources',
    paperPending: 'Paper TBD',
    openPaper: 'Read paper',
    openReport: 'Open result details',
    emptyTitle: 'No matching results',
    emptyText: 'Try another keyword or clear the current category filter.',
    categoryPendingTitle: 'No published records in this category yet',
    categoryPendingText: 'This architecture section is reserved for upcoming cryptanalytic extraction entries and verification evidence in src/data/results.ts.',
    viewAllCategories: 'View all categories',
    reset: 'Reset filters',
    showing: 'Showing',
    records: 'records',
    perPage: '10 per page',
    prevPage: 'Prev',
    nextPage: 'Next',
    pageNav: 'Pagination',
    pageLabel: 'Page',
    pageUnit: '',
    export: 'Export current results',
    exported: 'CSV file generated',
    experiment: 'Experiment',
    estimate: 'Cost estimate',
    theory: 'Algebraic bound',
    methodLabel: 'METHODOLOGY',
    methodTitle: 'From oracle responses to verifiable parameters',
    methodIntro:
      'Treat neural-network outputs as oracle responses in a cryptanalytic experiment, using a consistent threat model and evaluation criteria across Transformer, FCN, and CNN architectures.',
    steps: [
      {
        title: 'Observe the interface',
        text: 'Document access to logits, logprobs, logit bias, confidence vectors, or hard labels before defining the adversary.',
      },
      {
        title: 'Construct queries',
        text: 'Exploit low-rank structure, activation critical points, or numerical rank while tracking queries, inputs, and cost.',
      },
      {
        title: 'Recover and align',
        text: 'Use SVD, least squares, or differential methods, reporting comparable errors after accounting for symmetries.',
      },
      {
        title: 'Verify independently',
        text: 'Pin model versions, seeds, and input specifications; archive scripts and hashes; separate observations from estimates.',
      },
    ],
    verificationLabel: 'REPRODUCIBILITY',
    verificationTitle: 'Every number should be auditable',
    verificationText:
      'Publishing a result means more than reporting a metric. The threat model, evaluation protocol, and evidence boundaries belong in the same record.',
    checks: [
      'Traceable model architectures, versions, and interface capabilities',
      'Separate reporting for query complexity, cost, and recovery precision',
      'Clear separation between experiments and cost estimates',
    ],
    schema: 'RESULT ENTRY',
    schemaTarget: 'Target model, architecture category, and version',
    schemaMetric: 'Recovered object and metric',
    schemaCost: 'Query complexity and conditions',
    schemaEvidence: 'Paper, code, and verification materials',
    readPaper: 'Read full report',
    copyBibtex: 'Copy BibTeX',
    copied: 'BibTeX copied to clipboard',
    copyFailed: 'Copy failed; please copy it manually',
    footerText: 'Cryptanalytic extraction research across neural networks (including Transformer, FCN, CNN, etc.).',
    footerData: 'Attack catalog index',
    licensePrefix: 'Open-sourced under the',
    licenseName: 'MIT License',
    licenseSuffix: '— free to use, modify, and distribute.',
    repoPending: 'GitHub repository not linked yet',
    backTop: 'Back to top',
    detailLabel: 'RESULT RECORD',
    detailExperiment: 'Published research · experiment',
    detailEstimate: 'Published research · cost estimate',
    detailTheory: 'Published research · algebraic bound',
    detailSummary: 'Result summary',
    detailEvidence: 'Evidence and boundaries',
    detailCondition: 'Experimental conditions',
    detailSource: 'Original source',
    close: 'Close details',
  },
} as const

function StateGrid() {
  const cells = []
  const columns = 48
  const rows = 18

  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      const signal = (column * 13 + row * 17 + ((column * row) % 19)) % 41
      const trail = Math.abs(column - (row * 1.65 + 5)) < 2.2 || Math.abs(column - (45 - row * 1.45)) < 1.6
      if (signal > 7 && !trail) continue
      const opacity = trail ? 0.22 + ((column + row) % 5) * 0.1 : 0.05 + signal * 0.018
      cells.push(
        <rect
          key={`${column}-${row}`}
          x={column * 30 + 4}
          y={row * 30 + 4}
          width="21"
          height="21"
          rx="4"
          fill={trail ? '#22d3ee' : '#60a5fa'}
          opacity={Math.min(opacity, 0.72)}
        />,
      )
    }
  }

  return (
    <svg className="state-grid" viewBox="0 0 1440 560" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <pattern id="quiet-cells" width="30" height="30" patternUnits="userSpaceOnUse">
          <rect x="4" y="4" width="21" height="21" rx="4" fill="#94a3b8" opacity="0.045" />
        </pattern>
        <radialGradient id="grid-fade" cx="50%" cy="48%" r="67%">
          <stop offset="0%" stopColor="white" stopOpacity="0.95" />
          <stop offset="72%" stopColor="white" stopOpacity="0.6" />
          <stop offset="100%" stopColor="white" stopOpacity="0" />
        </radialGradient>
        <mask id="grid-mask">
          <rect width="1440" height="560" fill="url(#grid-fade)" />
        </mask>
      </defs>
      <g mask="url(#grid-mask)">
        <rect width="1440" height="560" fill="url(#quiet-cells)" />
        {cells}
        <path d="M-40 490 C250 420 310 170 590 190 S980 490 1480 70" fill="none" stroke="#38bdf8" strokeOpacity="0.18" strokeWidth="1.5" />
        <path d="M-20 90 C290 190 430 510 760 390 S1080 80 1470 310" fill="none" stroke="#818cf8" strokeOpacity="0.14" strokeWidth="1.5" />
      </g>
    </svg>
  )
}

function App() {
  const [lang, setLang] = useState<Language>(() =>
    new URLSearchParams(window.location.search).get('lang') === 'en' ? 'en' : 'zh',
  )
  const [realCategory, setRealCategory] = useState<CategoryFilter>('all')
  const [realScenario, setRealScenario] = useState<ScenarioFilter>('all')
  const [realQuery, setRealQuery] = useState('')
  const [realPage, setRealPage] = useState(1)
  const [category, setCategory] = useState<CategoryFilter>('all')
  const [scenario, setScenario] = useState<ScenarioFilter>('all')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<ExtractionResult | null>(null)
  const [menuOpen, setMenuOpen] = useState(false)
  const [scrollProgress, setScrollProgress] = useState(0)
  const [showTop, setShowTop] = useState(false)
  const [toast, setToast] = useState('')
  const dialogRef = useRef<HTMLDialogElement>(null)
  const toastTimer = useRef<number | undefined>(undefined)
  const t = copy[lang]

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en'
    document.title = t.title
    const url = new URL(window.location.href)
    url.searchParams.set('lang', lang)
    window.history.replaceState({}, '', `${url.pathname}${url.search}${url.hash}`)
  }, [lang, t.title])

  useEffect(() => {
    const onScroll = () => {
      const available = document.documentElement.scrollHeight - window.innerHeight
      setScrollProgress(available > 0 ? Math.min(window.scrollY / available, 1) : 0)
      setShowTop(window.scrollY > 640)
    }
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => {
    const dialog = dialogRef.current
    if (!dialog) return
    if (selected && !dialog.open) dialog.showModal()
    if (!selected && dialog.open) dialog.close()
    document.body.style.overflow = selected ? 'hidden' : ''
    return () => {
      document.body.style.overflow = ''
    }
  }, [selected])

  useEffect(() => () => window.clearTimeout(toastTimer.current), [])

  const notify = (message: string) => {
    setToast(message)
    window.clearTimeout(toastTimer.current)
    toastTimer.current = window.setTimeout(() => setToast(''), 2600)
  }

  const realModelResults = useMemo(
    () => extractionResults.filter((result) => result.isRealModel),
    [],
  )

  const filteredRealResults = useMemo(() => {
    const needle = realQuery.trim().toLocaleLowerCase()
    const matched = realModelResults.filter((result) => {
      const inCategory = realCategory === 'all' || result.category === realCategory
      const inScenario = realScenario === 'all' || result.scenario === realScenario
      if (!inCategory || !inScenario) return false
      if (!needle) return true
      const haystack = [
        categoryMeta[result.category].label[lang],
        scenarioMeta[result.scenario].label[lang],
        scenarioMeta[result.scenario].subtitle[lang],
        `${t.realModelBadge} real model 真实模型`,
        result.model,
        result.title[lang],
        result.component[lang],
        result.metric[lang],
        result.condition[lang],
        result.source,
        result.sourceShort,
      ]
        .join(' ')
        .toLocaleLowerCase()
      return haystack.includes(needle)
    })
    return matched.sort((a, b) => categoryOrder.indexOf(a.category) - categoryOrder.indexOf(b.category))
  }, [lang, realCategory, realModelResults, realQuery, realScenario, t.realModelBadge])

  const realTotalPages = Math.max(1, Math.ceil(filteredRealResults.length / PAGE_SIZE))
  const safeRealPage = Math.min(realPage, realTotalPages)
  const realPageStart = (safeRealPage - 1) * PAGE_SIZE
  const paginatedRealResults = useMemo(
    () => filteredRealResults.slice(realPageStart, realPageStart + PAGE_SIZE),
    [filteredRealResults, realPageStart],
  )

  useEffect(() => {
    setRealPage(1)
  }, [realCategory, realQuery, realScenario])

  const realCategoryCount = (value: CategoryFilter) =>
    realModelResults.filter(
      (result) =>
        (value === 'all' || result.category === value) &&
        (realScenario === 'all' || result.scenario === realScenario),
    ).length

  const realScenarioCount = (value: ScenarioFilter) =>
    realModelResults.filter(
      (result) =>
        (realCategory === 'all' || result.category === realCategory) &&
        (value === 'all' || result.scenario === value),
    ).length

  const visibleRealCategories = useMemo(() => {
    const base = realCategory === 'all' ? categoryOrder : [realCategory]
    return base.filter((item) => paginatedRealResults.some((result) => result.category === item))
  }, [paginatedRealResults, realCategory])

  const changeRealPage = (nextPage: number) => {
    const clamped = Math.max(1, Math.min(realTotalPages, nextPage))
    setRealPage(clamped)
    document.getElementById('real-models')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const resetRealFilters = () => {
    setRealCategory('all')
    setRealScenario('all')
    setRealQuery('')
    setRealPage(1)
  }

  const filteredResults = useMemo(() => {
    const needle = query.trim().toLocaleLowerCase()
    const matched = extractionResults.filter((result) => {
      const inCategory = category === 'all' || result.category === category
      const inScenario = scenario === 'all' || result.scenario === scenario
      if (!inCategory || !inScenario) return false
      if (!needle) return true
      const haystack = [
        categoryMeta[result.category].label[lang],
        scenarioMeta[result.scenario].label[lang],
        scenarioMeta[result.scenario].subtitle[lang],
        result.isRealModel ? `${t.realModelBadge} real model 真实模型` : `${t.styleModelBadge} style`,
        result.model,
        result.title[lang],
        result.component[lang],
        result.metric[lang],
        result.condition[lang],
        result.source,
        result.sourceShort,
      ]
        .join(' ')
        .toLocaleLowerCase()
      return haystack.includes(needle)
    })
    return matched.sort((a, b) => categoryOrder.indexOf(a.category) - categoryOrder.indexOf(b.category))
  }, [category, lang, query, scenario, t.realModelBadge, t.styleModelBadge])

  const totalPages = Math.max(1, Math.ceil(filteredResults.length / PAGE_SIZE))
  const safePage = Math.min(page, totalPages)
  const pageStart = (safePage - 1) * PAGE_SIZE
  const paginatedResults = useMemo(
    () => filteredResults.slice(pageStart, pageStart + PAGE_SIZE),
    [filteredResults, pageStart],
  )

  useEffect(() => {
    setPage(1)
  }, [category, query, scenario])

  const categoryCount = (value: CategoryFilter) =>
    extractionResults.filter(
      (result) =>
        (value === 'all' || result.category === value) &&
        (scenario === 'all' || result.scenario === scenario),
    ).length

  const scenarioCount = (value: ScenarioFilter) =>
    extractionResults.filter(
      (result) =>
        (category === 'all' || result.category === category) &&
        (value === 'all' || result.scenario === value),
    ).length

  const visibleCategories = useMemo(() => {
    const base = category === 'all' ? categoryOrder : [category]
    if (query.trim() || totalPages > 1 || scenario !== 'all') {
      return base.filter((item) => paginatedResults.some((result) => result.category === item))
    }
    return base
  }, [category, paginatedResults, query, scenario, totalPages])

  const changePage = (nextPage: number) => {
    const clamped = Math.max(1, Math.min(totalPages, nextPage))
    setPage(clamped)
    document.getElementById('results')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  const copyCitation = async () => {
    try {
      await navigator.clipboard.writeText(bibtex)
      notify(t.copied)
    } catch {
      const textarea = document.createElement('textarea')
      textarea.value = bibtex
      textarea.style.position = 'fixed'
      textarea.style.opacity = '0'
      document.body.appendChild(textarea)
      textarea.select()
      const succeeded = document.execCommand('copy')
      textarea.remove()
      notify(succeeded ? t.copied : t.copyFailed)
    }
  }

  const resetFilters = () => {
    setCategory('all')
    setScenario('all')
    setQuery('')
    setPage(1)
  }

  const filters: CategoryFilter[] = ['all', ...categoryOrder]
  const scenarioFilters: ScenarioFilter[] = ['all', ...scenarioOrder]

  return (
    <>
      <a className="skip-link" href="#main">
        {t.skip}
      </a>

      <header className="topbar">
        <div className="container topbar-inner">
          <a className="brand" href="#main" aria-label="CryptExtractNN">
            <span className="brand-mark" aria-hidden="true">
              CEN
            </span>
            <span className="brand-copy">
              <strong>CryptExtractNN</strong>
            </span>
          </a>

          <nav className={`topnav ${menuOpen ? 'is-open' : ''}`} aria-label="Primary">
            <a href="#scenarios" onClick={() => setMenuOpen(false)}>
              {t.workflowNav}
            </a>
            <a href="#real-models" onClick={() => setMenuOpen(false)}>
              {t.realModelsNav}
            </a>
            <a href="#results" onClick={() => setMenuOpen(false)}>
              {t.results}
            </a>
            {siteConfig.githubUrl && (
              <a className="nav-github" href={siteConfig.githubUrl} target="_blank" rel="noreferrer">
                <Github size={16} aria-hidden="true" />
                {t.repository}
              </a>
            )}
          </nav>

          <div className="topbar-actions">
            <div className="lang-toggle" role="group" aria-label="Language">
              <button type="button" aria-pressed={lang === 'en'} onClick={() => setLang('en')}>
                EN
              </button>
              <button type="button" aria-pressed={lang === 'zh'} onClick={() => setLang('zh')}>
                中文
              </button>
            </div>
            <button
              type="button"
              className="menu-toggle"
              aria-label={menuOpen ? t.menuClose : t.menuOpen}
              aria-expanded={menuOpen}
              onClick={() => setMenuOpen((value) => !value)}
            >
              {menuOpen ? <X size={20} /> : <Menu size={20} />}
            </button>
          </div>
        </div>
        <div className="scroll-progress" aria-hidden="true">
          <span style={{ transform: `scaleX(${scrollProgress})` }} />
        </div>
      </header>

      <main id="main">
        <section className="hero" aria-labelledby="site-title">
          <StateGrid />
          <div className="container hero-top-bar">
            <div className="hero-team-badge">{t.teamBadge}</div>
          </div>
          <div className="container hero-inner">
            <h1 id="site-title">
              Crypt<span>Extract</span>NN
            </h1>
            <p className="hero-subtitle">{t.heroSubtitle}</p>
            <p className="hero-description">{t.heroDescription}</p>
            <div className="hero-actions">
              <a className="button button-primary" href="#results">
                {t.browse}
                <ArrowRight size={18} aria-hidden="true" />
              </a>
            </div>
          </div>
        </section>

        <section className="section workflow-section" id="scenarios" aria-labelledby="workflow-title">
          <div className="container">
            <div className="section-heading workflow-heading">
              <span className="section-label">{t.workflowLabel}</span>
              <h2 id="workflow-title">{t.workflowTitle}</h2>
            </div>
            <div className="workflow-card">
              {lang === 'zh' ? (
                <img
                  className="workflow-img"
                  src="./workflow-zh.jpg"
                  alt="大模型通用推理工作流程与不同威胁场景下的攻击者访问边界"
                />
              ) : (
                <InferenceWorkflowDiagram />
              )}
            </div>
          </div>
        </section>

        <section className="section real-models-section" id="real-models" aria-labelledby="real-models-title">
          <div className="container">
            <div className="section-heading heading-split">
              <div>
                <span className="section-label real-models-label">{t.realModelsLabel}</span>
                <h2 id="real-models-title">{t.realModelsTitle}</h2>
                <p>{t.realModelsIntro}</p>
              </div>
              <div className="index-stamp real-stamp" aria-label={`${realModelResults.length} ${t.records}`}>
                <ShieldCheck size={20} aria-hidden="true" />
                <strong>{String(realModelResults.length).padStart(2, '0')}</strong>
                <span>{t.records}</span>
              </div>
            </div>

            <div className="results-toolbar">
              <div className="filter-stack">
                <div className="filter-group" role="group" aria-label={t.category}>
                  {filters.map((value) => (
                    <button
                      type="button"
                      key={value}
                      className={`filter-button tone-${value}`}
                      aria-pressed={realCategory === value}
                      onClick={() => setRealCategory(value)}
                    >
                      <span>{value === 'all' ? t.all : categoryMeta[value].label[lang]}</span>
                      <span className="filter-count">{realCategoryCount(value)}</span>
                    </button>
                  ))}
                </div>
                <div className="filter-group scenario-filter-group" role="group" aria-label={t.scenario}>
                  {scenarioFilters.map((value) => (
                    <button
                      type="button"
                      key={value}
                      className={`filter-button scenario-filter-${value}`}
                      aria-pressed={realScenario === value}
                      onClick={() => setRealScenario(value)}
                      title={value === 'all' ? t.allScenarios : scenarioMeta[value].subtitle[lang]}
                    >
                      <span>{value === 'all' ? t.allScenarios : scenarioMeta[value].label[lang]}</span>
                      <span className="filter-count">{realScenarioCount(value)}</span>
                    </button>
                  ))}
                </div>
              </div>
              <label className="search-box">
                <Search size={18} aria-hidden="true" />
                <span className="sr-only">{t.searchLabel}</span>
                <input
                  value={realQuery}
                  onChange={(event) => setRealQuery(event.target.value)}
                  placeholder={t.realSearch}
                />
                {realQuery && (
                  <button type="button" onClick={() => setRealQuery('')} aria-label={t.reset}>
                    <X size={16} />
                  </button>
                )}
              </label>
            </div>

            {visibleRealCategories.length > 0 ? (
              <div className="category-stack">
                {visibleRealCategories.map((catId) => {
                  const meta = categoryMeta[catId]
                  const items = paginatedRealResults.filter((result) => result.category === catId)
                  const totalInCategory = filteredRealResults.filter((result) => result.category === catId).length
                  return (
                    <section key={`real-${catId}`} className={`results-panel category-panel tone-${catId}`} aria-labelledby={`real-cat-${catId}`}>
                      <header className="category-panel-header">
                        <div className="category-panel-title">
                          <span className="result-dot" aria-hidden="true" />
                          <div>
                            <h3 id={`real-cat-${catId}`}>{meta.label[lang]}</h3>
                            <p>{meta.description[lang]}</p>
                          </div>
                        </div>
                        <span className="category-panel-count">
                          {totalInCategory} {t.records}
                        </span>
                      </header>

                      <div className="table-wrap">
                        <table className="results-table">
                          <caption className="sr-only">{meta.label[lang]}</caption>
                          <thead>
                            <tr>
                              <th scope="col">{t.target}</th>
                              <th scope="col">{t.scenario}</th>
                              <th scope="col">{t.component}</th>
                              <th scope="col">{t.metric}</th>
                              <th scope="col">{t.condition}</th>
                              <th scope="col">{t.source}</th>
                            </tr>
                          </thead>
                          <tbody>
                            {items.map((result) => (
                              <tr
                                key={`real-row-${result.id}`}
                                className={`result-row tone-${result.category} is-real-row`}
                                onClick={() => setSelected(result)}
                              >
                                <th scope="row" data-label={t.target}>
                                  <div className="result-name-wrap">
                                    <span className="result-dot" aria-hidden="true" />
                                    <div>
                                      <div className="model-meta-row">
                                        <span className="real-model-pill">
                                          <ShieldCheck size={12} aria-hidden="true" />
                                          {t.realModelBadge}
                                        </span>
                                        <span className="model-name is-real-name">{result.model}</span>
                                      </div>
                                      <button type="button" className="result-link" onClick={() => setSelected(result)}>
                                        {result.title[lang]}
                                        <ChevronRight size={16} aria-hidden="true" />
                                      </button>
                                    </div>
                                  </div>
                                </th>
                                <td data-label={t.scenario}>
                                  <span
                                    className={`scenario-badge ${result.scenario}`}
                                    title={scenarioMeta[result.scenario].subtitle[lang]}
                                  >
                                    {scenarioMeta[result.scenario].short[lang]}
                                  </span>
                                </td>
                                <td data-label={t.component}>
                                  <span className={`family-badge tone-${result.category}`}>{result.component[lang]}</span>
                                </td>
                                <td data-label={t.metric}>
                                  <strong className="result-metric">{result.metric[lang]}</strong>
                                  <span className={`status-text status-${result.status}`}>
                                    {result.status === 'experiment'
                                      ? t.experiment
                                      : result.status === 'theory'
                                        ? t.theory
                                        : t.estimate}
                                  </span>
                                </td>
                                <td data-label={t.condition} className="condition-cell">
                                  {result.condition[lang]}
                                </td>
                                <td data-label={t.source}>
                                  <div className="resource-links">
                                    <a
                                      className="citation-link"
                                      href={result.paperUrl}
                                      target="_blank"
                                      rel="noreferrer"
                                      onClick={(event) => event.stopPropagation()}
                                      aria-label={`${result.source} (${result.sourceShort})`}
                                    >
                                      [{result.sourceShort}]
                                      <ExternalLink size={12} aria-hidden="true" />
                                    </a>
                                    {result.articleUrl ? (
                                      <a
                                        className="citation-link paper-link"
                                        href={result.articleUrl}
                                        target="_blank"
                                        rel="noreferrer"
                                        onClick={(event) => event.stopPropagation()}
                                      >
                                        [Paper]
                                        <ExternalLink size={12} aria-hidden="true" />
                                      </a>
                                    ) : (
                                      <span className="paper-placeholder" title={t.paperPending}>
                                        Paper
                                      </span>
                                    )}
                                  </div>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  )
                })}
              </div>
            ) : (
              <div className="results-panel">
                <div className="empty-state">
                  <Search size={28} aria-hidden="true" />
                  <h3>{t.realEmptyTitle}</h3>
                  <p>{t.realEmptyText}</p>
                  <button type="button" className="button button-light" onClick={resetRealFilters}>
                    <RotateCcw size={16} aria-hidden="true" />
                    {t.reset}
                  </button>
                </div>
              </div>
            )}

            <div className="results-footer">
              <p aria-live="polite">
                {filteredRealResults.length > 0 ? (
                  <>
                    {t.showing}{' '}
                    <strong>
                      {realPageStart + 1}–{realPageStart + paginatedRealResults.length}
                    </strong>{' '}
                    / {filteredRealResults.length} {t.records} · {t.perPage}
                  </>
                ) : (
                  <>
                    {t.showing} <strong>0</strong> / {realModelResults.length} {t.records} · {t.perPage}
                  </>
                )}
              </p>

              <nav className="pagination" aria-label={t.pageNav}>
                <button
                  type="button"
                  className="page-button"
                  disabled={safeRealPage <= 1}
                  onClick={() => changeRealPage(safeRealPage - 1)}
                >
                  <ChevronLeft size={15} aria-hidden="true" />
                  <span>{t.prevPage}</span>
                </button>
                <div className="page-numbers">
                  {Array.from({ length: realTotalPages }, (_, index) => index + 1).map((pageNumber) => (
                    <button
                      key={`real-page-${pageNumber}`}
                      type="button"
                      className={`page-button page-number ${pageNumber === safeRealPage ? 'is-active' : ''}`}
                      aria-current={pageNumber === safeRealPage ? 'page' : undefined}
                      aria-label={`${t.pageLabel} ${pageNumber} ${t.pageUnit}`.trim()}
                      onClick={() => changeRealPage(pageNumber)}
                    >
                      {pageNumber}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="page-button"
                  disabled={safeRealPage >= realTotalPages}
                  onClick={() => changeRealPage(safeRealPage + 1)}
                >
                  <span>{t.nextPage}</span>
                  <ChevronRight size={15} aria-hidden="true" />
                </button>
              </nav>
            </div>
          </div>
        </section>

        <section className="section results-band" id="results" aria-labelledby="results-title">
          <div className="container">
            <div className="section-heading heading-split">
              <div>
                <span className="section-label">{t.indexLabel}</span>
                <h2 id="results-title">{t.resultsTitle}</h2>
              </div>
              <div className="index-stamp" aria-label={`${extractionResults.length} ${t.records}`}>
                <Database size={20} aria-hidden="true" />
                <strong>{String(extractionResults.length).padStart(2, '0')}</strong>
                <span>{t.records}</span>
              </div>
            </div>

            <div className="results-toolbar">
              <div className="filter-stack">
                <div className="filter-group" role="group" aria-label={t.category}>
                  {filters.map((value) => (
                    <button
                      type="button"
                      key={value}
                      className={`filter-button tone-${value}`}
                      aria-pressed={category === value}
                      onClick={() => setCategory(value)}
                    >
                      <span>{value === 'all' ? t.all : categoryMeta[value].label[lang]}</span>
                      <span className="filter-count">{categoryCount(value)}</span>
                    </button>
                  ))}
                </div>
                <div className="filter-group scenario-filter-group" role="group" aria-label={t.scenario}>
                  {scenarioFilters.map((value) => (
                    <button
                      type="button"
                      key={value}
                      className={`filter-button scenario-filter-${value}`}
                      aria-pressed={scenario === value}
                      onClick={() => setScenario(value)}
                      title={value === 'all' ? t.allScenarios : scenarioMeta[value].subtitle[lang]}
                    >
                      <span>{value === 'all' ? t.allScenarios : scenarioMeta[value].label[lang]}</span>
                      <span className="filter-count">{scenarioCount(value)}</span>
                    </button>
                  ))}
                </div>
              </div>
              <label className="search-box">
                <Search size={18} aria-hidden="true" />
                <span className="sr-only">{t.searchLabel}</span>
                <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={t.search} />
                {query && (
                  <button type="button" onClick={() => setQuery('')} aria-label={t.reset}>
                    <X size={16} />
                  </button>
                )}
              </label>
            </div>

            {visibleCategories.length > 0 ? (
              <div className="category-stack">
                {visibleCategories.map((catId) => {
                  const meta = categoryMeta[catId]
                  const items = paginatedResults.filter((result) => result.category === catId)
                  const totalInCategory = filteredResults.filter((result) => result.category === catId).length
                  return (
                    <section key={catId} className={`results-panel category-panel tone-${catId}`} aria-labelledby={`cat-${catId}`}>
                      <header className="category-panel-header">
                        <div className="category-panel-title">
                          <span className="result-dot" aria-hidden="true" />
                          <div>
                            <h3 id={`cat-${catId}`}>{meta.label[lang]}</h3>
                            <p>{meta.description[lang]}</p>
                          </div>
                        </div>
                        <span className="category-panel-count">
                          {totalInCategory} {t.records}
                        </span>
                      </header>

                      {items.length > 0 ? (
                        <div className="table-wrap">
                          <table className="results-table">
                            <caption className="sr-only">{meta.label[lang]}</caption>
                            <thead>
                              <tr>
                                <th scope="col">{t.target}</th>
                                <th scope="col">{t.scenario}</th>
                                <th scope="col">{t.component}</th>
                                <th scope="col">{t.metric}</th>
                                <th scope="col">{t.condition}</th>
                                <th scope="col">{t.source}</th>
                              </tr>
                            </thead>
                            <tbody>
                              {items.map((result) => (
                                <tr
                                  key={result.id}
                                  className={`result-row tone-${result.category} ${result.isRealModel ? 'is-real-row' : ''}`}
                                  onClick={() => setSelected(result)}
                                >
                                  <th scope="row" data-label={t.target}>
                                    <div className="result-name-wrap">
                                      <span className="result-dot" aria-hidden="true" />
                                      <div>
                                        <div className="model-meta-row">
                                          {result.isRealModel ? (
                                            <span className="real-model-pill">
                                              <ShieldCheck size={12} aria-hidden="true" />
                                              {t.realModelBadge}
                                            </span>
                                          ) : (
                                            <span className="style-model-pill">{t.styleModelBadge}</span>
                                          )}
                                          <span className={`model-name ${result.isRealModel ? 'is-real-name' : ''}`}>
                                            {result.model}
                                          </span>
                                        </div>
                                        <button type="button" className="result-link" onClick={() => setSelected(result)}>
                                          {result.title[lang]}
                                          <ChevronRight size={16} aria-hidden="true" />
                                        </button>
                                      </div>
                                    </div>
                                  </th>
                                  <td data-label={t.scenario}>
                                    <span
                                      className={`scenario-badge ${result.scenario}`}
                                      title={scenarioMeta[result.scenario].subtitle[lang]}
                                    >
                                      {scenarioMeta[result.scenario].short[lang]}
                                    </span>
                                  </td>
                                  <td data-label={t.component}>
                                    <span className={`family-badge tone-${result.category}`}>{result.component[lang]}</span>
                                  </td>
                                  <td data-label={t.metric}>
                                    <strong className="result-metric">{result.metric[lang]}</strong>
                                    <span className={`status-text status-${result.status}`}>
                                      {result.status === 'experiment'
                                        ? t.experiment
                                        : result.status === 'theory'
                                          ? t.theory
                                          : t.estimate}
                                    </span>
                                  </td>
                                  <td data-label={t.condition} className="condition-cell">
                                    {result.condition[lang]}
                                  </td>
                                  <td data-label={t.source}>
                                    <div className="resource-links">
                                      <a
                                        className="citation-link"
                                        href={result.paperUrl}
                                        target="_blank"
                                        rel="noreferrer"
                                        onClick={(event) => event.stopPropagation()}
                                        aria-label={`${result.source} (${result.sourceShort})`}
                                      >
                                        [{result.sourceShort}]
                                        <ExternalLink size={12} aria-hidden="true" />
                                      </a>
                                      {result.articleUrl ? (
                                        <a
                                          className="citation-link paper-link"
                                          href={result.articleUrl}
                                          target="_blank"
                                          rel="noreferrer"
                                          onClick={(event) => event.stopPropagation()}
                                        >
                                          [Paper]
                                          <ExternalLink size={12} aria-hidden="true" />
                                        </a>
                                      ) : (
                                        <span className="paper-placeholder" title={t.paperPending}>
                                          Paper
                                        </span>
                                      )}
                                    </div>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      ) : (
                        <div className="category-empty">
                          <div>
                            <strong>{t.categoryPendingTitle}</strong>
                            <p>{t.categoryPendingText}</p>
                          </div>
                          {category !== 'all' && (
                            <button type="button" className="button button-light" onClick={resetFilters}>
                              <RotateCcw size={16} aria-hidden="true" />
                              {t.viewAllCategories}
                            </button>
                          )}
                        </div>
                      )}
                    </section>
                  )
                })}
              </div>
            ) : (
              <div className="results-panel">
                <div className="empty-state">
                  <Search size={28} aria-hidden="true" />
                  <h3>{t.emptyTitle}</h3>
                  <p>{t.emptyText}</p>
                  <button type="button" className="button button-light" onClick={resetFilters}>
                    <RotateCcw size={16} aria-hidden="true" />
                    {t.reset}
                  </button>
                </div>
              </div>
            )}

            <div className="results-footer">
              <p aria-live="polite">
                {filteredResults.length > 0 ? (
                  <>
                    {t.showing}{' '}
                    <strong>
                      {pageStart + 1}–{pageStart + paginatedResults.length}
                    </strong>{' '}
                    / {filteredResults.length} {t.records} · {t.perPage}
                  </>
                ) : (
                  <>
                    {t.showing} <strong>0</strong> / {extractionResults.length} {t.records} · {t.perPage}
                  </>
                )}
              </p>

              <nav className="pagination" aria-label={t.pageNav}>
                <button
                  type="button"
                  className="page-button"
                  disabled={safePage <= 1}
                  onClick={() => changePage(safePage - 1)}
                >
                  <ChevronLeft size={15} aria-hidden="true" />
                  <span>{t.prevPage}</span>
                </button>
                <div className="page-numbers">
                  {Array.from({ length: totalPages }, (_, index) => index + 1).map((pageNumber) => (
                    <button
                      key={pageNumber}
                      type="button"
                      className={`page-button page-number ${pageNumber === safePage ? 'is-active' : ''}`}
                      aria-current={pageNumber === safePage ? 'page' : undefined}
                      aria-label={`${t.pageLabel} ${pageNumber} ${t.pageUnit}`.trim()}
                      onClick={() => changePage(pageNumber)}
                    >
                      {pageNumber}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="page-button"
                  disabled={safePage >= totalPages}
                  onClick={() => changePage(safePage + 1)}
                >
                  <span>{t.nextPage}</span>
                  <ChevronRight size={15} aria-hidden="true" />
                </button>
              </nav>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        <div className="container footer-main">
          <div>
            <a className="brand footer-brand" href="#main">
              <span className="brand-mark" aria-hidden="true">
                CEN
              </span>
              <strong>CryptExtractNN</strong>
            </a>
            <p>{t.footerText}</p>
          </div>
          <nav className="footer-links" aria-label="Footer">
            <a href="#scenarios">{t.workflowNav}</a>
            <a href="#real-models">{t.realModelsNav}</a>
            <a href="#results">{t.results}</a>
            <a href={siteConfig.paperUrl} target="_blank" rel="noreferrer">
              {t.footerData}
              <ExternalLink size={12} aria-hidden="true" />
            </a>
            {siteConfig.githubUrl ? (
              <a href={siteConfig.githubUrl} target="_blank" rel="noreferrer">
                <Github size={14} aria-hidden="true" />
                GitHub
              </a>
            ) : (
              <span className="repo-pending">{t.repoPending}</span>
            )}
          </nav>
        </div>
        <div className="container footer-bottom">
          <span>© 2026 {siteConfig.name}</span>
          <span className="footer-license">
            {t.licensePrefix}{' '}
            <a
              href={`${siteConfig.githubUrl}/blob/main/LICENSE`}
              target="_blank"
              rel="noreferrer"
            >
              {t.licenseName}
            </a>{' '}
            {t.licenseSuffix}
          </span>
        </div>
      </footer>

      <button
        type="button"
        className={`back-to-top ${showTop ? 'is-visible' : ''}`}
        aria-label={t.backTop}
        tabIndex={showTop ? 0 : -1}
        onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
      >
        <ArrowUp size={19} />
      </button>

      <dialog
        ref={dialogRef}
        className="result-dialog"
        aria-labelledby="dialog-title"
        onClose={() => setSelected(null)}
        onClick={(event) => {
          if (event.target === event.currentTarget) setSelected(null)
        }}
      >
        {selected && (
          <div className="dialog-shell">
            <div className="dialog-header">
              <div>
                <span className="dialog-label">{t.detailLabel}</span>
                <span className={`dialog-status status-${selected.status}`}>
                  {selected.status === 'experiment'
                    ? t.detailExperiment
                    : selected.status === 'theory'
                      ? t.detailTheory
                      : t.detailEstimate}
                </span>
              </div>
              <button type="button" className="dialog-close" onClick={() => setSelected(null)} aria-label={t.close}>
                <X size={20} />
              </button>
            </div>
            <div className="dialog-body">
              <div className="dialog-badges">
                {selected.isRealModel ? (
                  <span className="real-model-pill">
                    <ShieldCheck size={13} aria-hidden="true" />
                    {t.realModelBadge}
                  </span>
                ) : (
                  <span className="style-model-pill">{t.styleModelBadge}</span>
                )}
                <span className={`family-badge tone-${selected.category}`}>{categoryMeta[selected.category].label[lang]}</span>
                <span className={`scenario-badge ${selected.scenario}`}>
                  {scenarioMeta[selected.scenario].label[lang]} · {scenarioMeta[selected.scenario].subtitle[lang]}
                </span>
                <span className="component-tag">{selected.component[lang]}</span>
              </div>
              <p className="dialog-model">{selected.model}</p>
              <h2 id="dialog-title">{selected.title[lang]}</h2>
              <div className="dialog-metrics">
                <div>
                  <span>{t.metric}</span>
                  <strong>{selected.metric[lang]}</strong>
                </div>
                <div>
                  <span>{t.detailCondition}</span>
                  <strong>{selected.condition[lang]}</strong>
                </div>
              </div>
              <section className="dialog-section">
                <h3>{t.detailSummary}</h3>
                <p>{selected.summary[lang]}</p>
              </section>
              <section className="dialog-section">
                <h3>{t.detailEvidence}</h3>
                <ul>
                  {selected.evidence[lang].map((item) => (
                    <li key={item}>
                      <Check size={17} aria-hidden="true" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </section>
              <div className="dialog-source">
                <span>{t.detailSource}</span>
                <a href={selected.paperUrl} target="_blank" rel="noreferrer">
                  {selected.source}
                  <ExternalLink size={14} aria-hidden="true" />
                </a>
              </div>
            </div>
            <div className="dialog-footer">
              <button type="button" className="button button-light" onClick={copyCitation}>
                <Copy size={16} aria-hidden="true" />
                {t.copyBibtex}
              </button>
              <a className="button button-primary" href={selected.paperUrl} target="_blank" rel="noreferrer">
                {t.readPaper}
                <ArrowRight size={16} aria-hidden="true" />
              </a>
              {selected.articleUrl && (
                <a className="button button-light" href={selected.articleUrl} target="_blank" rel="noreferrer">
                  {t.openPaper}
                  <ExternalLink size={15} aria-hidden="true" />
                </a>
              )}
            </div>
          </div>
        )}
      </dialog>

      <div className={`toast ${toast ? 'is-visible' : ''}`} role="status" aria-live="polite">
        <CheckCircle2 size={18} aria-hidden="true" />
        {toast}
      </div>
    </>
  )
}

export default App

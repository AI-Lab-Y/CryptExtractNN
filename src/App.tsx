import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowRight,
  ArrowUp,
  BookOpen,
  Braces,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Copy,
  Database,
  Download,
  ExternalLink,
  FileText,
  Github,
  Menu,
  RotateCcw,
  ScanSearch,
  Search,
  ShieldCheck,
  Sigma,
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
    title: 'ModelExtraction · 神经网络密码分析提取研究索引',
    skip: '跳到正文',
    brandTag: 'NEURAL CRYPTANALYSIS',
    workflowNav: '推理流程与场景',
    results: '研究结果',
    method: '提取方法',
    verification: '验证规范',
    repository: 'GitHub 仓库',
    menuOpen: '打开菜单',
    menuClose: '关闭菜单',
    kicker: 'CRYPTANALYTIC EXTRACTION OF NEURAL NETWORKS',
    heroSubtitle: '面向神经网络的密码分析提取',
    heroDescription:
      '以密码分析的方式研究黑盒神经网络模型（涵盖 FCN、CNN 以及各类 Transformer 架构）：记录 Oracle 能力、查询复杂度与参数恢复精度，让每一个公开结果都可定位、可比较、可复核。',
    browse: '浏览研究结果',
    learn: '了解提取方法',
    sourceData: '查看示例数据来源',
    oracle: '黑盒 Oracle',
    queries: '区分性查询',
    recovery: '参数恢复',
    evidence: '证据归档',
    workflowLabel: 'INFERENCE WORKFLOW & THREAT SCENARIOS',
    workflowTitle: '大模型通用推理流程与威胁场景',
    indexLabel: 'PUBLIC RESEARCH INDEX',
    resultsTitle: '提取结果',
    all: '全部',
    allScenarios: '全部场景',
    category: '架构类别',
    scenario: '威胁场景',
    search: '搜索模型、类别、场景、指标或提取目标…',
    searchLabel: '搜索结果',
    target: '研究目标',
    component: '提取内容',
    metric: '核心结果',
    condition: '实验条件 / 成本',
    source: '来源',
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
    readPaper: '阅读原始论文',
    copyBibtex: '复制 BibTeX',
    copied: 'BibTeX 已复制到剪贴板',
    copyFailed: '复制失败，请手动复制',
    footerText: '面向神经网络（Transformer / FCN / CNN）密码分析提取研究的公开结果索引。',
    footerData: '演示数据来源',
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
    title: 'ModelExtraction · Cryptanalytic Extraction of Neural Networks',
    skip: 'Skip to content',
    brandTag: 'NEURAL CRYPTANALYSIS',
    workflowNav: 'Workflow & Scenarios',
    results: 'Results',
    method: 'Methodology',
    verification: 'Verification',
    repository: 'GitHub repository',
    menuOpen: 'Open menu',
    menuClose: 'Close menu',
    kicker: 'CRYPTANALYTIC EXTRACTION OF NEURAL NETWORKS',
    heroSubtitle: 'Cryptanalytic extraction of neural networks',
    heroDescription:
      'A cryptanalytic view of black-box neural networks—covering FCN, CNN, and diverse Transformer architectures: document oracle capabilities, query complexity, and parameter-recovery precision in one comparable, verifiable research index.',
    browse: 'Browse research results',
    learn: 'Explore the methodology',
    sourceData: 'View the demo data source',
    oracle: 'Black-box oracle',
    queries: 'Differential queries',
    recovery: 'Parameter recovery',
    evidence: 'Evidence archive',
    workflowLabel: 'INFERENCE WORKFLOW & THREAT SCENARIOS',
    workflowTitle: 'General LLM Inference Workflow & Threat Scenarios',
    indexLabel: 'PUBLIC RESEARCH INDEX',
    resultsTitle: 'Extraction results',
    all: 'All',
    allScenarios: 'All scenarios',
    category: 'Architecture',
    scenario: 'Scenario',
    search: 'Search models, categories, scenarios, metrics, or targets…',
    searchLabel: 'Search results',
    target: 'Research target',
    component: 'Extracted component',
    metric: 'Headline result',
    condition: 'Conditions / cost',
    source: 'Source',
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
    readPaper: 'Read the original paper',
    copyBibtex: 'Copy BibTeX',
    copied: 'BibTeX copied to clipboard',
    copyFailed: 'Copy failed; please copy it manually',
    footerText: 'A public results index for cryptanalytic extraction research across neural networks (Transformer, FCN, and CNN).',
    footerData: 'Demo data source',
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
        result.model,
        result.title[lang],
        result.component[lang],
        result.metric[lang],
        result.condition[lang],
        result.source,
      ]
        .join(' ')
        .toLocaleLowerCase()
      return haystack.includes(needle)
    })
    return matched.sort((a, b) => categoryOrder.indexOf(a.category) - categoryOrder.indexOf(b.category))
  }, [category, lang, query, scenario])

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

  const exportCsv = () => {
    const headers = [t.category, t.scenario, t.target, t.component, t.metric, t.condition, t.source, 'URL']
    const rows = filteredResults.map((result) => [
      categoryMeta[result.category].label[lang],
      `${scenarioMeta[result.scenario].label[lang]} (${scenarioMeta[result.scenario].subtitle[lang]})`,
      `${result.model} — ${result.title[lang]}`,
      result.component[lang],
      result.metric[lang],
      result.condition[lang],
      result.source,
      result.paperUrl,
    ])
    const escape = (value: string) => `"${value.replaceAll('"', '""')}"`
    const csv = [headers, ...rows].map((row) => row.map(escape).join(',')).join('\r\n')
    const blob = new Blob([`\uFEFF${csv}`], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `modelextraction-results-${lang}.csv`
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
    URL.revokeObjectURL(url)
    notify(t.exported)
  }

  const resetFilters = () => {
    setCategory('all')
    setScenario('all')
    setQuery('')
    setPage(1)
  }

  const filters: CategoryFilter[] = ['all', ...categoryOrder]
  const scenarioFilters: ScenarioFilter[] = ['all', ...scenarioOrder]
  const methodIcons = [ScanSearch, Braces, Sigma, ShieldCheck]

  return (
    <>
      <a className="skip-link" href="#main">
        {t.skip}
      </a>

      <header className="topbar">
        <div className="container topbar-inner">
          <a className="brand" href="#main" aria-label={siteConfig.name}>
            <span className="brand-mark" aria-hidden="true">
              ME
            </span>
            <span className="brand-copy">
              <strong>{siteConfig.name}</strong>
              <small>{t.brandTag}</small>
            </span>
          </a>

          <nav className={`topnav ${menuOpen ? 'is-open' : ''}`} aria-label="Primary">
            <a href="#scenarios" onClick={() => setMenuOpen(false)}>
              {t.workflowNav}
            </a>
            <a href="#results" onClick={() => setMenuOpen(false)}>
              {t.results}
            </a>
            <a href="#method" onClick={() => setMenuOpen(false)}>
              {t.method}
            </a>
            <a href="#verification" onClick={() => setMenuOpen(false)}>
              {t.verification}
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
          <div className="container hero-inner">
            <div className="hero-kicker">
              <span aria-hidden="true" />
              {t.kicker}
            </div>
            <h1 id="site-title">
              Model<span>Extraction</span>
            </h1>
            <p className="hero-subtitle">{t.heroSubtitle}</p>
            <p className="hero-description">{t.heroDescription}</p>
            <div className="hero-actions">
              <a className="button button-primary" href="#results">
                {t.browse}
                <ArrowRight size={18} aria-hidden="true" />
              </a>
              <a className="button button-dark" href="#method">
                {t.learn}
              </a>
            </div>
            <a className="hero-source" href={siteConfig.paperUrl} target="_blank" rel="noreferrer">
              <BookOpen size={15} aria-hidden="true" />
              {t.sourceData}
              <ExternalLink size={13} aria-hidden="true" />
            </a>
          </div>
          <div className="container hero-protocol" aria-label={t.method}>
            {[t.oracle, t.queries, t.recovery, t.evidence].map((item, index) => (
              <div className="protocol-item" key={item}>
                <span>{String(index + 1).padStart(2, '0')}</span>
                <strong>{item}</strong>
                {index < 3 && <ChevronRight size={15} aria-hidden="true" />}
              </div>
            ))}
          </div>
        </section>

        <section className="section workflow-section" id="scenarios" aria-labelledby="workflow-title">
          <div className="container">
            <div className="section-heading workflow-heading">
              <span className="section-label">{t.workflowLabel}</span>
              <h2 id="workflow-title">{t.workflowTitle}</h2>
            </div>
            <div className="workflow-card">
              <InferenceWorkflowDiagram />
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
                                <tr key={result.id} className={`result-row tone-${result.category}`} onClick={() => setSelected(result)}>
                                  <th scope="row" data-label={t.target}>
                                    <div className="result-name-wrap">
                                      <span className="result-dot" aria-hidden="true" />
                                      <div>
                                        <span className="model-name">{result.model}</span>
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

              <button type="button" className="export-button" onClick={exportCsv} disabled={filteredResults.length === 0}>
                <Download size={16} aria-hidden="true" />
                {t.export}
              </button>
            </div>
          </div>
        </section>

        <section className="section method-section" id="method" aria-labelledby="method-title">
          <div className="container">
            <div className="section-heading method-heading">
              <span className="section-label">{t.methodLabel}</span>
              <h2 id="method-title">{t.methodTitle}</h2>
              <p>{t.methodIntro}</p>
            </div>
            <div className="method-grid">
              {t.steps.map((step, index) => {
                const Icon = methodIcons[index]
                return (
                  <article className="method-step" key={step.title}>
                    <div className="method-icon">
                      <Icon size={22} strokeWidth={1.7} aria-hidden="true" />
                      <span>{String(index + 1).padStart(2, '0')}</span>
                    </div>
                    <h3>{step.title}</h3>
                    <p>{step.text}</p>
                  </article>
                )
              })}
            </div>
          </div>
        </section>

        <section className="section verification-section" id="verification" aria-labelledby="verification-title">
          <div className="container">
            <div className="verification-panel">
              <div className="verification-copy">
                <span className="section-label on-dark">{t.verificationLabel}</span>
                <h2 id="verification-title">{t.verificationTitle}</h2>
                <p>{t.verificationText}</p>
                <ul>
                  {t.checks.map((item) => (
                    <li key={item}>
                      <CheckCircle2 size={18} aria-hidden="true" />
                      {item}
                    </li>
                  ))}
                </ul>
              </div>
              <div className="schema-panel">
                <div className="schema-heading">
                  <FileText size={18} aria-hidden="true" />
                  <span>{t.schema}</span>
                </div>
                <dl>
                  <div>
                    <dt>target</dt>
                    <dd>{t.schemaTarget}</dd>
                  </div>
                  <div>
                    <dt>metric</dt>
                    <dd>{t.schemaMetric}</dd>
                  </div>
                  <div>
                    <dt>complexity</dt>
                    <dd>{t.schemaCost}</dd>
                  </div>
                  <div>
                    <dt>evidence</dt>
                    <dd>{t.schemaEvidence}</dd>
                  </div>
                </dl>
                <div className="schema-actions">
                  <a className="button button-primary" href={siteConfig.paperUrl} target="_blank" rel="noreferrer">
                    {t.readPaper}
                    <ExternalLink size={16} aria-hidden="true" />
                  </a>
                  <button type="button" className="button button-dark" onClick={copyCitation}>
                    <Copy size={16} aria-hidden="true" />
                    {t.copyBibtex}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        <div className="container footer-main">
          <div>
            <a className="brand footer-brand" href="#main">
              <span className="brand-mark" aria-hidden="true">
                ME
              </span>
              <strong>{siteConfig.name}</strong>
            </a>
            <p>{t.footerText}</p>
          </div>
          <nav className="footer-links" aria-label="Footer">
            <a href="#scenarios">{t.workflowNav}</a>
            <a href="#results">{t.results}</a>
            <a href="#method">{t.method}</a>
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
          <span>Research · Measure · Verify</span>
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

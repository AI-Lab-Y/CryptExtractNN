# Cryptanalytic ModelExtraction

面向神经网络（涵盖 FCN、CNN 以及各类 Transformer 架构）密码分析提取（Cryptanalytic Extraction of Neural Networks）研究的中英双语结果索引。按 `Decoder-only`、`Encoder-only`、`Encoder–decoder`、`Prefix-decoder`、`FCN`、`CNN` 六大架构类别与 `Scenario 1 / 2 / 3` 威胁场景整理。页面使用 React、TypeScript 与 Vite 构建。

## 本地运行

```bash
npm install
npm run dev
```

生产构建：

```bash
npm run build
npm run preview
```

## 内容配置

- `src/config.ts`：站点名称、GitHub 仓库地址和示例论文地址。`githubUrl` 留空时不会渲染无效仓库链接。
- `src/data/results.ts`：研究结果、分类、指标、实验条件、证据边界、双语正文和 BibTeX。
- `src/App.tsx`：页面结构、筛选、搜索、详情弹窗、CSV 导出、引用复制和语言切换。
- `src/App.css`：视觉系统与响应式布局。

当前 7 条记录是版式演示数据，整理自 Carlini et al., *Stealing Part of a Production Language Model*, ICML 2024（https://arxiv.org/abs/2403.06634），不代表站点所有者的个人实验结果。发布个人成果前，请替换这些数据并同步更新页面中的演示提示。

## 验证

已验证 375、768、1024、1440 像素宽度，无横向溢出；结果筛选、搜索、详情弹窗、Escape 关闭、移动菜单、双语切换、CSV 导出和 BibTeX 复制均可用。最终构建无控制台错误或失败请求。

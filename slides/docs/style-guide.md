# 排版规范

依据根目录 `beamerthemeVerona.sty`（改写版）的版式设定，各章 `.qmd` 统一按以下规则书写。

## 1. YAML 头

`_quarto.yml` 已给出全部 beamer 选项；单章文件只写：

```yaml
---
title: 地下水动力学
subtitle: 第3章 一维地下水流问题

author: 杨国勇
shortauthor: 杨国勇                                           # 脚注栏显示的短作者名
date: 2026-09-01
institute: 水文与水资源系\newline 资源与地球科学学院, CUMT    # 不要用引号
shortinstitute: 水文与水资源系, CUMT                          # 脚注栏括号内的短单位名
---
```

## 2. LaTeX 设定

集中到 `theme/header-verona.tex`，需要新宏包、字体、间距时在 `theme/header-verona.tex` 里追加，**只加不删**。

已有的设置：

| 内容 | 说明 |
|------|------|
| `handoutWithNotes` | 讲义模式，需 `-shell-escape` |
| `\mail{}` `\setbeamerfont{block …}` | Verona 主题专用补充 |
| `\graphicspath{{figures/logo/}}` `\logo{}` `\titlegraphic` | 页脚 logo 与封面图 |
| `\setCJKmainfont[AutoFakeBold=2.0]{KaiTi}` 等 | 中文字体（楷体正文、黑体标题） |
| `\setstretch{1.2}` | 全局行距 |
| `\everydisplay{…}` | 行间公式前后间距收紧 |

## 3. 正文书写

- 插图统一引用 `figures/NN-S-KK.png`；有对齐要求时写明 `fig-align`，例如
  `![](figures/NN-S-KK.png){height=4cm fig-align="center"}`。
- 尽量不用 `\vspace`、`\setstretch`、`\footnotesize`/`\small`/`\large` 等手工布局与字号命令，用分帧（`---`）解装不下，而不是压字号。
  例外：个别已确认超界的帧仍保留逐帧 `\setstretch`，见 `docs/超界排查.md` 方案 B。
- 行间公式 `$$ … $$` 与上下文文字之间不留空行，保持紧凑。
- 多行公式用 `\begin{aligned} … \end{aligned}`，不要用 `split`（beamer 中与 `\tag`、编号配合易出错）。
- 一帧内避免堆叠多个独立的 `$$` 块；能合并的用 `aligned` 合并，减少累计的 `\abovedisplayskip`。
- 强调用 `\alert{}`，不要在正文里手写字体/颜色命令。
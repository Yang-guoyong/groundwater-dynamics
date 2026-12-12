# Quarto Beamer 手册（本模板）

只收录本工程实际启用的写法与开关。每条给出可直接抄用的语句，不含示例内容。

## 1 文件分工

| 文件 | 作用 | 改动边界 |
|------|------|----------|
| `_quarto.yml` | 全工程共用的 beamer 选项 | 只加不删；`theme:` 必须写 `Verona` 且主题文件留在根目录 |
| `theme/header-verona.tex` | 导言区补充（宏包、字体、间距） | 需新宏包、新间距在此追加，只加不删 |
| `beamerthemeVerona.sty` | 主题版式与配色 | 只改顶部 `\definecolor` 与已标注的局部样式 |
| `chNN-*.qmd` | 正文章节 | 只写 `title` / `subtitle` 等 YAML 头与正文 |
| `figures/` | 插图，命名 `NN-S-KK.png` | 按编号存放，正文用相对路径引用 |
| `tools/check_overfull.py` | 帧超界定位 | 不改逻辑，只按其输出判断 |

## 2 工程级 YAML（`_quarto.yml`）

```yaml
project:
  type: default
  render:
    - index.qmd
    - readme.qmd
    - ch00-intro.qmd

format:
  beamer:
    documentclass: ctexbeamer
    classoption: [c, trans]
    aspectratio: 169
    theme: Verona
    toc: true
    toc-title: 目录
    toc-depth: 2
    slide-level: 2
    mainfont: Latin Modern Sans
    mainfontoptions: [AutoFakeBold=1.0, AutoFakeSlant]
    monofont: Consolas
    monofontoptions:
      - Scale=0.8
      - Ligatures=NoCommon
      - Numbers=Monospaced
      - LetterSpace=0.6
      - AutoFakeSlant
      - AutoFakeBold=1.0
    pdf-engine: lualatex
    pdf-engine-opts: ["-shell-escape"]
    include-in-header: theme/header-verona.tex
```

各语句的作用边界：

- `documentclass: ctexbeamer`：中文 beamer 文档类，字号由 `classoption` 追加 `10pt` / `11pt` 控制。
- `classoption: [c, trans]`：`c` 内容垂直居中，`trans` 帧间透明过渡；可再追加 `10pt`、`t`（顶部对齐）等。
- `aspectratio: 169`：16:9；改 `43` 为 4:3，帧高随之变化，需重排超界帧。
- `theme: Verona`：加载根目录改写版主题；主题文件改名或移入子目录会静默回退到 TeX Live 原生版（配色与作者字号会变）。
- `toc: true` / `toc-title` / `toc-depth: 2`：生成目录帧，收录至二级标题。
- `slide-level: 2`：`#` 为节、`##` 为帧；见第 4 节边界表。
- `mainfont` + `mainfontoptions`：西文主字体与假粗/假斜；`AutoFakeBold=1.0` 为假粗强度。
- `monofont` + `monofontoptions`：等宽字体及缩放（`Scale=0.8`）、连字、字距（`LetterSpace=0.6`）。
- `pdf-engine: lualatex` + `pdf-engine-opts: ["-shell-escape"]`：`handoutWithNotes` 需要 shell-escape，缺此项会编译失败。
- `include-in-header: theme/header-verona.tex`：把导言区补充逐字插入。
- `keep-tex: true`：临时打开以保留中间 `.tex` 排查超界；排查完注释掉。此项只能写在 YAML 里，不能作命令行参数。

## 3 单章 YAML 头

```yaml
---
title: title
subtitle: subtitle
author: Your name
shortauthor: Your name
date: yyyy-mm-dd
institute: institute   # 插入 \newline 换行
shortinstitute: shortinstitute
---
```

- `title` / `subtitle`：封面与页脚标题；`shortauthor`、`shortinstitute`、`shorttitle` 供页脚栏显示，过长会被截断。
- `institute` 内换行用 `\newline`，整体不加引号。
- 其余 beamer 选项一律不写在章节文件里，避免与 `_quarto.yml` 冲突。

## 4 帧与边界

| 写法 | 边界含义 |
|------|----------|
| `# 标题` | 生成 `\section`，只进目录，不单独出节页 |
| `## 标题` | 开始新帧，标题进入帧标题（`\frametitle`） |
| `### 标题` | 帧内小标题（`slide-level: 2` 下不切帧） |
| `---` 单独成行 | 强制开始新帧；后面紧跟 `##` 不会多出空帧 |
| `. . .` 单独成行 | 帧内分步，编译为 `\pause` |
| `::: {.notes}` … `:::` | 讲者备注，编译为 `\note{}`，讲义模式下按 `handoutWithNotes` 排版 |

控制规则：

- 帧高固定（16:9 约 90 mm），内容不会自动缩放。装不下就拆帧，不压字号。
- `slide-level: 1` 时 `#` 即帧；`slide-level: 3` 时 `###` 也切帧。改这一项等于改全工程的分帧规则。
- 帧标题与上一个 `---` 之间不要插入其它内容，否则会生成无标题帧。
- 目录帧由 `toc: true` 自动插在正文前，不要手写 `\tableofcontents`。

## 5 分栏

````markdown
:::: {.columns align=center}
::: {.column width=40%}
左栏内容
:::
::: {.column width=60%}
右栏内容
:::
::::
````

- 外层 `.columns` 用四个冒号，内层 `.column` 用三个冒号，层数必须严格递减。
- `align=center` 垂直居中，可选 `align=top`、`align=bottom`。
- `width` 取百分数，两栏之和不超过 100%；留白靠调宽度，不靠 `\hspace`。
- 栏内可出现列表、公式、图片、表格；不要在 `.column` 内再开 `.columns`。

## 6 插图

```markdown
![](figures/xxx-01.png){height=5.5cm fig-align="center"}
![](figures/xxx-02.png){width=5cm fig-align="center"}
```

- 尺寸只用 `height=` 或 `width=` 二者之一，不写死宽高。
- `fig-align` 取 `center` / `left` / `right`；默认左对齐，单图通常写 `center`。
- 路径统一 `figures/NN-S-KK.png`（章-节-序号），与 `docs/figure-map.md` 对应。
- logo 与封面图在 `theme/header-verona.tex` 中设定，正文不重复引用：

```latex
\graphicspath{{figures/logo/}}
\logo{\includegraphics[width=0.8cm]{logo.png}}
\titlegraphic[height=5.8cm]{lib.png}{xshift=-16mm,yshift=3mm}
```

## 7 公式

行内与行间：

```latex
$x$
$$
...
$$
```

边界与结构：

- 行间公式 `$$` 与上下文文字之间不留空行，`$$` 也不缩进，缩进下文文字前需插入空行。
- 一帧内不堆叠多个独立 `$$` 块；能合并的用 `aligned` 合成一个块。
- 多行对齐用 `\begin{aligned} … \end{aligned}`，不用 `split`（与 `\tag`、编号配合易错）。
- 编号：`\tag{2}` 手动编号；`\eqno{(1)}` 只在 `$$` 块内单行场合使用。
- 分段函数用 `\begin{cases}`；矩阵用 `pmatrix` / `bmatrix` / `matrix`；多行对齐还可以用 `array{rl}`。
- 行距过挤时在换行符后加长度：`\\[6pt]`、`\\[8pt]`。
- 微分符号写 `\mathrm{d}`，单位写 `\mathrm{L^2T^{-1}}`，矢量与矩阵写 `\mathbf{}`，花体写 `\mathscr{}`（由 `rsfso` 提供）。
- 分式在行内用 `\dfrac` 保证可读；`\sum` 上下限需要正上下标时写 `\sum\limits_{i=1}^{n}`。
- 公式内强调用 `\alert{…}`，不写 `\color` 或字号命令（个别需要区分推导用色的位置例外，用 `\color{red}` 的 `\overbrace` 标注）。

## 8 行距与垂直间距

全局行距（`theme/header-verona.tex`）：

```latex
\usepackage{setspace}
\setstretch{1.2}
```

逐帧行距（帧标题下一行）：

```latex
\setstretch{0.9}
```

公式与文字的间距（全局收紧，`theme/header-verona.tex`）：

```latex
\AtBeginDocument{\everydisplay{%
  \abovedisplayskip=3pt plus 1pt minus 2pt
  \belowdisplayskip=3pt plus 1pt minus 2pt
  \abovedisplayshortskip=1pt
  \belowdisplayshortskip=1pt}}
```

- `\abovedisplayskip` 控制公式上方与文字的距离，`\belowdisplayskip` 控制下方；`shortskip` 对应公式前一行未满行的情况。
- 正文与公式之间靠上述四个长度调控，**不写** `\vspace`、`\vspace*`、`\medskip`、`\bigskip`。
- 一帧内需要分块留白时用空行分段，不叠加垂直间距命令。
- 局部收紧的顺序：`\setstretch{0.9}` → 合并 `$$` 块 → 拆帧；三步由轻到重。

## 9 字重与字号

全局正文（`theme/header-verona.tex`）：

```latex
\setbeamerfont{normal text}{shape=\upshape,series=\bfseries}
\AtBeginDocument{\usebeamerfont{normal text}}
```

结构与标题字号（`beamerthemeVerona.sty`）：

```latex
\setbeamerfont*{title}{size=\LARGE,series=\bfseries}
\setbeamerfont*{subtitle}{size=\normalsize,series=\mdseries}
\setbeamerfont*{frametitle}{size=\Large,series=\bfseries}
\setbeamerfont{framesubtitle}{series=\mdseries}
\setbeamerfont*{author}{size=\normalsize,series=\bfseries}
\setbeamerfont*{date}{size=\footnotesize}
\setbeamerfont*{tiny structure}{series=\mdseries,size=\fontsize{6}{6}}
```

block 字号（`theme/header-verona.tex`，六个变体一并设定）：

```latex
\setbeamerfont{block title}{size=\normalsize,series=\bfseries}
\setbeamerfont{block title alerted}{size=\normalsize,series=\bfseries}
\setbeamerfont{block title example}{size=\normalsize,series=\bfseries}
\setbeamerfont{block body}{size=\normalsize}
\setbeamerfont{block body alerted}{size=\normalsize}
\setbeamerfont{block body example}{size=\normalsize}
```

中文字体（`theme/header-verona.tex`）：

```latex
\setCJKmainfont[AutoFakeBold=2.0,ItalicFont={KaiTi}]{KaiTi}
\setCJKsansfont{SimHei}
\setCJKmonofont[AutoFakeBold]{FangSong}
\newcommand{\kai}{\CJKfamily{KaiTi}\mdseries}
\newcommand{\hei}{\CJKfamily{SimHei}\mdseries}
\newcommand{\song}{\CJKfamily{SimSun}\mdseries}
```

字重控制语句：

```latex
\bfseries     % 粗
\mdseries     % 常规（抵消所在环境的粗体）
\upshape      % 直立体（抵消斜体）
```

字号控制语句：

```latex
\normalsize  \small  \footnotesize  \scriptsize  \tiny
\large  \Large  \LARGE  \huge
{\small …}          % 用花括号分组限定作用范围
{\fontsize{8}{9.6}\selectfont …}   % 指定字号/行距
```

使用边界：

- 全局字重为粗体，正文不再写 `\textbf`；需要局部加粗用 `**文字**` 或 `\alert{}`。
- 正文不写 `\small`、`\footnotesize`、`\large` 等字号命令；装不下用 `\setstretch` 或拆帧。已确认超界的单帧可保留 `\small` 与 `\setstretch{0.9}`。
- 中文字体假粗强度区分：正文 `AutoFakeBold=2.0`（楷体笔画细，需更强假粗），西文 `AutoFakeBold=1.0`。
- 等宽字体缩放 `Scale=0.8` 只作用于 `monofont`，不影响正文字号。

## 10 颜色与强调

```latex
\alert{文字}                 % 结构色强调，替代手写颜色
\alert{$\dag$}               % 公式内强调
\usetheme[red]{Verona}       % 主题选项：showheader / red / gray / graytitle / colorblocks / noframetitlerule
```

配色定义（`beamerthemeVerona.sty` 顶部）：

```latex
\definecolor{Veronagreen}    {RGB}{60,90,30}
\definecolor{Veronablue}     {RGB}{20,60,90}
\definecolor{Veronaorange}   {RGB}{200,110,30}
\definecolor{Veronared}      {RGB}{135,35,35}
\definecolor{Veronagray}     {RGB}{105,105,110}
\definecolor{Veronagrayblue} {RGB}{10,100,100}
\definecolor{Veronagraygreen}{RGB}{105,105,10}
```

- 改配色只替换这七行，改完重新渲染即全局生效；当前为第 7 组（橄榄墨绿）。
- 正文不写 `\color{}`、`\textcolor{}`；主题选项之外的着色视为越界。
- 封面邮箱由 `\mail{yours@126.com}` 提供，写在 `theme/header-verona.tex`。

## 11 表格与引用

```markdown
| no.  | size       |
|:----:|:----------:|
| 1 | 397 |
```

- 列对齐用 `:---:`（居中）、`:---`（左）、`---:`（右），写在表头分隔行。
- 居中块用 `::: {.center}` … `:::`。
- 引用块用 `>` 起行；正文引用他人结论时使用，不用于强调。

## 12 编译与超界排查

```bash
quarto render xxxx.qmd
quarto preview
lualatex -shell-escape -interaction=nonstopmode xxxx.tex
python tools/check_overfull.py xxxx.tex xxxx.log 5
```

- 手工编译 `.tex` 必须在工程根目录执行，否则找不到 `theme/` 与 `figures/`。
- 超界判定阈值取 5 pt，低于此值不处理。
- 处理顺序：调 `\everydisplay` 间距 → 删 `\vspace`、合并 `$$` → 逐帧 `\setstretch{0.9}` → 拆帧。
- `keep-tex` 排查完必须注释掉，否则每次渲染都留中间文件。

## 13 handoutWithNotes（讲义 + 备注）

### 13.1 载入语句与选项

```latex
\usepackage[beamer-notes, slide-frame]{handoutWithNotes}
```

| 选项 | 默认 | 作用 |
|------|------|------|
| `beamer-notes` | 关 | 把备注正文排进备注栏；自动 `\setbeameroption{show notes}`、切 handout 模式、备注页模板置为 `plain` |
| `slide-frame` | 关 | 每张幻灯片加细边框 |
| `note-frame` | 关 | 备注栏加边框 |
| `lines=8` | 8 | 空白备注栏的横线行数（仅未开 `beamer-notes` 时有效） |
| `rule=\fboxrule` | 线宽 | 横线 / 方格线粗细（仅未开 `beamer-notes` 时有效） |
| `graph=5mm` | 关 | 备注栏改方格纸，等号后为格距（仅未开 `beamer-notes` 时有效） |

- 不开 `beamer-notes` 时，备注栏是供手写的空白横线页，`::: {.notes}` 的内容不输出。
- 开 `beamer-notes` 后，`lines` / `rule` / `graph` 全部失效，备注正文按实际内容排版。
- 选项只能写在 `\usepackage` 的方括号里，写在正文或其他位置无效。

### 13.2 版式语句

```latex
\pgfpagesuselayout{1 on 1 with notes}[a4paper, border shrink=8mm]
\pgfpagesuselayout{1 on 1 with notes landscape}[a4paper, border shrink=8mm]
\pgfpagesuselayout{2 on 1 with notes}[a4paper, border shrink=8mm]
\pgfpagesuselayout{2 on 1 with notes landscape}[a4paper, border shrink=8mm]
\pgfpagesuselayout{3 on 1 with notes}[a4paper, border shrink=8mm]
\pgfpagesuselayout{4 on 1 with notes}[a4paper, border shrink=8mm]
```

- 版式名只能从上面六个里取，拼写错误会报 `Layout ... undefined`。
- `1 on 1`：幻灯片在上、备注在下，各占半页；`2 on 1`：两页幻灯片在左列、两处备注在右列；`3 on 1` / `4 on 1` 依次加密。
- `border shrink` 控制页边距，值越大缩放越小；`a4paper` 只定纸张尺寸，**不改方向**，要横向必须用带 `landscape` 的版式名，或另加 `landscape` 选项。
- 该语句必须写在导言区，`theme/header-verona.tex` 末尾即位置；写进正文不生效。
- 需要 shell-escape：`pdf-engine-opts: ["-shell-escape"]` 不能删。

### 13.3 备注与控制边界

```markdown
::: {.notes}
备注正文，可含列表、公式
:::
```

```latex
\note{单行备注}
```

- 两种写法等价，`::: {.notes}` 适合多段内容，`\note{}` 适合一句提示；同一帧可写多次，按顺序合并。
- 备注只在 `beamer-notes` 模式下输出；正文页（放映版）不受影响，`::: {.notes}` 块在放映 PDF 中直接消失。
- 讲义模式即 handout 模式，`. . .`（`\pause`）只保留最终状态，分步页不会逐页出现。
- 目录帧按普通幻灯片计入讲义，会占掉第一组位置。
- 备注文字随逻辑页一起缩放：`2 on 1` 下约为原字号的 50%，偏小时用

```latex
\AtBeginNote{\Large}
\AtEndNote{}
```

  反补字号；`\AtBeginNote` 只影响备注页，不动正文。

### 13.4 单章切换讲义 / 放映版

```yaml
format:
  beamer:
    theme: Verona
    documentclass: ctexbeamer
    pdf-engine: lualatex
    pdf-engine-opts: ["-shell-escape"]
    include-in-header:
      - theme/header-verona.tex
      - theme/handout-layout.tex
```

- 章节 YAML 里的 `format: beamer:` 是**整块替换**，不是合并：只写 `include-in-header` 会把 `theme`、字体、`pdf-engine` 一并丢掉，编译时在 `\mail` 处报 Undefined control sequence。
- 因此单章切换的做法是把 `\pgfpagesuselayout` 单独放进 `theme/handout-layout.tex`，并在该章 YAML 中重抄全部 beamer 选项。
- 更省事的做法：讲义版与放映版分两次渲染，只在 `theme/header-verona.tex` 末尾注释或取消注释那一行 `\pgfpagesuselayout`，章节文件一律不动。
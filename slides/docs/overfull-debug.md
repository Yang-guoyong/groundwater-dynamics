# 帧超界（Overfull \vbox）排查

## 超界原因

Beamer 帧高度固定（16:9 约 90 mm），不会自动缩放内容。超界由三个因素叠加造成：

| 因素 | 来源 | 影响 |
|------|------|------|
| 行距偏大 | `theme/header-verona.tex` 中 `\setstretch{1.2}` + 全局粗体 | 每行比默认高约 20% |
| 手写垂直间距 | 正文里的 `\vspace{1em}`、`\vspace{2em}` | 直接把内容往下推，是"看着空就补一点"的产物 |
| 多个独立公式块 | 一帧内多个 `$$…$$` | 每个公式块前后都带 `\abovedisplayskip`/`\belowabovedisplayskip`，累积可观 |

典型例子是"1.2 地下水状态方程"这一帧：`\vspace{1em}` + 文字 + `\vspace{2em}` + 文字 + 两个 `$$`，三条全中。

---

## 解决步骤（四步）

### 第 1 步：保留中间 .tex

在 `_quarto.yml` 的 `format: beamer:` 下加 `keep-tex: true`，然后正常渲染：

```bash
quarto render xxx.qmd
```

> 注意：`keep-tex` 是格式选项，只能写在 YAML 里；写成 `quarto render --keep-tex` 会报 `Unknown option --keep-tex (exit code 6)`。

### 第 2 步：手动编译拿 .log

Quarto 渲染后会清理中间文件，需对 `.tex` 再编一次（在工程根目录执行，保证能找到 `theme/` 与 `figures/`）：

```bash
# Windows
lualatex -shell-escape -interaction=nonstopmode xxx.tex > nul

# Linux/macOS
lualatex -shell-escape -interaction=nonstopmode xxx.tex > /dev/null
```

### 第 3 步：脚本定位超界帧

帧超界时 log 中一定有 `Overfull \vbox (xx.xpt too high)`，它出现在对应页 `[n]` 输出标记之前。用 `tools/check_overfull.py` 把页码映射回帧标题：

```bash
python tools/check_overfull.py xxx.tex xxx.log 5
```

输出超界页码、超出量（pt）和帧标题，只报 > 5 pt 的。横向超界把脚本中的 `vbox` 换成 `hbox`。

### 第 4 步：按代价从低到高修改

**方案 A：全局微调**（一行，解决大部分）
在 `theme/header-verona.tex` 中只收紧公式间距、不动正文行距：

```latex
\AtBeginDocument{\everydisplay{%
  \abovedisplayskip=3pt plus 1pt minus 2pt
  \belowdisplayskip=3pt plus 1pt minus 2pt}}
```

**方案 B：逐帧处理**（只动出问题的帧）
在帧标题下面加 `\setstretch{0.9}`，同时删掉该帧手写的 `\vspace`，把相邻多个 `$$…$$` 合并成一个 `aligned`。

**方案 C：拆帧**（内容确实装不下时）
加一条 `---` 分成两帧，`slide-level: 2` 自动切开，比强行 `\footnotesize` 更易读。

---

## 收尾

1. 重新执行第 2、3 步，直到脚本输出为空（或全部 < 5 pt）；
2. 排查完后注释掉 `_quarto.yml` 中的 `keep-tex: true`，避免渲染留下中间文件。
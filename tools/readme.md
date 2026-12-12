# tools

构建实验学生下载包的辅助脚本。均在**项目根目录**运行。

## build_downloads.py

从 `labs/lab-manual.qmd` 自动提取并生成学生实验包，写入 `labs/downloads/`：

- `common.py`：从「求参辅助函数」节精确提取的公共函数模块，与文档保持一致。
- `expN.qmd` / `expN.ipynb`：各单项实验源文件与 Jupyter 笔记本（自动剥离专供 PDF 展示的静态截图与写死输出，学生运行交互 cell 会自行生成）。
- 复制 `labs/lab-figs/` → `labs/downloads/fig_files/`，保证笔记本独立运行时图片可显示。

默认预览（不写文件），加 `--apply` 才真正生成与转换：

```
python tools/build_downloads.py --apply
```

## pack_downloads.py

把 `labs/downloads/` 打包为 `experiments.zip`（含实验报告模板 `lab-report-template-2026.docx`），供网站下载。职责单一：不生成、不修改、不删除任何源文件，仅重建（覆盖）zip 自身，并排除运行时垃圾（`.ipynb_checkpoints` / `__pycache__` / 临时 html 等）。

```
python tools/pack_downloads.py --apply
```

之后运行 `quarto render`，`experiments.zip` 与报告模板会被自动复制进 `_site/` 供网站下载。

> 幻灯片 Beamer 专用的 overfull 盒子检查脚本位于 `slides/tools/check_overfull.py`。
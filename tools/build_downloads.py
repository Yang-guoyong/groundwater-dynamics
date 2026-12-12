"""
从 labs/lab-manual.qmd 生成学生下载包：
  labs/downloads/common.py  —— 公共函数模块（精确提取，与源文件字节一致）
  labs/downloads/expN.qmd   —— 单项实验源文件（注入引导 cell）
  labs/downloads/expN.ipynb —— Jupyter 笔记本（quarto convert 自动转换）
不修改源文件。默认预览模式，加 --apply 才真正写入与转换。
"""
import re, sys, ast, subprocess, shutil, json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "labs" / "lab-manual.qmd"
OUT = BASE / "labs" / "downloads"
APPLY = "--apply" in sys.argv

text = SRC.read_text(encoding="utf-8-sig")
lines = text.splitlines(keepends=True)

# 1. 跟踪代码围栏，找出所有真正的一级标题
in_fence = False
h1 = []
for i, ln in enumerate(lines):
    s = ln.rstrip("\n").rstrip("\r")
    if s.lstrip().startswith("```"):
        in_fence = not in_fence
        continue
    if not in_fence and re.match(r"^# [^#]", s):
        h1.append((i + 1, s[2:].strip()))

print("=== 检测到的一级标题（章节地图）===")
for no, (ln, t) in enumerate(h1, 1):
    print(f"  [{no:2d}] 行{ln:5d}: {t}")

exp_sections = [(ln, t) for ln, t in h1 if t.startswith("实验")]
print(f"\n共识别 {len(exp_sections)} 个实验：")
for ln, t in exp_sections:
    print(f"  行{ln:5d}: {t}")

all_h1_lines = [ln for ln, _ in h1]
def slice_section(start_ln):
    idx = all_h1_lines.index(start_ln)
    end_ln = all_h1_lines[idx + 1] if idx + 1 < len(all_h1_lines) else len(lines) + 1
    return lines[start_ln - 1:end_ln - 1]

# 2. 提取 common.py：定位“求参辅助函数”下的首个 python 代码块
def extract_common_cell():
    hd = next((i for i, ln in enumerate(lines) if ln.strip() == "## 求参辅助函数"), None)
    assert hd is not None, "未找到 ## 求参辅助函数"
    j = hd
    while j < len(lines) and not lines[j].lstrip().startswith("```{python}"):
        j += 1
    assert j < len(lines), "未找到公共函数代码块"
    body = []
    k = j + 1
    while k < len(lines) and not lines[k].lstrip().startswith("```"):
        body.append(lines[k])
        k += 1
    while body and body[0].strip() == "":
        body.pop(0)
    while body and body[-1].strip() == "":
        body.pop()
    return "".join(body)

common_body = extract_common_cell()
ast.parse(common_body)
print(f"\ncommon.py 提取成功，{len(common_body.splitlines())} 行，语法校验通过")

# 3. 引导 cell
BOOTSTRAP = (
    "```{python}\n"
    "# ===== 公共依赖（common.py 须与本笔记本同目录）=====\n"
    "import os\n"
    "os.makedirs(\"fig_files/auto\", exist_ok=True)  # 确保 plt.savefig 目标目录存在\n"
    "import numpy as np\n"
    "import math\n"
    "import scipy.special as sps\n"
    "import matplotlib.pyplot as plt\n"
    "from common import *   # initial_parameters / setup_matplotlib / hantush_jacob / plot_type_curves / setup_semilog_axes\n"
    "```\n\n"
)

def make_qmd(title, section_lines):
    fm = f'---\ntitle: "{title}"\njupyter: py_gw\n---\n\n'
    return fm + BOOTSTRAP + "".join(section_lines)

def strip_cell_options(qmd_text):
    """去掉代码块内以 #| 开头的 Quarto cell 选项行（仅生成 ipynb 用）。
    只删除整行匹配的 #| 指令（如 #| eval: false / #| label / #| fig-cap），
    不动行内注释、不动代码。qmd 成品保留这些行，供 Quarto 渲染。"""
    out = []
    in_fence = False
    for ln in qmd_text.splitlines(keepends=True):
        s = ln.rstrip("\r\n")
        if s.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(ln)
            continue
        if in_fence and re.match(r"^\s*#\|", ln):
            continue   # 跳过 Quarto 选项行
        out.append(ln)
    return "".join(out)

def strip_quarto_markdown(text):
    """剥离 Quarto/Pandoc 专属的 markdown 语法，仅用于生成 ipynb 的临时 qmd。
    VSCode/Jupyter 的标准 markdown 渲染器不认识这些语法：表格标题行
    ': 例 1 数据 {#tbl-x}' 会导致整个 cell 渲染失败（显示 Empty markdown cell）；
    '@fig-xxx' 会显示成原始文本。成品 qmd 保留这些语法供 Quarto 正常渲染。
      1. 表格标题行 ': 标题 {#id}' → 去掉前缀冒号与引用 ID，转为加粗标题
      2. 行尾 Pandoc 锚点 '{#identifier}' → 删除（标题/表格的交叉引用 ID）
      3. 交叉引用 '@fig-xxx'/'@tbl-xxx' → '下图'/'下表'
    代码围栏内部不处理。"""
    out = []
    in_fence = False
    for ln in text.splitlines(keepends=True):
        s = ln.rstrip("\r\n")
        nl = ln[len(s):]   # 保留原换行符（\n 或 \r\n）
        if s.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(ln)
            continue
        if in_fence:
            out.append(ln)
            continue
        s2 = re.sub(r"@fig-[\w-]+", "下图", s)
        s2 = re.sub(r"@tbl-[\w-]+", "下表", s2)
        s2 = re.sub(r"@(?:sec|eq|lst)-[\w-]+", "", s2)
        s2 = re.sub(r"\s*\{#[^}]+\}\s*$", "", s2)   # 行尾 {#id}
        m = re.match(r"^(\s*):\s+(.*\S)\s*$", s2)        # 表格标题行
        if m:
            s2 = f"{m.group(1)}**{m.group(2)}**"
            # 表格标题转为普通段落后，必须与上方表格之间留一个空行，
            # 否则标准 markdown 渲染器无法识别表格边界，表格显示异常
            if out and out[-1].strip() != "":
                out.append(nl if nl else "\n")
        out.append(s2 + nl)
    return "".join(out)

def strip_frontmatter_cell(ipynb_path):
    """删除 ipynb 中由 qmd frontmatter 生成的 markdown cell（内容为 ---...--- 的 YAML）。
    frontmatter 是给 Quarto 用的元数据，notebook 里无用，且 markdown 渲染 --- 会变丑。
    正文已有 # 实验N 标题，删除后 notebook 直接从引导代码 cell 开始，最干净。"""
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    kept = []
    removed = 0
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            src = cell.get("source", "")
            if isinstance(src, list):
                src = "".join(src)
            s = src.strip()
            if s.startswith("---") and ("title:" in s or "jupyter:" in s):
                removed += 1
                continue
        kept.append(cell)
    nb["cells"] = kept
    ipynb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return removed

def compact_blank_lines(text):
    """压缩代码块外的连续空行：连续 ≥2 个空行 → 1 个空行。
    代码围栏内部（```...```）保持原样，避免破坏代码格式。
    仅作用于代码块外的正文，让 qmd / markdown 源码更整洁。"""
    out = []
    in_fence = False
    blank_run = 0
    for ln in text.splitlines(keepends=True):
        s = ln.rstrip("\r\n")
        if s.lstrip().startswith("```"):
            in_fence = not in_fence
            blank_run = 0
            out.append(ln)
            continue
        if in_fence:
            out.append(ln)
            continue
        if s.strip() == "":
            blank_run += 1
            if blank_run <= 1:
                out.append(ln)
            # 多余的连续空行直接丢弃
        else:
            blank_run = 0
            out.append(ln)
    return "".join(out)

def clean_ipynb(ipynb_path):
    """清理 notebook：
      1. 删除 source 为空或仅空白的 cell（空单元格）
      2. 压缩 markdown cell 内的连续空行（与 qmd 保持一致）
    返回删除的空 cell 数量。"""
    nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
    kept = []
    removed = 0
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        joined = "".join(src) if isinstance(src, list) else src
        if joined.strip() == "":
            removed += 1
            continue
        if cell.get("cell_type") == "markdown":
            compacted = compact_blank_lines(joined)
            cell["source"] = (compacted.splitlines(keepends=True)
                               if isinstance(src, list) else compacted)
        kept.append(cell)
    nb["cells"] = kept
    ipynb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1),
                          encoding="utf-8")
    return removed

def purge_manual(qmd_text):
    """删除产物中的两类手工插入内容（源文件 labs/lab-manual.qmd 保留不动）：
      1. 静态 UI 截图：markdown 行 ![...](lab-figs/...) 或 ![...](fig_files/...)
         ——提前做好的交互界面截图，专供 PDF/网站渲染；学生跑交互 cell 会自己出 UI
      2. 手工输出片段：以 #| echo: false 开头的 python cell（写死的结果值+print）
         ——专供 PDF 展示拟合结果；学生跑交互会自己算出结果，写死值反而误导
    只作用于 labs/downloads/expN.qmd 与由其转换的 ipynb，不碰源文件。"""
    out = []
    in_fence = False
    cur_cell = []
    for ln in qmd_text.splitlines(keepends=True):
        s = ln.rstrip("\r\n")
        if s.lstrip().startswith("```"):
            if not in_fence:
                in_fence = True
                cur_cell = [ln]
            else:
                cur_cell.append(ln)
                # 子串匹配 echo:false cell（比正则更可靠，避免换行符/缩进问题）
                is_echo_false = any("#|" in cl and "echo" in cl and "false" in cl
                                    for cl in cur_cell)
                if not is_echo_false:
                    out.extend(cur_cell)
                in_fence = False
                cur_cell = []
            continue
        if in_fence:
            cur_cell.append(ln)
        elif re.match(r"^\s*!\[[^\]]*\]\((?:lab-figs|fig_files|lab_fig_files)/", s):
            continue   # 跳过静态截图 markdown 行
        else:
            out.append(ln)
    return "".join(out)

def preview_purge(qmd_text):
    """预览：返回将被删除的 (图片列表, echo:false cell 首行列表)。"""
    imgs, echos = [], []
    in_fence = False
    cur_cell = []
    for ln in qmd_text.splitlines(keepends=True):
        s = ln.rstrip("\r\n")
        if s.lstrip().startswith("```"):
            if not in_fence:
                in_fence = True; cur_cell = [ln]
            else:
                cur_cell.append(ln)
                if any("#|" in cl and "echo" in cl and "false" in cl
                       for cl in cur_cell):
                    body = [c.strip() for c in cur_cell[1:-1] if c.strip()]
                    echos.append(body[0] if body else "(空)")
                in_fence = False; cur_cell = []
            continue
        if in_fence:
            cur_cell.append(ln)   # 围栏内的代码行必须加入 cur_cell，否则匹配不到
        elif re.match(r"^\s*!\[[^\]]*\]\((?:lab-figs|fig_files|lab_fig_files)/", s):
            imgs.append(s.strip())
    return imgs, echos

# 预览：统计各实验将被剥离的 #| 选项行数
print("\n=== ipynb 将剥离的 Quarto 选项行（#| ...）===")
for ln, title in exp_sections:
    n = int(re.match(r"实验\s*(\d+)", title).group(1))
    sec = slice_section(ln)
    qtext = make_qmd(title, sec)
    s1 = qtext.splitlines()
    s2 = strip_cell_options(qtext).splitlines()
    print(f"  exp{n}: 剥离 {len(s1) - len(s2)} 行")

print("\n=== 产物将删除的手工内容（源文件保留，供 PDF 渲染）===")
for ln, title in exp_sections:
    n = int(re.match(r"实验\s*(\d+)", title).group(1))
    qtext = make_qmd(title, slice_section(ln))
    imgs, echos = preview_purge(qtext)
    print(f"  exp{n}: 删静态图 {len(imgs)} 张，删 echo:false 输出 cell {len(echos)} 个")
    for img in imgs:
        print(f"      [图] {img[:70]}")
    for ec in echos:
        print(f"      [输出] {ec[:70]}")

# 4. 执行
if not APPLY:
    print("\n【预览模式】未写入任何文件。确认章节地图无误后，运行：")
    print("    python tools/build_downloads.py --apply")
    sys.exit(0)

OUT.mkdir(exist_ok=True)

header = (
    '"""《地下水动力学》实验指导书 —— 公共函数模块。\n'
    '由 labs/lab-manual.qmd 「求参辅助函数」节自动提取，与文档版本保持一致。\n'
    '在各实验笔记本中使用：from common import *\n"""\n\n'
)
(OUT / "common.py").write_text(header + common_body, encoding="utf-8")
print(f"\n写出 {OUT/'common.py'}")

results = []
for ln, title in exp_sections:
    m = re.match(r"实验\s*(\d+)", title)
    n = int(m.group(1))
    sec = slice_section(ln)
    qmd_text = make_qmd(title, sec)
    qmd_text = purge_manual(qmd_text)   # 产物删除静态截图+手工输出片段（源文件保留）
    qmd_text = compact_blank_lines(qmd_text)   # 压缩代码块外的连续空行
    qmd_path = OUT / f"exp{n}.qmd"
    qmd_path.write_text(qmd_text, encoding="utf-8")
    # ipynb 用剥离了 #| 选项的临时 qmd 转换（成品 qmd 保留选项供渲染）
    stripped = strip_cell_options(qmd_text)
    stripped = strip_quarto_markdown(stripped)   # 剥离 Quarto 专属 markdown，避免 notebook 渲染失败
    tmp_qmd = OUT / f"_exp{n}_strip.qmd"
    tmp_qmd.write_text(stripped, encoding="utf-8")
    # 提取所有 python cell 做语法校验
    fence = False
    cells = []
    cur = []
    for ln2 in qmd_text.splitlines(keepends=True):
        if ln2.lstrip().startswith("```"):
            if fence:
                cells.append("".join(cur))
                cur = []
            fence = not fence
            continue
        if fence:
            cur.append(ln2)
    bad = []
    for c in cells:
        ls = c.splitlines()
        if ls and ("python" in ls[0]):
            try:
                ast.parse("\n".join(ls[1:]))
            except SyntaxError as e:
                bad.append(str(e))
    ipynb_path = OUT / f"exp{n}.ipynb"
    r = subprocess.run(
        ["quarto", "convert", str(tmp_qmd), "-o", str(ipynb_path)],
        capture_output=True, text=True, cwd=str(BASE),
    )
    tmp_qmd.unlink(missing_ok=True)
    ok = ipynb_path.exists() and r.returncode == 0
    n_fm = strip_frontmatter_cell(ipynb_path) if ok else 0
    n_clean = clean_ipynb(ipynb_path) if ok else 0
    results.append((n, title, ok, bad))
    tag = "OK" if ok and not bad else "FAIL"
    print(f"{tag} exp{n}: qmd写出，ipynb转换{'成功' if ok else '失败'}{'，清理frontmatter cell '+str(n_fm)+'个' if ok else ''}{'，删空cell '+str(n_clean)+'个' if ok else ''}{'，语法问题:'+str(bad) if bad else ''}")
    if not ok:
        print(f"     [quarto 错误] rc={r.returncode}")
        if r.stdout.strip(): print(f"     stdout: {r.stdout.strip()}")
        if r.stderr.strip(): print(f"     stderr: {r.stderr.strip()}")

# 5. 复制 fig_files 资源目录（静态截图 + auto 目录），保证笔记本独立运行、图片正常显示
src_fig = BASE / "labs" / "lab-figs"
if src_fig.is_dir():
    shutil.copytree(src_fig, OUT / "fig_files", dirs_exist_ok=True)
    print(f"\n已复制 fig_files 资源目录 → {OUT / 'fig_files'}")
else:
    print(f"\n注意: 未找到 {src_fig}，fig_files 未复制")

print("\n=== 汇总 ===")
allok = all(ok and not bad for _, _, ok, bad in results)
for n, title, ok, bad in results:
    print(f"  exp{n} {title[:30]:<30} {'OK' if ok and not bad else 'FAIL'}")
print("\n全部成功" if allok else "\n存在问题（见上）")
print(f"\n产物目录: {OUT}")
print("下一步:")
print("  1. 用 Jupyter 打开 labs/downloads 里的 expN.ipynb 逐个运行验证（common.py 在同目录）")
print("  2. 验证无误后，运行 python tools/pack_downloads.py 打包 experiments.zip")
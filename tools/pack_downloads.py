"""
把 labs/downloads/ 打包成 experiments.zip，供网站下载。
职责单一：只负责打包，不生成、不修改、不删除任何源文件。
  打包后 labs/downloads/ 下的 qmd / ipynb / common.py / fig_files 全部保留，
  仅重建（覆盖）experiments.zip 自身。
排除运行时垃圾：.ipynb_checkpoints / __pycache__ / zip 自身。

默认预览模式（仅打印将打包的文件清单），加 --apply 才真正写入 zip。
"""
import sys, zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "labs" / "downloads"
APPLY = "--apply" in sys.argv

if not OUT.is_dir():
    print(f"错误: 未找到目录 {OUT}")
    print("请先运行: python tools/build_downloads.py --apply")
    sys.exit(1)

zip_path = OUT / "experiments.zip"
skip_dirs = {".ipynb_checkpoints", "__pycache__", "__marimo__"}
# 临时渲染产物 / 编译缓存后缀，不打入学生下载包
skip_suffixes = {".html", "htm", ".pyc"}

# 收集要打包的文件
files = []
skipped = []
for p in sorted(OUT.rglob("*")):
    if p.is_dir():
        continue
    rel = p.relative_to(OUT)
    if any(part in skip_dirs for part in rel.parts):
        continue
    if p.name == "experiments.zip":
        continue
    if p.suffix.lower() in skip_suffixes:
        skipped.append(rel)
        continue
    files.append((p, rel))

print(f"=== 将打包到 {zip_path.name}（共 {len(files)} 个文件）===")
total = 0
for p, rel in files:
    kb = p.stat().st_size // 1024
    total += kb
    print(f"  {rel}  ({kb} KB)")
print(f"  合计约 {total} KB")
if skipped:
    print(f"\n已跳过 {len(skipped)} 个临时文件（不打包）：")
    for s in skipped:
        print(f"  [跳过] {s}")

if not APPLY:
    print("\n【预览模式】未写入 zip。确认清单无误后，运行：")
    print("    python tools/pack_downloads.py --apply")
    sys.exit(0)

# 保护断言：打包前记录所有源文件（除 zip 自身外），打包后必须全部仍存在
protected = [p for p, _ in files]

try:
    if zip_path.exists():
        zip_path.unlink()   # 仅删除旧的 zip 自身，不碰任何源文件
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p, rel in files:
            zf.write(p, rel)
except Exception:
    raise

# 校验：所有源文件打包后依然存在（防误删）
missing = [p for p in protected if not p.exists()]
assert not missing, f"打包异常：以下源文件被误删 {missing}"

size_kb = zip_path.stat().st_size // 1024
print(f"\n已打包: {zip_path}（{size_kb} KB）")
print(f"  源文件全部保留 ✓（{len(protected)} 个，未删除任何 qmd/ipynb）")
print("  包含: common.py + exp1~6.ipynb + exp1~6.qmd + exp1~6.py (marimo) + fig_files/")
print("  学生下载后解压，用 Jupyter Lab 打开 expN.ipynb，或用 marimo edit expN.py 运行")
print("  之后运行 quarto render，zip 会自动复制进 _site/ 供网站下载")
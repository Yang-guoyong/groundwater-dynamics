#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重采样 slides/slide-figs 下的位图，使其像素匹配 beamer 16:9 (DPI=250) 的实际显示尺寸。

所需像素只与“图上纸后占多大”有关：px = mm × DPI / 25.4。
扫描 slides/slide-*.qmd，解析每张图的 height=/width=（cm），结合图片自身宽高比
换算所需像素宽，向上取整到 10，用 ImageMagick（退回 Pillow）等比重采样。

约束：
  * 按目标尺寸等比重采样，可放大可缩小；源像素不足时插值放大，报告中单独标注。
  * 满高 886 px（≈\\textheight 90mm）；超过则按 0.9\\textheight（≈800px）限高，
    并提示在 qmd 里把该图改为 height=0.9\\textheight。
  * 不改 qmd，只改图片像素；未引用的图与 logo/ 单独列出。

用法：
  python tools/resize_slide_figs.py                 # 只打印计划，不写盘
  python tools/resize_slide_figs.py --apply          # 真正重采样（覆盖原图）
  python tools/resize_slide_figs.py --apply --backup # 先备份到 slide-figs/.orig/
  python tools/resize_slide_figs.py --round 100      # 取整到 100 px（默认 10）
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

DPI = 250
TEXTWIDTH_MM = 160.0
MAX_H_PX = 886          # 满高上限，超过即顶出页面
SOFT_H_PX = 800         # 0.9\textheight，建议限高

# logo / 封面图在 theme/header-verona.tex 中引用（不在 qmd），手动给出显示尺寸（cm）
LOGO_SPECS = {
    "cumt-logo.png": ("width", 0.8),
    "lib.png":       ("height", 5.8),
}

IMG_RE = re.compile(r'!\[[^\]]*\]\(([^)]+)\)(?:\{([^}]*)\})?')
HEIGHT_RE = re.compile(r'height\s*=\s*"?([0-9]+(?:\.[0-9]+)?)\s*cm"?')
WIDTH_RE = re.compile(r'width\s*=\s*"?([0-9]+(?:\.[0-9]+)?)\s*cm"?')
WIDTH_PCT_RE = re.compile(r'width\s*=\s*"?([0-9]+(?:\.[0-9]+)?)\s*%"?')
# 纯数字(px)：数字后不能紧跟数字或 %，避免误吞 cm / 百分比；代码里按 cm > % > px 顺序判定
WIDTH_PX_RE = re.compile(r'width\s*=\s*"?(\d+)\s*(?:px)?"?(?![\d%])')
HEIGHT_PX_RE = re.compile(r'height\s*=\s*"?(\d+)\s*(?:px)?"?(?![\d%])')

def mm_to_px(mm: float, dpi: float = DPI) -> float:
    return mm * dpi / 25.4

def ceil_to(x: float, step: int) -> int:
    """向上取整到 step（取上一档，宁多勿少）。"""
    return int(-(-x // step)) * step

def resolve_dirs(figs_dir: str | None) -> tuple[Path, Path]:
    """返回 (qmd 根目录, 图片目录)。figs_dir 未给时自动探测 slides/slide-figs。"""
    if figs_dir:
        figdir = Path(figs_dir).resolve()
        if not figdir.is_dir():
            raise SystemExit(f"图片目录不存在: {figdir}")
        return figdir.parent, figdir
    here = Path(__file__).resolve().parent          # slides/tools
    slides = here.parent
    if (slides / "slide-figs").is_dir():
        return slides, slides / "slide-figs"
    cwd = Path.cwd()
    if (cwd / "slides" / "slide-figs").is_dir():
        return cwd / "slides", cwd / "slides" / "slide-figs"
    raise SystemExit("找不到 slide-figs 目录，请用 --figs-dir 指定，或在工程内运行本脚本。")

def magick_available() -> bool:
    try:
        subprocess.run(["magick", "-version"], capture_output=True, check=False)
        return True
    except FileNotFoundError:
        return False

def identify(path: Path):
    """返回 (w, h)，优先 magick identify，退回 PIL。"""
    try:
        out = subprocess.run(
            ["magick", "identify", "-format", "%w %h", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        w, h = map(int, out.split())
        return w, h
    except Exception:
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception as e:
        raise SystemExit(f"无法读取尺寸 {path}: {e}（请安装 ImageMagick 或 Pillow）")

def resize_image(src: Path, target: int, by: str, backup_dir: Path | None) -> None:
    """by='w': 按宽等比缩放到 target；by='h': 按高等比缩放到 target。"""
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, backup_dir / src.name)
    tmp = src.with_suffix(src.suffix + ".tmp")
    geom = f"{target}x" if by == "w" else f"x{target}"
    done = False
    try:
        subprocess.run(
            ["magick", str(src), "-resize", geom, "-strip", str(tmp)],
            check=True, capture_output=True,
        )
        done = True
    except Exception:
        try:
            from PIL import Image
            with Image.open(src) as im:
                if by == "w":
                    nw, nh = target, round(im.height * target / im.width)
                else:
                    nh, nw = target, round(im.width * target / im.height)
                im.resize((nw, nh), Image.LANCZOS).save(tmp)
            done = True
        except Exception as e:
            raise SystemExit(f"重采样失败 {src}: {e}")
    if done:
        os.replace(tmp, src)

def main():
    ap = argparse.ArgumentParser(description="按文档显示尺寸重采样位图（beamer 或 A4）")
    ap.add_argument("--apply", action="store_true", help="真正写盘（默认只预览）")
    ap.add_argument("--backup", action="store_true", help="写盘前备份到 <figs>/.orig/")
    ap.add_argument("--round", type=int, default=10, help="取整粒度 px（默认 10）")
    ap.add_argument("--dpi", type=float, default=DPI, help=f"目标 DPI（默认 {DPI}）")
    ap.add_argument("--textwidth-mm", type=float, default=TEXTWIDTH_MM,
                    help=f"版心宽 mm，裸引用按此满宽计（默认 {TEXTWIDTH_MM}）")
    ap.add_argument("--max-h-px", type=int, default=MAX_H_PX,
                    help=f"满高上限 px，超过则限高（默认 {MAX_H_PX}）")
    ap.add_argument("--soft-h-px", type=int, default=SOFT_H_PX,
                    help=f"限高目标 px（默认 {SOFT_H_PX}）")
    ap.add_argument("--figs-dir", default=None, help="图片目录（默认自动找 slides/slide-figs）")
    ap.add_argument("--qmd-dir", default=None, help="qmd 所在目录（默认 figs-dir 父目录）")
    ap.add_argument("--qmd-glob", default="slide-*.qmd", help="qmd/md 匹配模式（默认 slide-*.qmd）")
    ap.add_argument("--px-dpi", type=float, default=96.0,
                    help="纯数字 width/height(px) 换算物理尺寸用的 DPI（默认 96，Quarto/Pandoc 默认值）")
    args = ap.parse_args()

    root, figdir = resolve_dirs(args.figs_dir)
    qmd_dir = Path(args.qmd_dir).resolve() if args.qmd_dir else root
    dpi, tw_mm, max_h, soft_h, px_dpi = (
        args.dpi, args.textwidth_mm, args.max_h_px, args.soft_h_px, args.px_dpi)
    use_magick = magick_available()
    backup_dir = (figdir / ".orig") if (args.apply and args.backup) else None

    # 1) 收集图片当前尺寸（跳过 .orig 等隐藏目录）
    files = {}
    for p in sorted(figdir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        if any(part.startswith(".") for part in p.relative_to(figdir).parts):
            continue
        rel = p.relative_to(figdir).as_posix()
        files[rel] = p
    dims = {rel: identify(p) for rel, p in files.items()}
    # 目标尺寸用备份原图(.orig)的宽高比计算，保证重跑时目标稳定（幂等）；
    # 当前文件尺寸(dims)只用于判断是否已达标。
    ref_dims = {}
    for rel, p in files.items():
        orig = figdir / ".orig" / rel
        ref_dims[rel] = identify(orig) if orig.is_file() else dims[rel]
    full_w = ceil_to(mm_to_px(tw_mm, dpi), args.round)   # 满版心宽像素

    # 2) 解析 qmd，累计每张图所需像素宽（取最大）
    need: dict[str, dict] = {}

    def add(rel: str, w_px: float, src: str):
        if rel not in need or w_px > need[rel]["w"]:
            need[rel] = {"w": w_px, "src": {src}}
        else:
            need[rel]["src"].add(src)

    figtag = figdir.name
    for qmd in sorted(qmd_dir.glob(args.qmd_glob)):
        text = qmd.read_text(encoding="utf-8")
        for m in IMG_RE.finditer(text):
            href, attrs = m.group(1), m.group(2) or ""
            if figtag not in href:
                continue
            rel = href.split(figtag + "/", 1)[-1].lstrip("/")
            if rel not in dims:
                continue
            w, h = ref_dims[rel]        # 用原图宽高比换算显示宽（稳定）
            # 优先 width，其次 height；单位优先级 cm > % > px，都没有则满版心
            wcm = WIDTH_RE.search(attrs)
            wpct = WIDTH_PCT_RE.search(attrs)
            wpx = WIDTH_PX_RE.search(attrs)
            hcm = HEIGHT_RE.search(attrs)
            hpx = HEIGHT_PX_RE.search(attrs)
            if wcm:
                disp_w_mm = float(wcm.group(1)) * 10
            elif wpct:
                disp_w_mm = tw_mm * float(wpct.group(1)) / 100.0
            elif wpx:
                disp_w_mm = float(wpx.group(1)) / px_dpi * 25.4   # CSS px → 物理 mm
            elif hcm:
                disp_w_mm = float(hcm.group(1)) * 10 * w / h
            elif hpx:
                disp_w_mm = float(hpx.group(1)) / px_dpi * 25.4 * w / h
            else:
                disp_w_mm = tw_mm       # 裸引用按满宽计
            add(rel, mm_to_px(disp_w_mm, dpi), qmd.name)

    for name, (kind, val) in LOGO_SPECS.items():
        rel = f"logo/{name}"
        if rel in dims:
            w, h = ref_dims[rel]        # 用原图宽高比换算显示宽（稳定）
            disp_w_mm = val * 10 if kind == "width" else val * 10 * w / h
            add(rel, mm_to_px(disp_w_mm, dpi), "header-verona.tex")

    # 3) 计算目标尺寸并执行
    rows, flagged, wide, under, unreferenced = [], [], [], [], []
    for rel, p in files.items():
        w, h = dims[rel]                       # 当前实际尺寸
        rw, rh0 = ref_dims[rel]                # 原图尺寸（宽高比稳定）
        if rel not in need:
            unreferenced.append(rel)
            continue
        tw = ceil_to(need[rel]["w"], args.round)
        rh = tw * rh0 / rw                     # 用原图宽高比算目标高
        if tw > full_w:                        # 显示宽超过版心，将水平溢出
            wide.append((rel, tw, ",".join(sorted(need[rel]["src"]))))
        if rh > max_h:                      # 顶出，按 0.9\textheight 限高
            fh = soft_h
            fw = ceil_to(fh * rw / rh0, args.round)
            by, flag = "h", True
        else:
            fw, fh, by, flag = tw, round(rh), "w", False
        if flag:
            flagged.append((rel, tw, round(rh), fw, fh, ",".join(sorted(need[rel]["src"]))))
        # 已达标（精确相等，或与目标差在一个取整档内）→ 跳过，保证幂等
        if (w, h) == (fw, fh) or (abs(w - fw) < args.round and abs(h - fh) <= args.round):
            rows.append((rel, f"{w}x{h}", f"{fw}x{fh}", "keep", ""))
            continue
        if w < fw:
            under.append((rel, w, fw))         # 需放大（源像素不足）
        rows.append((rel, f"{w}x{h}", f"{fw}x{fh}", "resize", by))
        if args.apply:
            resize_image(p, fw if by == "w" else fh, by, backup_dir)

    # 4) 报告
    label = f"{figdir.parent.name}/{figdir.name}"
    print(f"=== {label} 重采样计划（DPI={dpi:g}, 取整={args.round}px, "
          f"预览={not args.apply}, 工具={'magick' if use_magick else 'PIL'}）===")
    print(f"图片总数 {len(files)} | 已引用 {len(files)-len(unreferenced)} | "
          f"未引用 {len(unreferenced)}\n")
    print(f"{'文件':<22}{'当前':>12}{'目标':>12}{'动作':>9}")
    for rel, cur, tgt, act, by in rows:
        if act == "resize":
            print(f"{rel:<22}{cur:>12}{tgt:>12}{('resize·'+by):>9}")
    if wide:
        print(f"\n[!] 显示宽超过版心({full_w}px)，将在帧内水平溢出/被裁切：")
        print("    通常是用 height= 引用了超宽图，建议改用 width=\\textwidth：")
        for rel, tw, src in wide:
            print(f"    {rel}: 显示需宽 {tw}px  （{src}）")
    if flagged:
        print(f"\n[!] 按宽换算后高度 > {max_h} px，已按 {soft_h} px(0.9\\textheight) 限高。")
        print("    请在对应 qmd 把该图 height=... 改为 height=0.9\\textheight：")
        for rel, tw, rh, fw, fh, src in flagged:
            print(f"    {rel}: 原需 {tw}x{rh} -> 限高 {fw}x{fh}  （{src}）")
    if under:
        print(f"\n[i] 源像素不足，已插值放大（可能略糊，建议回源出更高清原图）：{len(under)} 张")
        for rel, w, fw in under:
            print(f"    {rel}: 当前 {w}px -> 放大到 {fw}px")
    if unreferenced:
        print(f"\n[?] 未在 {args.qmd_glob} 引用（未处理）：{len(unreferenced)} 张")
        for rel in unreferenced:
            print(f"    {rel}")
    n = sum(1 for r in rows if r[3] == "resize")
    print(f"\n合计重采样 {n} 张；" + ("已写盘。" if args.apply else "未写盘（加 --apply 执行）。"))

if __name__ == "__main__":
    main()
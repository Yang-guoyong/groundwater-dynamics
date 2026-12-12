#!/usr/bin/env python3
"""定位 Beamer 帧超界（Overfull \\vbox）页码与帧标题。

用法（在工程根目录执行）:
    python tools/check_overfull.py ch01-basic-concepts.tex ch01-basic-concepts.log [阈值pt]

前置：_quarto.yml 中打开 keep-tex: true 渲染一次，再对 .tex 手动 lualatex 一次拿到 .log。
横向超界：把下面的 vbox 换成 hbox。
"""
import re, sys

tex = open(sys.argv[1], errors='ignore').read()
log = open(sys.argv[2], errors='ignore').read()
TH = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0   # 只报 > 5pt 的

# 1) 按顺序取出所有 frame 的标题
frames = []
for m in re.finditer(r'\\begin\{frame\}(\[[^\]]*\])?(\{([^{}]*)\})?', tex):
    title = m.group(3)
    if title is None:                       # 兼容 \frametitle 写法
        t = re.search(r'\\frametitle\{([^{}]*)\}', tex[m.end(): m.end()+400])
        title = t.group(1) if t else '(无标题)'
    frames.append(title)

# 2) 把 Overfull \vbox 归到它后面第一个 [n] 页
pending, bad = [], {}
for line in log.splitlines():
    m = re.search(r'Overfull \\vbox \((\d+(?:\.\d+)?)pt too high\)', line)
    if m:
        pending.append(float(m.group(1)))
        continue
    m = re.match(r'\[(\d+)', line)          # 页输出标记
    if m and pending:
        bad[int(m.group(1))] = max(pending)
        pending = []

print(f'{"页码":>5} {"超出":>8}  帧标题')
for page, pt in sorted(bad.items()):
    if pt < TH:
        continue
    idx = page - 1
    title = frames[idx] if idx < len(frames) else '?'
    print(f'{page:>5} {pt:>7.1f}pt  {title}')
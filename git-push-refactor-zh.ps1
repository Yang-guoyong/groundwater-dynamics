# ============================================================
#  把本次重构推到 GitHub，替换远程 main；删除备份分支 backup-original
#  仓库: git@github.com:Yang-guoyong/groundwater-dynamics.git
#  ?? force push 不可逆：远程 main 历史会被本地覆盖
# ============================================================

# ---------- 0. [方案B] 让课件 PDF 也入库（方案A 请跳过本段）----------
# 放开 slides 下的 slide-*.pdf，但仍忽略 LaTeX 中间文件
$gi = "slides/.gitignore"
(Get-Content $gi) -replace '(^\s*)\*\.pdf\s*$', '$1*.pdf  `n!slide-*.pdf' | Set-Content $gi -Encoding utf8
# 验证：应显示"未被忽略"
git check-ignore slides/slide-2-basic-concepts.pdf; if ($LASTEXITCODE -ne 0) { "  slide PDF 将入库 OK" }

# ---------- 1. 确认仓库与分支 ----------
git remote -v              # 应显示 origin -> Yang-guoyong/groundwater-dynamics
git branch --show-current  # 应为 main
git status                 # 确认工作区无意外改动

# ---------- 2. 暂存 + 提交全部重构 ----------
git add -A
git commit -m "重构：项目结构重整；freeze 全量启用；lectures/labs/slides 子项目配置标准化；根渲染仅生成 HTML，PDF 由子项目产出并经 resources 发布"

# ---------- 3. 强制覆盖远程 main（替换原内容）----------
git push -f origin main

# ---------- 4. 删除备份分支 backup-original（本地 + 远程）----------
git branch -D backup-original
git push origin --delete backup-original

# ---------- 5. 清理本地对已删除远程分支的跟踪引用 ----------
git fetch --prune
git branch -a   # 确认只剩 main / gh-pages
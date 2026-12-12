#Requires -Version 5
<#
.SYNOPSIS
  Push the refactor to GitHub, replace remote main, and delete backup branch
  backup-original.
  Repo: git@github.com:Yang-guoyong/groundwater-dynamics.git
.DESCRIPTION
  - Default: Plan B -> allow slides/slide-*.pdf to be committed.
    To use Plan A (slide PDFs excluded, smaller repo), comment out step 0.
  - WARNING: includes 'git push -f' and branch deletion. Irreversible.
.NOTES
  Run from project root:
    powershell -ExecutionPolicy Bypass -File .\git-push-refactor.ps1
#>

$ErrorActionPreference = 'Stop'

Write-Host "===== Pre-check =====" -ForegroundColor Cyan
$remote = git remote get-url origin
if ($remote -notmatch 'Yang-guoyong/groundwater-dynamics') {
  throw "remote is not the target repo, got: $remote"
}
$branch = git branch --show-current
if ($branch -ne 'main') { throw "current branch is not main, got: $branch" }
Write-Host "remote: $remote"
Write-Host "branch: $branch"
git --no-pager status --short | Select-Object -First 10

# ---------- 0. [Plan B] allow slides/slide-*.pdf to be committed ----------
Write-Host "`n===== 0. Plan B: allow slide PDFs to be committed =====" -ForegroundColor Cyan
$gi = "slides/.gitignore"
if (Test-Path $gi) {
  $c = Get-Content $gi -Raw
  if ($c -notmatch '(?m)^!slide-\*\.pdf\s*$') {
    $c = $c -replace '(?m)^(\s*)\*\.pdf\s*$', "`$1*.pdf`r`n`$1!slide-*.pdf"
    Set-Content -Path $gi -Value $c -Encoding utf8 -NoNewline
    Write-Host "  modified $gi : un-ignore slide-*.pdf"
  } else {
    Write-Host "  $gi already contains !slide-*.pdf, skip"
  }
  git check-ignore slides/slide-2-basic-concepts.pdf 2>$null
  if ($LASTEXITCODE -eq 0) { throw "slide PDF is still ignored, fix failed" }
  Write-Host "  verified: slide-*.pdf will be committed"
} else {
  Write-Host "  $gi not found, skip (slide PDFs committed by default)"
}

# ---------- 1. stage and commit ----------
Write-Host "`n===== 1. Stage and commit =====" -ForegroundColor Cyan
git add -A
$msg = "Refactor: restructure project; enable freeze everywhere; standardize lectures/labs/slides subproject config; root render only produces HTML, PDFs built by subprojects and published via resources"
git commit -m $msg
Write-Host "  committed: $(git rev-parse --short HEAD)"

# ---------- 2. force push main (overwrite remote) ----------
Write-Host "`n===== 2. Force push main (overwrites remote) =====" -ForegroundColor Yellow
git push -f origin main

# ---------- 3. delete backup branch backup-original (local + remote) ----------
Write-Host "`n===== 3. Delete backup branch backup-original =====" -ForegroundColor Yellow
git branch -D backup-original 2>$null
git push origin --delete backup-original 2>$null
Write-Host "  done (if reported absent, branch already gone)"

# ---------- 4. prune and show result ----------
Write-Host "`n===== 4. Prune tracking refs and list branches =====" -ForegroundColor Cyan
git fetch --prune
Write-Host "`nRemaining branches:"
git branch -a

Write-Host "`n===== All done =====" -ForegroundColor Green
Write-Host "To publish the new site to gh-pages run:  quarto publish gh-pages"

# compress-pdfs.ps1

# Compress ALL PDFs under the CURRENT directory (recursively) with Ghostscript.

# Pure ASCII so PowerShell 5 parses it regardless of system codepage.
#

# Run from project root:

#   powershell -ExecutionPolicy Bypass -File .\compress-pdfs.ps1

$ErrorActionPreference = 'Stop'

# ---------- 1. Locate gswin64c.exe ----------
$gs = $null
foreach ($p in @(
  "C:\Program Files\gs\gs9.26\bin\gswin64c.exe",
  "C:\Program Files\gs\gs9.50\bin\gswin64c.exe",
  "C:\Program Files\gs\gs9.55.0\bin\gswin64c.exe",
  "C:\Program Files\gs\gs10.00.0\bin\gswin64c.exe",
  "C:\Program Files\gs\gs10.02.1\bin\gswin64c.exe"
)) {
  if (Test-Path $p) { $gs = $p; break }
}
if (-not $gs) { $gs = (Get-Command gswin64c -ErrorAction SilentlyContinue).Source }
if (-not $gs) { throw "gswin64c.exe not found. Install Ghostscript or add its bin to PATH." }
Write-Host ("Ghostscript: {0}" -f $gs) -ForegroundColor Cyan
& $gs --version

# ---------- 2. Find all PDFs recursively from current dir ----------
$root = (Get-Location).Path.TrimEnd('\')
$minSizeMB = 0.5
$skipDirs = '\\_site\\|\\_freeze\\|\\\.quarto\\|\\\.git\\|\\site_libs\\'

$pdfs = Get-ChildItem -Recurse -File -Filter *.pdf | Where-Object {
  $_.Name -notlike '*.tmp' -and
  ($_.Length / 1MB) -ge $minSizeMB -and
  $_.FullName -notmatch $skipDirs
} | Sort-Object Length -Descending

Write-Host ("`nFound {0} PDF(s) >= {1} MB (build dirs excluded):" -f $pdfs.Count, $minSizeMB) -ForegroundColor Cyan
$pdfs | ForEach-Object {
  $rel = $_.FullName.Substring($root.Length + 1)
  "{0,8:N1} MB  {1}" -f ($_.Length / 1MB), $rel
}

if (-not $pdfs) { Write-Host "Nothing to do." -ForegroundColor Yellow; return }

# ---------- 3. Confirm ----------
Read-Host "`nPress Enter to compress all listed PDFs (originals overwritten; Ctrl+C to cancel)"

# ---------- 4. Compress each ----------
$totalBefore = 0L; $totalAfter = 0L; $ok = 0; $fail = 0
foreach ($pdf in $pdfs) {
  $before = $pdf.Length
  $tmp = "$($pdf.FullName).tmp"
  if (Test-Path $tmp) { Remove-Item $tmp -Force }

  $gsArgs = @(
    "-sDEVICE=pdfwrite",
    "-dPDFSETTINGS=/ebook",
    "-dCompatibilityLevel=1.4",
    "-dDownsampleColorImages=true",
    "-dColorImageResolution=150",
    "-dNOPAUSE",
    "-dQUIET",
    "-dBATCH",
    "-sOutputFile=$tmp",
    $pdf.FullName
  )
  & $gs @gsArgs

  if ($LASTEXITCODE -eq 0 -and (Test-Path $tmp) -and (Get-Item $tmp).Length -gt 100KB) {
    $after = (Get-Item $tmp).Length
    Move-Item -Force $tmp $pdf.FullName
    $totalBefore += $before; $totalAfter += $after; $ok++
    $rel = $pdf.FullName.Substring($root.Length + 1)
    Write-Host ("OK   {0}: {1:N1} -> {2:N1} MB  (saved {3:P0})" -f $rel, ($before/1MB), ($after/1MB), (1 - $after/$before)) -ForegroundColor Green
  } else {
    $fail++
    Write-Error ("FAIL {0} (exit={1})" -f $pdf.FullName, $LASTEXITCODE)
    Remove-Item $tmp -ErrorAction SilentlyContinue
  }
}

# ---------- 5. Summary ----------
Write-Host "`n===== Summary =====" -ForegroundColor Cyan
Write-Host ("Success: {0}   Failed: {1}" -f $ok, $fail)
if ($totalBefore -gt 0) {
  Write-Host ("TOTAL: {0:N1} MB -> {1:N1} MB  (saved {2:P0})" -f ($totalBefore/1MB), ($totalAfter/1MB), (1 - $totalAfter/$totalBefore)) -ForegroundColor Green
}
Write-Host "`nNext: git add -A ; git commit -m 'compress PDFs' ; quarto publish gh-pages --no-browser --no-prompt" -ForegroundColor Cyan

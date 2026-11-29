param([string]$pptx, [string]$outDir)
$ErrorActionPreference = "Stop"
if (Test-Path $outDir) { Remove-Item -Recurse -Force $outDir }
New-Item -ItemType Directory -Force $outDir | Out-Null
$outDir = (Resolve-Path $outDir).Path; $pptx = (Resolve-Path $pptx).Path   # PowerPoint는 절대 경로만
$app = New-Object -ComObject PowerPoint.Application
try {
  $pres = $app.Presentations.Open($pptx, $true, $false, $false)
  $i = 1
  foreach ($s in $pres.Slides) { $s.Export((Join-Path $outDir ("slide-{0:D2}.png" -f $i)), "PNG", 1600, 900); $i++ }
  $pres.Close()
  "exported $($i-1)"
} finally { $app.Quit() }

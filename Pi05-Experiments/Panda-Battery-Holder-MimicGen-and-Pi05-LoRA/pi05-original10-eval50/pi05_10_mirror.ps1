param([string]$RemoteRoot, [string]$Destination, [string]$Key, [string]$Server, [int]$Port)
$ErrorActionPreference = 'Stop'
$common = @('-o','BatchMode=yes','-o','ConnectTimeout=12','-o','IdentitiesOnly=yes','-i',$Key)
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
Set-Location -LiteralPath $Destination
foreach ($dir in @('episodes','videos')) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
while ($true) {
    $files = & ssh @common -p $Port $Server "cd $RemoteRoot && find . -maxdepth 2 -type f | grep -E '^./(history.jsonl|training.json|train_stats.json|results.json|episodes/[0-9]+.json)$'"
    if ($LASTEXITCODE -ne 0) { Start-Sleep -Seconds 30; continue }
    foreach ($rel in $files | Where-Object { $_ -ne './results.json' }) {
        if ($rel -ne './history.jsonl' -and (Test-Path -LiteralPath $rel)) { continue }
        & scp @common -P $Port "${Server}:$RemoteRoot/$rel" "$rel.partial"
        if ($LASTEXITCODE -eq 0) { Move-Item -Force -LiteralPath "$rel.partial" -Destination $rel }
    }
    if ($files -contains './results.json') {
        & scp @common -P $Port -r "${Server}:$RemoteRoot/videos" .
        if ($LASTEXITCODE -eq 0 -and @(Get-ChildItem episodes -Filter '*.json').Count -eq 50 -and @(Get-ChildItem videos -Filter '*.mp4').Count -eq 50) {
            & scp @common -P $Port "${Server}:$RemoteRoot/results.json" results.partial
            if ($LASTEXITCODE -eq 0) { Move-Item -Force -LiteralPath results.partial -Destination results.json; break }
        }
    }
    Start-Sleep -Seconds 45
}

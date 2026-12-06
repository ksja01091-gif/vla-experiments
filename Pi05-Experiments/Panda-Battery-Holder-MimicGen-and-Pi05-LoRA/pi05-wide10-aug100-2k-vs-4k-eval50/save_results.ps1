param([string]$HpcHost, [string]$Remote, [string]$Output,
      [ValidateSet('protocol','results')][string]$Stage = 'results')
$ErrorActionPreference = 'Stop'
$relative = 'Pi05-Experiments/Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-aug100-2k-vs-4k-eval50'
if ($Stage -eq 'results') {
    $sshOptions = @('-q','-T','-o','BatchMode=yes','-o','ConnectTimeout=15')
    while (!(Test-Path -LiteralPath "$Output/download_verified")) {
        & ssh @sshOptions $HpcHost "test -s $Remote/verified_summary.json"
        if ($LASTEXITCODE -ne 0) { Start-Sleep -Seconds 30; continue }
        $members = 'prepared.json training.json results.json paired50.csv verified_summary.json history.jsonl train_stats.json run.log episodes diagnostics videos adapter.pt pi05_10_policy.py pi05_10_eval.py failure_stages.py'
        $line = & ssh @sshOptions $HpcHost "cd $Remote && tar -hczf export.tar.gz $members && sha256sum export.tar.gz"
        if ($LASTEXITCODE -ne 0) { throw 'Remote archive failed' }
        $hash = ($line -split ' ')[0]
        if ($hash -notmatch '^[0-9a-f]{64}$') { throw 'Invalid checksum' }
        New-Item -Force -ItemType Directory $Output | Out-Null
        & scp -q -o BatchMode=yes "${HpcHost}:$Remote/export.tar.gz" "$Output/export.tar.gz"
        if ($LASTEXITCODE -ne 0 -or (Get-FileHash "$Output/export.tar.gz").Hash -ne $hash) { throw 'Archive transfer incomplete' }
        & tar -xzf "$Output/export.tar.gz" -C $Output
        if ($LASTEXITCODE -ne 0) { throw 'Extraction failed' }
        $result = Get-Content -Raw "$Output/verified_summary.json" | ConvertFrom-Json
        if ($result.n_eval -ne 50 -or @(Get-ChildItem "$Output/videos/*.mp4").Count -ne 50) { throw 'Incomplete evaluation' }
        Set-Content "$Output/download_verified" $hash
    }
}
foreach ($repo in @('molmoact-publish-personal','molmoact-publish-team')) {
    $dest = Join-Path $repo $relative
    New-Item -ItemType Directory -Force $dest | Out-Null
    foreach ($file in @('README.md','prepare_resume.py','run.sh','compare_steps.py','track.py','save_results.ps1')) {
        Copy-Item -Force -LiteralPath "$PSScriptRoot/$file" -Destination $dest
    }
    if ($Stage -eq 'results') {
        foreach ($file in @('prepared.json','training.json','results.json','paired50.csv','verified_summary.json','history.jsonl','train_stats.json','pi05_10_policy.py','pi05_10_eval.py','failure_stages.py')) {
            Copy-Item -Force -LiteralPath "$Output/$file" -Destination $dest
        }
        foreach ($dir in @('videos','episodes')) {
            $target = Join-Path $dest $dir
            New-Item -ItemType Directory -Force $target | Out-Null
            Get-ChildItem -File -LiteralPath "$Output/$dir" | ForEach-Object {Copy-Item -Force -LiteralPath $_.FullName -Destination $target}
        }
        $verified = Get-Content -Raw "$Output/verified_summary.json" | ConvertFrom-Json
        $lines = @('','## 동일한 50개 배치 평가 결과','','| 학습 업데이트 | 집기 | 들기 | 반대편에 놓기 |','|---|---:|---:|---:|')
        foreach ($k in @('step2000','step4000')) {
            $lines += "| $($k.Substring(4)) | $($verified.metrics.grasped.$k)/50 | $($verified.metrics.lifted.$k)/50 | $($verified.metrics.placed.$k)/50 |"
        }
        $lines += @('','[시드별 비교표](paired50.csv) · [외부·손목 영상 50개](videos/) · [집계 JSON](verified_summary.json)')
        Add-Content -Encoding utf8 -LiteralPath "$dest/README.md" -Value $lines
    }
    $branch = & git -C $repo branch --show-current
    if ($branch -notin @('main','feat/jungwon-molmoact7b-and-molmoact2')) { throw "Unexpected branch $branch" }
    & git -C $repo add -f -- $relative
    if ($LASTEXITCODE -ne 0) { throw 'Staging failed' }
    & git -C $repo diff --cached --quiet -- $relative
    if ($LASTEXITCODE -eq 1) {
        & git -C $repo commit --quiet -m "Panda battery holder: Pi0.5 LoRA 2k vs 4k on identical 100 augmentations ($Stage)" -- $relative
        if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
    } elseif ($LASTEXITCODE -ne 0) { throw 'Diff failed' }
    & git -C $repo push origin "HEAD:refs/heads/$branch"
    if ($LASTEXITCODE -ne 0) { throw "Push failed on $repo" }
    $rev = & git -C $repo rev-parse HEAD
    $line = & git -C $repo ls-remote --heads origin $branch
    if ($LASTEXITCODE -ne 0 -or ($line -split '\s+')[0] -ne $rev) { throw 'Remote verification failed' }
    Write-Output "Verified $repo $branch $rev ($Stage)"
}

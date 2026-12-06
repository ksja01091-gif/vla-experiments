param([string]$HpcHost, [string]$Remote, [string]$Output, [switch]$Extend32k, [switch]$Direct50k)
$ErrorActionPreference = "Stop"
$relative = "Pi05-Experiments/Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-aug100-4k-to-8k-to-16k-eval50"
$sshOpt = @("-q","-T","-o","BatchMode=yes","-o","ConnectTimeout=15")
$members = "continuation.json training.json results.json paired50.csv verified_summary.json history.jsonl train_stats.json episodes diagnostics videos adapter.pt pi05_10_policy.py pi05_10_eval.py failure_stages.py"
$targets = @(8000,16000)
if ($Extend32k) {
    $targets = @(32000)
    $relative = "Pi05-Experiments/Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-aug100-16k-to-32k-eval50"
}
if ($Direct50k) {
    $targets = @(50000)
    $relative = "Pi05-Experiments/Panda-Battery-Holder-MimicGen-and-Pi05-LoRA/pi05-wide10-aug100-50k-eval50"
}
foreach ($steps in $targets) {
    $name = "step$steps"
    $local = Join-Path $Output $name
    New-Item -Force -ItemType Directory $local | Out-Null
    if (!(Test-Path "$local/download_verified")) {
        do {
            & ssh @sshOpt $HpcHost "test -s $Remote/$name/verified_summary.json"
            $ready = $LASTEXITCODE -eq 0
            if (!$ready) {Start-Sleep -Seconds 45}
        } until ($ready)
        $line = & ssh @sshOpt $HpcHost "cd $Remote/$name && tar -hczf export.tar.gz $members && sha256sum export.tar.gz"
        if ($LASTEXITCODE -ne 0) {throw "Archive failed for $name"}
        $hash = ($line -split " ")[0]
        if ($hash -notmatch "^[0-9a-f]{64}$") {throw "Invalid archive checksum"}
        & scp -q -o BatchMode=yes "${HpcHost}:$Remote/$name/export.tar.gz" "$local/export.tar.gz"
        if ($LASTEXITCODE -ne 0 -or (Get-FileHash "$local/export.tar.gz").Hash -ne $hash) {throw "Transfer failed"}
        & tar -xzf "$local/export.tar.gz" -C $local
        if ($LASTEXITCODE -ne 0) {throw "Could not unpack"}
        $verified = Get-Content -Raw "$local/verified_summary.json" | ConvertFrom-Json
        if ($verified.paired_initial_poses -ne 50 -or @(Get-ChildItem "$local/videos/*.mp4").Count -ne 50) {throw "Inconsistent evaluation"}
        Set-Content "$local/download_verified" $hash
    }
    foreach ($repo in @("molmoact-publish-personal","molmoact-publish-team")) {
        $branch = (& git -C $repo branch --show-current)
        $expected = if ($repo.EndsWith("personal")) {"main"} else {"feat/jungwon-molmoact7b-and-molmoact2"}
        if ($branch -ne $expected) {throw "Unexpected branch $branch"}
        $dest = Join-Path $repo $relative
        $sub = Join-Path $dest $name
        New-Item -Force -ItemType Directory $sub | Out-Null
        foreach ($file in @("run.sh","ladder.py","track.py","publish.ps1")) {
            Copy-Item -Force -LiteralPath "$PSScriptRoot/$file" -Destination $dest
        }
        foreach ($file in ("continuation.json training.json results.json paired50.csv verified_summary.json history.jsonl train_stats.json pi05_10_policy.py pi05_10_eval.py failure_stages.py" -split " ")) {
            Copy-Item -Force -LiteralPath "$local/$file" -Destination $sub
        }
        foreach ($d in @("videos","episodes")) {
            New-Item -Force -ItemType Directory "$sub/$d" | Out-Null
            Get-ChildItem -File -LiteralPath "$local/$d" | ForEach-Object {Copy-Item -Force -LiteralPath $_.FullName -Destination "$sub/$d"}
        }
        $summary = Get-Content -Raw "$local/verified_summary.json" | ConvertFrom-Json
        $lines = @("# Panda battery holder pickup and placement across training checkpoints","","Pi0.5 LoRA rank 32, seed 777, batch 8. All checkpoints use the same 10 original and 100 augmented demonstrations. Training resumes the preceding model, optimizer and random number generators. Each evaluation uses the same 50 initial poses (seeds 0 through 49).","","| Cumulative updates | Grasp | Lift | Place on opposite table |","|---:|---:|---:|---:|")
        foreach ($prop in $summary.metrics.PSObject.Properties) {
            $m = $prop.Value
            $lines += "| $($prop.Name) | $($m.grasped)/50 ($($m.grasped*2)%) | $($m.lifted)/50 ($($m.lifted*2)%) | $($m.placed)/50 ($($m.placed*2)%) |"
        }
        foreach ($n in @(8000,16000,32000,50000)) {
            if (Test-Path "$dest/step$n/verified_summary.json") {
                $lines += @("","$n updates: [paired outcomes](step$n/paired50.csv), [50 videos](step$n/videos/), [summary](step$n/verified_summary.json).")
            }
        }
        if ($Extend32k) {
            $lines += @("","[8,000 and 16,000 update evaluation videos](../pi05-wide10-aug100-4k-to-8k-to-16k-eval50/)")
        }
        $lines += @("","[Team W&B experiment](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/holder-wide10-aug100-r32-8k16k-20261206)")
        if ($Direct50k) {
            $report = Get-Content -Raw -Encoding UTF8 "$dest/README.md"
            $pattern = '(?m)^\| 50,000 \|.*$'
            if ([regex]::Matches($report, $pattern).Count -ne 1) {throw "Expected one 50k results row"}
            $m = $summary.metrics.'50000'
            $row = "| 50,000 | $($m.grasped)/50 ($($m.grasped*2)%) | $($m.lifted)/50 ($($m.lifted*2)%) | $($m.placed)/50 ($($m.placed*2)%) | [시드별 결과](step50000/paired50.csv) · [영상 50개](step50000/videos/) · [검증 결과](step50000/verified_summary.json) |"
            Set-Content -NoNewline -Encoding UTF8 "$dest/README.md" ([regex]::Replace($report,$pattern,$row))
        } else {Set-Content -Encoding UTF8 "$dest/README.md" $lines}
        & git -C $repo add -f -- $relative
        if ($LASTEXITCODE -ne 0) {throw "Git add failed"}
        & git -C $repo diff --cached --quiet -- $relative
        if ($LASTEXITCODE -eq 1) {
            & git -C $repo commit -q -m "Evaluate Panda holder Pi0.5 LoRA at $steps updates on 50 matched poses" -- $relative
            if ($LASTEXITCODE -ne 0) {throw "Git commit failed"}
        } elseif ($LASTEXITCODE -ne 0) {throw "Git diff failed"}
        $branches = @($branch)
        if ($Direct50k -and $repo.EndsWith("team")) {$branches += "results/jungwon-robot-learning"}
        $refs = @($branches | ForEach-Object {"HEAD:refs/heads/$_"})
        & git -C $repo push --atomic origin @refs
        if ($LASTEXITCODE -ne 0) {throw "Push failed"}
        $sha = & git -C $repo rev-parse HEAD
        foreach ($ref in $branches) {
            $head = & git -C $repo ls-remote --heads origin "refs/heads/$ref"
            if ($LASTEXITCODE -ne 0 -or ($head -split "\s+")[0] -ne $sha) {throw "Remote HEAD inconsistent: $ref"}
        }
        Write-Output "VERIFIED $repo $branch $sha step=$steps"
        Set-Content "$local/$repo-pushed.txt" $sha
    }
}

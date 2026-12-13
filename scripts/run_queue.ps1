# Runs the CECS 551 DAD experiments one after another on the local GPU.
# For each run: train 20 epochs (auto-resumes from latest.pth), then score best_model.pth once on test.
# Edit $root (run folders), $repo (this repository) and $py (Python with the requirements) before use.
# Progress: D:\Anticipation\runs_v2\queue_status.log
param([int]$WaitPid = 0)
$ErrorActionPreference = 'Continue'
$root = 'D:\Anticipation\runs_v2'
$repo = 'D:\Anticipation\rare_colab_patch'
$py   = 'D:\Anticipation\Anticipation\RARE-ICIP2025\.venv\Scripts\python.exe'
$runs = @('baseline_s0', 'focal_s0', 'selfattn_s0', 'focal_selfattn_s0', 'no_rank_s0',
          'no_backbone_s0', 'no_neck_s0', 'baseline_s1')
$env:PYTHONUNBUFFERED = '1'

function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Add-Content "$root\queue_status.log" -Encoding utf8 }
function DoneEpochs($dir) {
    $f = "$dir\epoch_log.txt"
    if (-not (Test-Path $f)) { return 0 }
    $ep = @{}
    Get-Content $f | Select-Object -Skip 1 | ForEach-Object {
        $c = $_ -split '\s+'
        if ($c.Count -ge 13 -and $c[11] -ne 'nan') { $ep[$c[0]] = 1 }
    }
    return $ep.Count
}

Log "queue started (pid $PID); runs: $($runs -join ', ')"
if ($WaitPid -gt 0) {
    Log "waiting for running training pid $WaitPid"
    while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep 60 }
    Log "pid $WaitPid exited"
}

foreach ($run in $runs) {
    $dir = "$root\$run"
    $cfg = "$dir\config.yaml"
    $tries = 0
    while ((DoneEpochs $dir) -lt 20) {
        if ($tries -ge 3) { Log "$run SKIPPED: still $(DoneEpochs $dir)/20 epochs after $tries attempts; moving on"; break }
        $tries++
        Log "$run train attempt $tries (epochs done: $(DoneEpochs $dir))"
        $stamp = Get-Date -Format 'MMdd_HHmmss'
        $p = Start-Process -FilePath $py -ArgumentList '-u', 'main_taa.py', $cfg -WorkingDirectory $repo `
            -RedirectStandardOutput "$dir\train_stdout_$stamp.log" -RedirectStandardError "$dir\train_stderr_$stamp.log" `
            -WindowStyle Hidden -PassThru
        $p.Id | Set-Content "$dir\train.pid"
        $p.WaitForExit()
        Log "$run train process exited (code $($p.ExitCode)); epochs done: $(DoneEpochs $dir)"
    }
    if (((DoneEpochs $dir) -ge 20) -and -not (Test-Path "$dir\test_best.json")) {
        Log "$run evaluating best_model.pth on test (466 clips)"
        $p = Start-Process -FilePath $py -ArgumentList '-u', 'eval_ckpt.py', '--config', $cfg, '--ckpt', "$dir\checkpoints\best_model.pth",
            '--split', 'testing', '--out', "$dir\test_best" -WorkingDirectory $repo `
            -RedirectStandardOutput "$dir\eval_stdout.log" -RedirectStandardError "$dir\eval_stderr.log" -WindowStyle Hidden -PassThru
        $p.WaitForExit()
        if (Test-Path "$dir\test_best.json") {
            $r = Get-Content "$dir\test_best.json" -Raw | ConvertFrom-Json
            Log ("$run TEST: epoch {0}  AP {1:N4}  mTTA {2:N3}s  TTA@R80 {3:N3}s" -f $r.epoch, $r.ap, $r.mtta, $r.tta_r80)
        } else {
            Log "$run test evaluation FAILED (see eval_stderr.log); continuing with next run"
        }
    }
}
Log 'all training done; speed benchmark (baseline_s0, selfattn_s0)'
foreach ($run in @('baseline_s0', 'selfattn_s0')) {
    $dir = "$root\$run"
    if (Test-Path "$dir\checkpoints\best_model.pth") {
        $p = Start-Process -FilePath $py -ArgumentList '-u', 'taa/_taa_tools/bench_speed.py', '--config', "$dir\config.yaml",
            '--ckpt', "$dir\checkpoints\best_model.pth", '--clips', '3', '--out', "$dir\speed_RTX5070.json" `
            -WorkingDirectory $repo -RedirectStandardOutput "$dir\speed_stdout.log" -RedirectStandardError "$dir\speed_stderr.log" `
            -WindowStyle Hidden -PassThru
        $p.WaitForExit()
        Log "$run speed benchmark exit $($p.ExitCode)"
    }
}
$p = Start-Process -FilePath $py -ArgumentList '-u', "$root\summarize.py" -WorkingDirectory $repo `
    -RedirectStandardOutput "$root\summarize_stdout.log" -RedirectStandardError "$root\summarize_stderr.log" -WindowStyle Hidden -PassThru
$p.WaitForExit()
Log "summary written to $root\RESULTS.md (exit $($p.ExitCode))"
Log 'queue finished'

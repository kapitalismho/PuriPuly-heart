param(
    [ValidateSet('left', 'right')][string]$Hand = 'left',
    [switch]$Rehearse,
    [switch]$TextOnly
)

$ErrorActionPreference = 'Stop'
$Hand = $Hand.ToLowerInvariant()
$side = if ($Hand -eq 'left') { '왼쪽' } else { '오른쪽' }
$place = "$side 관자놀이 조금 앞"
$intro = "개발 시험 안내입니다. ${side} 손을 ${place}에 두세요. 얼굴이나 헤드셋에는 닿지 않게 하세요. 검지 트리거와 손잡이 그립을 모두 떼세요."
$steps = [ordered]@{
    ordered_release = '버튼 순서입니다. 각 동작 사이에 일 초씩 쉬세요. 먼저 트리거만 누르세요. <break time="1s"/> 그대로 그립도 누르세요. <break time="1s"/> 트리거만 떼세요. <break time="1s"/> 이제 그립도 떼세요. <break time="2s"/>'
    brush = '그 자리에서 두 버튼을 동시에 톡 눌렀다 바로 떼세요. 세 번 해 보세요. 매번 둘 다 완전히 떼세요. <break time="5s"/>'
    exit_cancel = "먼저 듣고 따라 하세요. ${place}에서 두 버튼을 함께 일 초 누르고, 누른 채로 손을 허리까지 내렸다가 같은 자리로 돌아오세요. 돌아온 뒤에만 둘 다 떼세요. 지금 하세요. <break time=`"8s`"/>"
    rearmed_release = '그 자리에서 새로 두 버튼을 함께 일 초 누른 뒤 모두 떼세요. <break time="4s"/>'
    held_entry = "이제 손을 허리로 내리세요. 허리에서 두 버튼을 먼저 누르고, 계속 누른 채 ${place}으로 올리세요. 거기서 잠시 멈췄다가 둘 다 떼세요. <break time=`"5s`"/>"
    hold_limit = "마지막입니다. ${place}에서 두 버튼을 함께 누르고 일곱 초 이상 기다렸다가, 둘 다 완전히 떼세요. 지금 하세요. <break time=`"9s`"/>"
}

function Get-Course([string[]]$Ids, [string]$Lead = $intro) {
    $body = foreach ($id in $Ids) { $steps[$id] }
    '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="ko-KR">' + $Lead + '<break time="2s"/>' + ($body -join ' ') + '</speak>'
}

function Write-Line([string]$Line) {
    $log.WriteLine($Line)
    Write-Host $Line
}

function Open-Voice {
    Add-Type -AssemblyName System.Speech
    $script:voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $voice.SelectVoice('Microsoft Heami Desktop')
}

function Close-Voice {
    $script:firstCourse = $null
    if ($null -ne $voice) {
        try { $voice.SpeakAsyncCancelAll() } finally { $voice.Dispose(); $script:voice = $null }
    }
}

function Start-Course([switch]$Retry) {
    $ids = @($steps.Keys | Where-Object { -not $observed.Contains($_) -or ($_ -eq 'exit_cancel' -and -not $observed.Contains('rearmed_release')) })
    if (-not $ids.Count) { return }
    $tag = if ($Retry) { 'guide_retry' } else { 'guide_course' }
    Write-Line "$tag epoch=$epoch steps=$($ids -join ',')"
    if ($TextOnly) { return }
    $lead = if ($Retry) { "아직 확인되지 않은 동작만 다시 해 볼게요. 두 버튼을 놓고 손을 ${place}에 두세요." } else { $intro }
    if ($ids -contains 'rearmed_release' -and $observed.Contains('exit_cancel')) {
        $lead += ' 취소 뒤 다시 누르기는 이어서 확인하므로 손을 내렸다 돌아오는 동작부터 다시 합니다.'
    }
    try {
        if ($null -eq $voice) {
            Open-Voice
            $voice.SetOutputToDefaultAudioDevice()
        }
        $prompt = $voice.SpeakSsmlAsync((Get-Course $ids $lead))
        if (-not $Retry) { $script:firstCourse = $prompt }
    } catch {
        Close-Voice
        Write-Line 'guide_audio_unavailable: 음성 안내를 시작할 수 없습니다. 위의 글로 진행하세요.'
    }
}

$probe = Join-Path $env:TEMP 'puripuly-passive-input-probe\debug\puripuly-passive-input-probe.exe'
$stem = Join-Path $env:TEMP ('puripuly-input-guide-' + [guid]::NewGuid().ToString('N'))
$log = [IO.StreamWriter]::new("$stem.log", $false, [Text.UTF8Encoding]::new($true))
$log.AutoFlush = $true
$voice = $null
$consoleEncoding = [Console]::OutputEncoding
$code = 1
try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    Write-Line "guide_log=$stem.log"
    Write-Line '시험 전 직접 확인: 푸리풀리 자막과 사진 번역은 끄고, 스팀 브이알의 브이알챗 안에서 대시보드를 닫으세요.'
    Write-Line '안내는 개발 시험용이며 마이크 준비음이 아닙니다. 기본 윈도우 재생 장치가 헤드셋이 아니면 아래 글을 이용하세요. 마이크나 재생 경로는 바꾸지 않습니다.'
    Write-Line $intro
    foreach ($step in $steps.Values) { Write-Line ($step -replace ' *<break[^>]+/> *', ' ').Trim() }
    Write-Line '놓친 동작이 있어도 다음 안내를 따르세요. 자막과 사진 번역이 꺼져 있었는지, 같은 버튼에 브이알챗도 반응했는지는 시험자가 따로 기록하세요.'

    if ($Rehearse) {
        $wav = "$stem.wav"
        try {
            Open-Voice
            $voice.SetOutputToWaveFile($wav)
            $voice.SpeakSsml((Get-Course $steps.Keys))
            $voice.SetOutputToNull()
            $bytes = (Get-Item -LiteralPath $wav).Length
            if ($bytes -le 44) { throw 'No rehearsal audio payload.' }
            Write-Line "rehearsal=wave_synthesized voice=$($voice.Voice.Name) bytes=$bytes playback=false probe_started=false"
        } finally {
            Close-Voice
            if ([IO.File]::Exists($wav)) { [IO.File]::Delete($wav) }
        }
        $code = 0
    } else {
        if (-not [IO.File]::Exists($probe)) { throw "Build the standalone input probe first: $probe" }
        $observed = [Collections.Generic.HashSet[string]]::new()
        $terminal = $false
        Write-Line "guide_waiting hand=$Hand startup_seconds=600 exercise_seconds=240 text_only=$($TextOnly.IsPresent)"
        & { $ErrorActionPreference = 'Continue'; & $probe --batch $Hand 2>&1 } | ForEach-Object {
            $line = [string]$_
            Write-Line $line
            if ($_ -is [Management.Automation.ErrorRecord] -or $terminal) { return }
            if ($line -cmatch '^case_observed=(\w+)(?: |$)' -and $steps.Contains($Matches[1])) {
                [void]$observed.Add($Matches[1])
            } elseif ($line -cmatch '^batch_ready epoch=(\d+)(?: |$)') {
                Close-Voice
                $retryAtRemainingMs = $null
                $epoch = $Matches[1]
                $count = @(Get-Process -Name PuriPulyHeartOverlay -ErrorAction SilentlyContinue).Count
                Write-Line "overlay_snapshot epoch=$epoch PuriPulyHeartOverlay.exe_count=$count"
                Start-Course
            } elseif ($line -cmatch '^batch_guide_check epoch=(\d+) remaining_ms=(\d+)$') {
                if ($Matches[1] -cne $epoch -or $null -eq $firstCourse -or -not $firstCourse.IsCompleted) { return }
                $remainingMs = [long]$Matches[2]
                if ($remainingMs -lt 20000) {
                    $firstCourse = $null
                } elseif ($null -eq $retryAtRemainingMs) {
                    $retryAtRemainingMs = $remainingMs - 2000
                } elseif ($remainingMs -le $retryAtRemainingMs) {
                    $firstCourse = $null
                    Start-Course -Retry
                }
            } elseif ($line -cmatch '^batch_interrupted(?: |$)') {
                Close-Voice
            } elseif ($line -cmatch '^status=BATCH_(?:COMPLETE|INCOMPLETE|UNAVAILABLE)(?: |$)') {
                $terminal = $true
                Close-Voice
            }
        }
        $code = $LASTEXITCODE
        Write-Line "probe_exit=$code"
    }
} finally {
    try { Close-Voice } finally { $log.Dispose(); [Console]::OutputEncoding = $consoleEncoding }
}
exit $code

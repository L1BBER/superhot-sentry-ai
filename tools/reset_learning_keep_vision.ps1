$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Runtime = Join-Path $ProjectRoot "runtime"

if (-not (Test-Path $Runtime)) {
    Write-Host "Не знайдено папку runtime: $Runtime" -ForegroundColor Red
    exit 1
}

Write-Host "Закрийте бота перед скиданням навчання." -ForegroundColor Yellow
$answer = Read-Host "Створити резервну копію та скинути помилкове RL/outcome-навчання? [y/N]"
if ($answer -notmatch '^(y|yes|т|так)$') {
    Write-Host "Скасовано. Жоден файл не змінено."
    exit 0
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backup = Join-Path $Runtime ("backup_learning_pre_v5.3.0_" + $stamp)
New-Item -ItemType Directory -Path $backup -Force | Out-Null

# Зберігаємо зоровий LIVE/DEBRIS-класифікатор, демонстрації та ручні corrections.
# Скидаємо лише стан, який міг навчитися на хибних death/level-complete подіях.
$targets = @(
    "full_agent_q.json",
    "full_combat_agent_q_v2.json",
    "experience_replay.jsonl",
    "episode_summaries.jsonl",
    "learning_state.json",
    "contextual_attack_state.json",
    "curriculum_state.json",
    "audio_event_memory.json",
    "causal_memory.json",
    "agent_revision.json",
    "partial_episode_checkpoint.json",
    "policy_registry"
)

$moved = 0
foreach ($name in $targets) {
    $source = Join-Path $Runtime $name
    if (Test-Path $source) {
        Move-Item -Path $source -Destination $backup -Force
        Write-Host "Резервна копія: $name"
        $moved++
    }
}

# Порожні журнали створюються відразу, решту стану бот відновить сам при запуску.
# attempt_clock.json не видаляється: таймер незалежний від навчальної ревізії.
New-Item -ItemType File -Path (Join-Path $Runtime "experience_replay.jsonl") -Force | Out-Null
New-Item -ItemType File -Path (Join-Path $Runtime "episode_summaries.jsonl") -Force | Out-Null

Write-Host ""
Write-Host "Готово. Переміщено об'єктів: $moved" -ForegroundColor Green
Write-Host "Резервна копія: $backup"
Write-Host "Зорову модель, demonstrations і corrections не видалено."
Read-Host "Натисніть Enter, щоб закрити"

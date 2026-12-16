@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "mode=--preset realtime-pt"
if /I "%~1"=="neural" set "mode=--mod mods/ReSTIR-PT-Neural.rxmod"
if /I "%~1"=="cyndl" set "mode=--preset cyndl"
echo RayXel Live - %mode%
if /I "%~1"=="cyndl" (
    echo CyNDL - Z = Stabilite temporelle ON/OFF dans Debruitage
    echo Menu CyNDL - Samples par point / Points par image / Rebonds / Reseau
    echo F figer ou reprendre / X reinitialiser / CyNDL pour les essais a duree fixe
    echo CyNDL - 8 diffus / 9 speculaire / 1 image complete
) else (
    echo Modules de transport - N CyNRC / G CyNPG / V CyNVC / C CyNCC / B CyBSSRDF
    echo CyNKP rapide - M
)
echo Scenes - Page haut / Page bas    Cadrage initial - Debut
echo Image - Resolution de rendu - 640 a 2048 en carre / HD / Full HD / QHD / 4K UHD
echo Rotation (clic gauche)    Zoom (molette)    Pause (Espace)
echo Brut / traite (Tab)    Deplacer la separation (clic droit)
echo Limite a 30 images/s (F9)    Temps de rendu (ms) et FPS (F11)
"build\win64-clang-release\rayxel_sandbox.exe" --live %mode% --width 640 --height 640 --no-validation
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%

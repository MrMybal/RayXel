@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo RayXel Studios
echo Scenes - Page haut / Page bas     Cadrage initial - Debut
echo Image - Profondeur de champ - Mise au point
echo Presets - Temps reel / Progressif / Qualite / CyNDL
"build\win64-clang-release\rayxel_sandbox.exe" --scene jade --preset balanced --width 960 --height 540 --no-validation
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%

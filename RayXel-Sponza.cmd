@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "scenes\intel\sponza.rxs" (
    echo Preparez Sponza et Colorful Curtains. Voir scenes\README.md
    popd
    pause
    exit /b 1
)
if not exist "build\win64-clang-release\rayxel_sandbox.exe" (
    echo Compilez RayXel avec .\scripts\build.ps1 dans PowerShell.
    popd
    pause
    exit /b 1
)
set "lod="
if /i "%~1"=="--stream-lod" set "lod=--stream-lod"
echo Sponza - Colorful Curtains - soleil seul - ReSTIR PT
echo Fleches pour se deplacer, Maj pour accelerer. Debut pour recadrer.
echo Page bas pour la variante sans rideaux. Tab pour comparer brut et traite.
echo F9 pour la limite a 30 FPS. F11 pour les compteurs. Espace pour la pause.
"build\win64-clang-release\rayxel_sandbox.exe" --live --scene sponza --mod "mods\ReSTIR-PT-Fidele.rxmod" --width 1280 --height 720 --no-validation %lod%
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%

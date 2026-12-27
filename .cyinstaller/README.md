# Local Windows x64 release

Use the Visual Studio x64 toolchain, Python 3.11+ and the [CyInstaller CLI and UI](https://github.com/MrMybal/CyInstaller/tree/6026757a0f239acae66dffa23233177b0d38a8c7) from the same build. Set `CYINSTALLER_SOURCE` to that checkout, `CYINSTALL_CLI` to its built `cyinstall.exe`, and `VC_CRT_X64` to the Visual Studio redistributable directory ending in `x64\Microsoft.VC143.CRT`.

Update the project version, version header, bilingual manual and changelog together. Keep the application ID, portable data paths and channel stable. From the repository root in PowerShell, run the following after building the manual.

```powershell
.\scripts\build.ps1 -Preset win64-distribution -Test
python scripts/package_release.py --cyinstall "$env:CYINSTALL_CLI" --cyinstaller-source "$env:CYINSTALLER_SOURCE" --crt "$env:VC_CRT_X64"
```

For each subsequent release, also pass `--previous` followed by the last published `update.json`. Use a fresh output directory. The default is `dist/v<version>`. Test the offline installer and extracted portable application before uploading all the generated files together to the corresponding GitHub release. The GitHub trust mode verifies package hashes against the metadata from the public repository. Keep both payload ZIPs, the engine and manifests alongside the user downloads.

# RayXel manual sources

Edit the English pages in `manual/en`, then update `manual/fr` with matching IDs, anchors and media. Increment the English `revision` and set `sourceRevision` on its translation. Shared images and notices live in `assets`.

Use Node.js 22 and [CyDoc v0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0). Run the following in PowerShell from the repository root. Clone and build the tool once. The `internal` folder is local to this checkout.

```powershell
Set-Location .CyDocBuild
git clone --branch v0.2.0 --depth 1 https://github.com/MrMybal/CyDoc.git internal/cydoc-0.2.0
Push-Location internal/cydoc-0.2.0
npm ci
npm run build
Pop-Location
```

Run these commands from `.CyDocBuild` after each edit.

```powershell
node internal/cydoc-0.2.0/tools/cli.mjs build cydoc.config.json
node internal/cydoc-0.2.0/tools/cli.mjs check cydoc.config.json
```

Open `../Documentation/Documentation.html` locally. Check both languages, navigation, images and search. Commit the sources and the generated `Documentation` folder together. Rebuild the viewer to refresh its adjacent manual.

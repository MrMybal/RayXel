# GitHub Actions setup

The workflow builds CyNPG beside the external CyNNL checkout pinned in
`workflows/ci.yml`. CyNNL is neither copied into this repository nor modified.

## Access to a private CyNNL repository

GitHub's automatic `GITHUB_TOKEN` can read only the current repository. When
CyNNL is private, configure the CyNPG repository secret `CYNNL_READ_TOKEN`:

1. Create a fine-grained personal access token with access to `MrMybal/CyNNL`
   and **Contents: read-only**.
2. In CyNPG, open **Settings → Secrets and variables → Actions → New repository
   secret** and save it under the name `CYNNL_READ_TOKEN`.
3. Run **Actions → CyNPG CI → Run workflow**, or rerun the affected jobs.

Enter the token directly in GitHub's secret form. Do not put its value in source
files, command arguments, logs or chat. The dependency checkout uses that secret
when present and otherwise falls back to the automatic token for public access.
Credentials are not persisted in the CyNNL checkout.

See the official [checkout instructions for private repositories](https://github.com/actions/checkout#checkout-multiple-repos-private).

## Jobs

- **CyDoc 0.2.0:** installs the vendored package, checks the English/French manual
  and verifies that the generated `Documentation/` tree is current.
- **CPU headless:** builds and runs CTest on Windows and Ubuntu without Vulkan.
- **Lavapipe:** builds the Vulkan backend and runs numerical parity and the small
  scene on software Vulkan. The large hardware scene is skipped on CPU devices.

Fork pull requests do not receive repository secrets. A private dependency needs
an authorized workflow run with access to the configured read token.

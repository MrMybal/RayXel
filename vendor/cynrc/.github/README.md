# GitHub Actions

The workflow builds and tests the CPU targets on Windows and Ubuntu in Release (`cpu-release`) and Debug (`cpu-debug`), plus an AddressSanitizer/UndefinedBehaviorSanitizer job (`cpu-asan`) on Ubuntu. It also compiles the Vulkan/Slang targets on Ubuntu and runs both the CPU tests and the Vulkan tests on Mesa lavapipe (`CYNRC_VK_DEVICE=llvmpipe`). Lavapipe is a software rasterizer: it checks correctness, not performance, and exercises the fallback backends rather than cooperative matrix/vector paths, which still need a local run on a compatible GPU.

## Private CyNNL dependency

The workflow checks out the sibling `${github.repository_owner}/CyNNL` repository. A repository-scoped `GITHUB_TOKEN` cannot read a different private repository.

For a private CyNNL repository, create a fine-grained GitHub token restricted to that repository with **Contents: read-only**, then add it to CyNRC as an Actions repository secret named **`CYNNL_READ_TOKEN`** under **Settings → Secrets and variables → Actions**. The workflow uses this secret only for the dependency checkout, without persisting its credentials. If CyNNL is public, the default token is sufficient.

Once the secret is configured, rerun the workflow or use **Actions → CyNRC CI → Run workflow** on `main`. Fork pull requests do not receive repository secrets; they cannot build a private dependency through this workflow without a separate trusted build.

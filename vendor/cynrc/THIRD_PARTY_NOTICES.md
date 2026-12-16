# Third-party components

CyNRC uses the MIT license in [LICENSE](LICENSE). Dependencies retain their own terms. This source snapshot does not bundle CyNNL, Vulkan driver binaries or the Slang compiler. Build-time downloads retain their upstream notices.

| Component / source | License text | Use / scope |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | [MIT](licenses/CyNNL-MIT.txt) | Required CPU core and optional GPU runtime |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](licenses/doctest-MIT.txt) | Tests only |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](licenses/volk-MIT.txt) | Optional Vulkan loader |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [Repository notice](licenses/Vulkan-Headers-NOTICE.md), [Apache-2.0](licenses/Apache-2.0.txt), [MIT](licenses/Vulkan-Headers-MIT.txt) | Optional GPU headers; preserve per-file terms |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](licenses/Slang-LICENSE.txt) | Build-time shader compiler; its package also contains third-party notices |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](licenses/CyDoc-MIT.txt) | Offline manual, reader and generation tools |
| [marked](https://github.com/markedjs/marked) | [MIT](licenses/marked-MIT.txt) | Manual generation |
| [Prism](https://github.com/PrismJS/prism) | [MIT](licenses/Prism-MIT.txt) | Build-time highlighting |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](licenses/esbuild-MIT.txt) | Manual bundling and platform-specific build tool |

The documentation generator is supplied as its original `cydoc-0.2.0.tgz` archive under `.CyDocBuild/vendor/`, with its license and packaged guides. Its npm dependencies are pinned by `.CyDocBuild/package-lock.json`. The generated reader's applicable notices are copied into `Documentation/DocData/notices/` by the host documentation build wrapper.

When redistributing a compiled application, include the full notices for the dependencies actually included in that application and preserve notices shipped by the selected CyNNL/Slang distributions. This table is an index, not a substitute for their license texts.

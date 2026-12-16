# Third-party code

Everything CyNRC builds or includes from outside its own sources is here, with its licence, so that
configuring never downloads anything (`FETCHCONTENT_FULLY_DISCONNECTED=ON` works).

| Directory | Project | Version | Licence | Used by |
|---|---|---|---|---|
| `doctest/` | [doctest](https://github.com/doctest/doctest) (`doctest.h`) | 2.4.11 | MIT (`LICENSE.txt`, `licenses/doctest-MIT.txt`) | tests only |

CyNRC's other dependencies come through CyNNL 0.4 (Vulkan-Headers 1.4.350 and volk 1.4.350 in
`CyNNL/third_party`). A `doctest::doctest` target defined before CyNRC is configured (by the parent
project or by CyNNL) is used instead of this copy; `CYNRC_DOCTEST_DIR` points to another copy.

// SPDX-License-Identifier: MIT
// CyNM's compute programs, listed once: read by src/vk/CMakeLists.txt (slangc at build time) and by
// shader_source.cpp (spirvPrograms()). One line per program, exactly this shape:
//   CYNM_PROGRAM(name, "source in shaders/", "entry point", "stage", "profile", "capabilities", "defines")
// <name>.spv is the file a host loads (cynm::SpirvLibrary::loadDirectory); names start with cynm_ so
// they never collide with CyNNL's programs in a shared directory. Import directories: shaders/public
// (CyNM) and CyNNL's shaders/public.
CYNM_PROGRAM(cynm_material_decode, "material.slang", "mainDecodeRaw", "compute", "spirv_1_6", "", "")
CYNM_PROGRAM(cynm_material_count, "material.slang", "mainChunkCount", "compute", "spirv_1_6", "", "")

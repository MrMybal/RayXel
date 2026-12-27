---
id: api
title: Embed RayXel
description: Create a scene with the C interface and release its GPU resources.
section: RayXel
order: 6
revision: 2
---

## Create a session {#create}

Include `include/rayxel/c_api.h` and link the CMake target `RayXel::Core` in your source build. The standard build produces a static library. Keep the runtime libraries and assets together. Check the returned `RxStatus` after every call that reports a status.

1. Call `rxCreateContext`, then `rxCreateScene`. For a first image use `rxScenePopulateCornellBox`. For a scene of your own, call `rxContextSetSceneBounds` with its box in metres before the neural modes: by default they only cover a room of 3 m.
2. Set the camera with `rxSceneSetCamera`. For depth of field, call `rxSceneSetDof` afterwards. Aperture radius and focus distance use metres.
3. Create a session with `rxCreateSession`. Keep the session alive across steps so progressive or temporal state can accumulate.
4. Supply `RxRenderSettings` to `rxSessionRenderStep`. For the CyNDL path use `rxSessionRenderCyNdlStep` with its own parameters.

## Save and release {#release}

After a successful step call `rxSessionSaveExr` with a writable path. For a quick preview use `rxSessionSavePpm`. On success or error, release the handles that were created in reverse order with `rxDestroySession`, `rxDestroyScene` and `rxDestroyContext`.

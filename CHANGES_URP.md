# URP / Meta Quest port

Based on zCubed3/GPU-Grass (commit 131d572), MIT License, Copyright (c) 2023 zCubed3.
These changes were made for a Unity 6 URP project on Meta Quest. Each change is marked `[QuestSurvival URP port]` in the code.

1. **`GrassRenderer.cs`: encoder without a Camera.** URP never runs `CameraEvent` command buffers, so the
   orthographic encode camera is replaced by explicit matrices (`BuildEncodeMatrices`). The encode command buffer
   runs with `Graphics.ExecuteCommandBuffer` (`ExecuteEncode`) every frame, before placement. This works in the
   Built-in RP too.
2. **`GrassRenderer.cs`: reversed-Z detection.** The placer's `UNITY_REVERSED_Z` keyword was only enabled on
   Direct3D11. It now uses `SystemInfo.usesReversedZBuffer`, so heights are correct on Vulkan (Quest/Android) and Metal.
3. **`URP/GrassPatchURP.shader`** (`Survival/Grass/PatchURP`): a URP version of `GrassPatch.shader`. It has
   per-vertex lighting (main light + SH ambient), fog, wind, obstacle bending, distance fade, and single-pass
   instanced / multiview stereo. Assign it as the configuration's patch material shader under URP.
   `GrassPatch.shader` uses `ForwardBase` passes, which URP doesn't draw; it is kept for the Built-in RP.

Add the encoder and obstacle shaders (`zCubed/Grass/Encoders/Default`, `zCubed/Grass/Obstacles/Default`) and the URP
patch shader to **Graphics → Always Included Shaders**, because they're only referenced from code.

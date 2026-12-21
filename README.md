# Tasks

- [ ] Current optimalization loop optimize for getting missile point to target this has issue that missile dont tries to loft for far targets
- [ ] add to all header files

  ```c
  #pragma once
  ```

- [ ] **Low** Test optimization
  - [ ] while we run RayTraceRowFunc we run one task where we sort BBox of object by distance we add new field dist array and order array where we store idx of Object

    ```c
    Object *objects;
    float *dist;
    int *order;
    int numObjects;
    ```

  and on next frame we test intersection of BBoxes from closest to farthest

- [X] when running on local model option for the main model to delegate to small Qwen2.5 Coder

- [ ] Check if we can add something like **defer**

  ```c
  defer {
    someFunc()
  }
  ```

- [ ] Align all allocations to 64 (malloc, calloc)
  - [ ] test if this improve preformance
  - [ ] try to align only hot staff
    - [ ] compare with current / align all / smart align 

- [ ] Clouds look bad need to improved also reflections for clouds would be nice

- [ ] Add lib for drawing 2d graphics for example for plotting frame time graphs

- [ ] Map loading files
  - [X] Fix / Design the file format for saving the model
  - [X] LoadObj reads the face map size field after the triangles, SaveObj, the editor and the Go writer all match the format
  - [ ] LoadObj add FileSizeEmissionMap to expectedSize so a file with a face map is not rejected as corrupt
  - [ ] LoadObj read the six grids into frontFaceEmission ... bottomFaceEmission and set hasEmission
  - [ ] Object_Init skip CalculateFaceEmissions when the file already carried a face map
  - [ ] LoadObj reject SizeOfTexture that is not EMISSION_RESOLUTION before filling the fixed 16x16 grid
  - [ ] loadObj.h FaceMap still declares float3_no_pad and LoadFaceMap has no body, fix the type and drop or implement the function
  - [ ] emission_face_maps mcp tool writes a standalone .face file, add a mode that appends into the model bin
  - [X] Object struct needs new field PathObjectType this can be used for saving scene and loading scene the object loading method needs to be updated to save the path to the struct of loaded object if object is created my merging multiple object on scene saving we need to create the file for that object
  - [X] More primitives like toroid, cone, pyramid ...
  - [ ] Optimize loading by building multiple bvh at same time not one by one
  - [ ] generate synthetic maps and camera movements (saved in the map file) so we can capture frames for upscaling model

- [ ] Add back images to repo

- [ ] **Important** add MipMaps for textures and add bilinear samplings
  - [ ] min map resolution (original, medium, low) probably use box blur 3x3 kernel for this
  - [ ] mipMaps are generated on object leading
  - [ ] test different implementations for max performance

- [ ] implement heat haze
  - [ ] integrate it with object so when objects moves the heat haze

- [ ] improve missiles/planes guidance
  - [X] add support for missiles flight model and improve flight modeling even more
  - [ ] try to train reinforcement learning model for this
- [ ] Collect images for upscaler
  - [ ] Train torch model for upscaler
  - [ ] Try to extract images directly from war thunder rendering pipeline
  - [ ] Integrate up scaling model
  ```
  # Rendering pipeline with upscaler

  | Stage | T0   | T1           | T2           | T3           |
  |-------|------|--------------|--------------|--------------|
  | CPU   | Img1 | Img2         | Img3         | Img4         |
  | GPU   | -    | Upscale Img1 | Upscale Img2 | Upscale Img3 |
  | Show  | -    | -            | Show Img1    | Show Img2    |

  - CPU: prepare frame N+1 (input, scene update, submit)
  - GPU: upscale frame N (needs history + motion vectors + disocclusion mask tagged with frame N)
  - Show: present frame N-1 (already finished upscaling)
  - Latency: 2 frames from CPU to screen
  - Throughput: max(CPU, GPU, Show), not the sum
  ```

- [ ] Crate open cl rendering kernels for alternative API for rendering and Hybrid approach
  - [ ] Plan: [todo/opencl-raster-hybrid-plan.md](todo/opencl-raster-hybrid-plan.md) — full design, pitfalls, phases
  - [ ] Phase 1 — GPU raster API core (geometry + depth + material color), offscreen-parity vs ray tracer
  - [ ] Phase 2 — textures + material table + base lighting match
  - [ ] Phase 3 — (caller-owned) integration: toggle, near/far split, compositing
  - [ ] Phase 4 — extras (normal maps, specular, culling, tile binning, GPU AO/skybox, async overlap)
  - [ ] Phase 5 — Integrate with main.c
    - [ ] Option A: make it as option as alternative rendering API
    - [ ] Option B: **real / fake frames** — CPU ray tracer renders the "real" frame every N, GPU raster the "fake" ones in between, ML model pushes each fake frame toward the real one
      - [ ] fake frames must match geometry exactly (they already do) — the model may only fix shading
      - [ ] close the analytic gap first so the residual is small: emissive indirect, scene reflections
      - [ ] train offline on `real - fake`, feed the G-buffer not just color
      - [ ] budget `(15.8 + N*6.0)/(N+1)` ms — this buys quality, not speed
      - notes: [todo/opencl-raster-hybrid-plan.md](todo/opencl-raster-hybrid-plan.md#11-option-b--real--fake-frames)

- [ ] Add debug build that enables to check the output of each buffer
- [X] Add to agent prompt specific part that model should focus mainly on c part not open cl
- [X] Add to agent prompt specific part of trying to inject ```restrict``` so compiler can be more aggressive and also add focus on alignment of strict for minimal cache misses
- [X] **high** Ambient Occlusion -> **Note**: it works but it is kinda slow and it does not add a lot
  - [X] [Ambient Occlusion tutorial video](https://www.youtube.com/watch?v=XAIfyLpxkfk)
    - [X] Write test of each implementation
    - [X] implement blur pass
    - [X] implement to main render pipeline
    - [X] Implement resolution param now it is too slow for use
      - [X] finetune after this change
    - [ ] Test if open cl is fast enough even when using read backs

- [ ] **high** Overlap AO with the GPU cloud pass instead of running it inside RayTraceScene
  - [ ] Do not just delete the poolWait in RayTraceScene: the pool ring is sized WIDTH (1080) and 720 ray + 720 AO rows overflow it, silently dropping rows.
  - [ ] AO row r samples G-buffer rows r-48..r+48, so every ray row must be finished (FIFO only orders starts, not completions).
  - [ ] Dispatch AO right after RayTraceScene and poolWait only before it is read in main.c, hiding ~4.5-7.6 ms of AO behind the OpenCL cloud pass.

- [ ] **High** Render atmosphere
  - [ ] [Atmosphere rendering](https://www.youtube.com/watch?v=DxfEbulyFcY)

- [x] **High** Light even when behind of geometry (***NOTE***: implement it can be cheaply added)

- [ ] **low** two pass render to remove horizontal artifacts
  - [ ] Benchmark again current implementation
- [ ] **high** Models are too shiny

- [ ] Radar Screen UI
  - [X] test idea
  - [ ] implement
    - [ ] trick where we can use radar ui as mask so renderer will render less pixels
    - [ ] implement so object can show on radar screen we can cheaply reuse the renderer buffer

- [ ] **low** Support for transparent materials

- [ ] Better worker split maybe instead of horizontal lines use vertical (problem is that this will force cpu to jump in image not just one long scan maybe we can change layout)

- [ ] **high** integrated FSR1 to renderer
  - [ ] **low** test other algorithms like FSR2 ...
  - [ ] **low** try to implement own fsr2 like alogo
    - [ ] **low** create motion vectors
    - [ ] **low** train model in pytorch and create open cl / c lib for loading and using cnn kernels / networks
      - [X] generator support for upscaling blocks: `machineLearning/generateKernel.py pixelshuffle 14 14 1 2`
            (torch.nn.PixelShuffle equivalent, valid x1/x2/x3/x4, checked against the PyTorch oracle by
            `llmOpt/ml_bench.py --suite upscale`)

- [ ] **high** test if we can improve guidance
  - [ ] test lowering the dt for simulation when close to target
  - [ ] test switching to genetic algorithm when close to target so we simulate some generation with random mutation and on next generation we cross mutate the top candidates

- [ ] **high** Add audio
  - [X] lib ![link](https://github.com/RandyGaul/cute_headers/blob/master/cute_sound.h)
  - [X] test volumetric sound first with small demo
    - [ ] implement to real code
      - [ ] Add sound to code base for planes missiles ...
    - [X] implement 3d sound

- [ ] **Not Sure** clouds rendering on gpu
  - [ ] maybe we can pre bake for each voxel the sun reflection distance (trough how many voxels does the ray need to travel to sun)
    - [ ] we can also try to store for example 6 float for each voxel that will define the distance trough claud in each direction and we will interpolate
      - for better quality maybe more

        ```c
        typedef enum {
            DIR_POS_X, DIR_NEG_X,
            DIR_POS_Y, DIR_NEG_Y,
            DIR_POS_Z, DIR_NEG_Z,
            DIR_PXPY, DIR_PXNY, DIR_NXPY, DIR_NXNY,  // xy diagonals
            DIR_PYPZ, DIR_PYNZ, DIR_NYPZ, DIR_NYNZ,  // yz diagonals
            DIR_PXPZ, DIR_PXNZ, DIR_NXPZ, DIR_NXNZ,  // xz diagonals
            DIR_PPP, DIR_PPN, DIR_PNP, DIR_PNN,      // corners
            DIR_NPP, DIR_NPN, DIR_NNP, DIR_NNN,
            DIR_COUNT // 26
        } VoxelDirection;

        struct ClaudVoxel {
            int distToClosestSurfaceOutside;
            int distToClosestSurfaceInside;
            int distToSun;
            int dist[DIR_COUNT]; // flat, static, GPU-serializable
        };
        ```

  - [ ] optimized sky box rendering with SDF

- [ ] test idea of pre pas gpu bbox itersection
  - [ ] we uplod objects bbox and object index and trace rays against them we store per pixel object index if no hit we can set it to -1 then in cpu side we first check the stored index if not hit in bvh we continue normaly
  - [ ] GPU - per pixel bBox check -> store hit object index -> CPU - BVH travers for this object -> if no hit continue with normal traverse

- [ ] Wire frame rendering

- [ ] Create Optimizes versions of this functions
  - [ ] RayCast
    - [ ] **low** opportunity just 0.11% of run time
  - [ ] SampleEmission
    - [ ] **medium/high** opportunity just 1.46% of run time
  - [ ] SampleFace
    - [ ] **notSure** inlined function need to experiment
  - [ ] SampleSkybox
    - [ ] **medium** opportunity just 1.16% of run time
  - [ ] IntersectBVH
    - [ ] **high/max** opportunity just 17.77% of run time
  - [ ] IntersectBVH_Shadow
    - [ ] **medium/high** opportunity just 1.92% of run time
  - [ ] hdrToLDR
    - [ ] **low/median** opportunity just 0.52% of run time
  - [ ] CalculateUvCoordinates
    - [ ] **medium** opportunity just 1.03% of run time
- [X] better instruction like if you make some rendering changes compare performance if performance drop by 10% it is bad and should not be added or should be done better ....

- [ ] train model against moving target
- [ ] disable trust control

- [X] merge the new fixed flight model to main
  - [X] train the model
  - [ ] fix the visualizer
- [ ] Plane editor
  - [ ] export
  - [ ] import to c
  - [ ] implement c wing simulation
- [X] implement the simplified simulation in 2d then move to c
  - [X] move python code to c
  - [ ] train model
    - [ ] train model to go to some to next waypoint but loss will be calculated based on pre calculated curve
  - [ ] integrate the model
  - [ ] add the more advanced version of simulation to main
  - [ ] fix plane sim it feels wrong
- [X] render directly wia open gl not c => open gl => glWin (mfb_update_gpu presents the CL buffer through a GL PBO, no read back)

- [ ] textures as post proces step on gpu we need to add uv mapping we shoulde use per triangle texture (normal, albedo ...)
  - [ ] input
    - [ ] 2d screen buffers (G-buffer)
      - [ ] Albedo map (HDR above 1 = lit) <- rendered scene color
      - [ ] World space normal map
      - [X] UV map <- done calculated on cpu
      - [ ] Texture ID map
      - [ ] Depth map

    - [ ] light
      - [ ] sun direction
      - [ ] light intensity

    - [ ] texture atlas
      - [ ] Blend Factor
      - [ ] Albedo <- source texture (blend wit base color)
      - [ ] Normal map
      - [ ] Roughness
      - [ ] Metallic

- [ ] GPU rendering (keep it simple — port current CPU pipeline (**later**)
  - [X] clouds
  - [X] god rays

- [ ] Plane controls
  - [ ] Use something like this but we will simplified it
    - [ ] Example : ![c_heder](codeSnippits/examplePlaneStruct.h)
    - [ ] Flight model should be physics-based only — derived values like turn rate should not be hardcoded constants
    - [ ] Control by providing a target nose vector (like War Thunder)
      - [ ] Add damping to controls to avoid oscillations

- [ ] Radar / heat seeker simulation for missiles
  - [ ] Simulate radar scanning by sampling object ID buffer over a small cone area and computing RCS on hits
    - [ ] Non-Doppler radar: average terrain clutter hits with target hits to simulate ground return noise
    - [ ] Doppler radar: filter out stationary objects (terrain), track only moving targets (missiles, planes); requires relative velocity per object

- [ ] Missile guidance and control

- [X] render scene in HDR to avoid permanent HDR to LDR to HDR steps

- [X] new import / export format to support textures
  - [X] add new high quality models
  - [X] test if models are loaded successfully
    - [NotImplemented] use normals for ray tracer handle coloring on gpu

- [X] Create optimized version of rayAABB_inv
  - [NotImplemented] use optimized version processing 8 BoundingBoxes in same time
    - [X] We used rayAABB_inv_x2_soa

- [X] Implement optimized version of RayBoxIntersectV4

- [X] create python llm optimization routine
  - [X] second objective for the ML layer kernels: `llmOpt/scripts/gengin-opt.sh ml`
        (see [llmOpt/README.md](llmOpt/README.md#launch))

- [X] Server integration for multiplayer

- [X] Add screen space reflection

- [X] Test if using multiple rows per ray trace task improves performance (e.g. 8 rows per task)
  - Tested: it is better to use one task per row when there is a lot of work (**more work == fewer rows per task**, **less work == more rows per task**)
    - ![results](results.md)

- [X] sync all object
  - [X] why movement si so jerky (jumping around)
- [X] Server Synchronization
  - [X] crete simple project that will test diffrent methods
    - [X] TCP server
    - [X] we can simplify it we crete n planes on each client for while there are not used they are invisible and when user connect one of the planes will be given to user synchronization will work like this

        ```
        on innit => get free plane
        on update => send users plane state and receive new state we can add velocity to each plane so the state will be interpolated between updates
        on close => set planes as free and invisible
        ```

  - [X] integrate it to main.c

- [X] 1. create generic server (async) client (async) and then use lib that is client and server side for model loading updating etc ...
  - [X] reqest designe

    ```c
    #typedef struct {
        uint32 Size
        int Id
        type Type // POST => no repliy, GET => repley
        uint8 data
    } Reqest;
    ```

- [X] God Rays
- [X] Emission
  - [X] crete emission map for each object
    ![img](./render.png)
- [X] Shadows same as reflection
- [X] Clouds
- [X] Bloom
  - [X] Too slow

- [X] Replace screen space refection by raytraced onece
  - [X] use lower resolution and blur row apply it to frame buffer
    - [X] apply direct reflection [red][green][blue][roughness]
      - [X] we blur based on 4th channel

- [X] Clean Up the root dir 

- [X] Configure everywhere where I use open router not to use fp4 / int4 models

  ```json
  {
    "model": "anthropic/claude-3.5-sonnet",
    "messages": [
      { "role": "user", "content": "Hello!" }
      ],
    "provider": {
      "quantizations": ["fp8", "fp16", "bf16", "fp32"]
    }
  }
  ```

- [X] add MCP tool so llm opt know which pr were made

- [X] Add the Sponza palace to scene to test rendering more
  - [X] convert to bin file
  - [X] add to scene
    - [X] fix material issues
    - [X] fix core dump for this object (it works now but not sure if it is correct reason why)

- [X] create same logic for session credit limit for deep seek api
  - [X] on each request we can get the stats of how much did the request cost add to session sum (the proxy computes each response's cost from the DeepSeek price table; `GET /route` shows `spentUsd`/`remainingUsd`)
    - [X] add tool / waring to model when close to limit for the session for deep seek sessions (proxy injects warnings at 80%/95% of the cap and stops with HTTP 402 at it; launch with `--budget 15` / `GENGIN_ROUTE_BUDGET_USD`)
    - [X] don't lunch llmOpt session in peek hours wait for off peek hours [deep seek pricing](https://api-docs.deepseek.com/quick_start/pricing/) (`gengin-opt.sh` prints the window; `--wait-offpeak` / `GENGIN_OFFPEAK_WAIT=1` waits — supervised sessions too (pending commits are held until off-peak); `python3 llmOpt/deepseek_pricing.py status`)
    - [X] create some simple server that  can run on vm where all request will be logged and their metric like cost input amount output cached amount ... (SQLite `llmOpt/state/requests.db`, written by the proxy on every request — the direct DeepSeek leg included)
      - [X] visually it should look similar to open router /logs panel so top part graph where you can select different visualization per session cost per day cost per day requests catch hit amount ... and below should be table with individual request entries [date, model, sessionId, input, output, cost, ... ] (`http://127.0.0.1:8787/logs`; raw data at `/logs/data`; CSV/JSON export at `/logs/export`)

- [X] reflection have missing emission

- [X] add roles for llmOpt PRs
  - [X] do not merge PRs of different types
    - [X] categories
      - [X] render changes that do not change frame hashes but improve performance go together => Labels: Render Improvements
      - [X] render changes that changes visuals minimally but provide uplift => Labels: Render Improvements [Visual change / Performance]
      - [X] render changes that improve visual with no cost or extremely limited costs ( should include side by side before and after, this needs to be added as side goal, code changes should be minimal and when added the style should be same as rest of the code base **Important**) => Labels: Render Improvements Visual [No/Minimal Cost]
      - [X] flight controller changes that improve performance => Labels: Flight Controller
      - [X] missile controller changes that improve performance => Labels: Missile Controller
      - [X] general improvement that are based mainly on the README.md or bug fixes or ease of use utilities/functions **extremely low priority** changes should be really minimal so like adding few new functions to reduce the testing and review overhead **Important** must follow same style and ideally not change underlined structures if not needed this changes should not make performance losing changes => Labels: General Improvements
  - [X] session should look if there are badly merge / compacted PRs and untangle them to their categories ( check if there is ability in GitHub to add to PRs tags / labels to make it more clean what category it is)
    - [X] labels available [Flight Controller, Missile Controller, General Improvements, Render Improvements, Render Improvements [Visual change / Performance], Render Improvements Visual [No/Minimal Cost]]
  - [X] the PRs / Merged pr should at begging provide detailed table of chances and always provide table of performance change compared to stating point
  - [X] **Low priority** when there is some PR that is still open but the changes made it not able to merge session can look into it and update it to be able to merge it again
  - [X] If there is some PR open with out Label / Tag add them
  - [X] compaction should be available only when there is 4 or more per category / label

- [X] pr: should continue hardware info that was used for this pr if the pr is not from my Desktop agenct can set us self as goal to verify the claim on my Desktop if if pr claims can't be reproduce on local desktop pr should be ( not sure what approach is best to close it or add comenetar or some note that this was not able to reproduce locally)

- [X] Fix: agents in llmOpt are giving up to early not implementing general staff of other categories they just give up

- [x] Build some really basic minimalistic model editor
  - [x] "Tab" toggles "Editor Mode" on/off
    - [x] click object to select it, use existing model id buffer for highlight (OpenCL: per pixel, if id == selected id, tint color buffer at that pixel)
      - [X] Crete post processing effect to highlight selected object
    - [x] "1" Move Mode (default), "2" Rotate Mode, "3" Scale Mode
    - [x] same keys in every mode, only the meaning changes
      - [x] "Arrow Left/Right" = X, "Arrow Up/Down" = Z, "Right Shift/Right Ctrl" = Y
      - [x] Move: translate, Rotate: rotate around axis, Scale: scale along axis
    - [x] WASD stays camera movement, no overlap with object controls
    - [x] Add debug text to show mode, position, rotation, and scale of the selected model
    - [x] add snap mode
  - [x] Crete test and different version to find best method for compute heavy methods

- [X] Add support for open ai API in llmOpt

- [X] fix objects jittering (network - server code) idea : have bigger position rotation scale buffers so it is not line interpolation but more complex functions

- [X] add to prompt that the general improvement prs should not be merged if they are change different systems ( soft lock )

- [X] maybe splitting emission map is kinda stupid we can reuse same logic for uv maping as is used for textures normals ...
  - [X] Note: Doesnt make sense

- [X] ( Done probably ? ) New task when running locally -> test pr if the results can be reproduce locally if not close pr with comment when possible add comment with info

- [X] add more tasks if some PR can't be merged correct it

## Current Render

![img](./screnshots/img.png)

- [ ] Airofoil and flaps simulation
  - ![example_c_implementation](planeSurfacesExample.c)

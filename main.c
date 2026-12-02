#include "util/glWin/glWin.h"
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#include "object/format.h"
#include "object/object.h"
#include "object/scene.h"
#include "render/render.h"
#include "render/cpu/font.h"
#include "render/cpu/ray.h"
#include "render/cpu/ssr.h"
#include "render/color/color.h"
#include "load/loadObj.h"
#include "math/vector3.h"
#include "skybox/skybox.h"
#include "util/threadPool.h"
#include "util/bench.h"
#include "keyboard/keyboard.h"
#include "render/gpu/kernels/cloadrendering/cload.h"
#include "client/gameClient.h"
#include "simulation/cSim/import.h"
#include "simulation/cSim/simulate.h"
#include "ui/editor/editor.h"

#define WNOW(ts) clock_gettime(CLOCK_MONOTONIC, &(ts))
#define WDIFF(a, b) ((double)((b).tv_sec - (a).tv_sec) + (double)((b).tv_nsec - (a).tv_nsec) * 1e-9)

#define ACCUMULATE_STATS 1024

// update render object to sim object and move camera to follow the plane
void SimObjToRenderObj(Plane *simPlane, Object *renderObj, Camera *camera, Input *input, struct mfb_window *window) {
	float3 forward;
	updatePlane(simPlane, 1.0f / 60.0f, &forward);
	printf("Sim plane position: (%.2f, %.2f, %.2f), speed: %.2f m/s\n", simPlane->position.x, simPlane->position.y, simPlane->position.z, simPlane->currentSpeed);

	renderObj->position = simPlane->position;
	renderObj->rotation = planeGetEulerAngles(simPlane);
	Object_UpdateWorldBounds(renderObj);

	// Chase camera: behind and above the plane, looking ahead of the nose
	float3 planeFwd = Float3_Normalize(simPlane->forward);
	float3 planeUp = planeGetUpVector(simPlane);
	float3 camTarget = Float3_Add(simPlane->position, Float3_Scale(planeFwd, 50.0f));
	float3 camOffset = Float3_Add(Float3_Scale(planeFwd, -25.0f), Float3_Scale(planeUp, 5.0f));
	camera->position = Float3_Add(simPlane->position, camOffset);
	camera->forward = Float3_Normalize(Float3_Sub(camTarget, camera->position));

	Input_Poll(input, window);
	float AileronPct = planeGetAileronPct(simPlane);
	float elevatorPct = planeGetElevatorPct(simPlane);
	float rudderPct = planeGetRudderPct(simPlane);
	float flapPct = planeGetFlapPct(simPlane);

	if (input->keys[KB_KEY_S])
		planeSetElevatorPct(simPlane, fminf(100.0f, elevatorPct + 10.0f));
	else if (input->keys[KB_KEY_W])
		planeSetElevatorPct(simPlane, fmaxf(0.0f, elevatorPct - 10.0f));
	else
		planeSetElevatorPct(simPlane, 50.0f);

	if (input->keys[KB_KEY_A])
		planeSetAileronPct(simPlane, fmaxf(0.0f, AileronPct - 10.0f));
	else if (input->keys[KB_KEY_D])
		planeSetAileronPct(simPlane, fminf(100.0f, AileronPct + 10.0f));
	else
		planeSetAileronPct(simPlane, 50.0f);

	if (input->keys[KB_KEY_Q])
		planeSetRudderPct(simPlane, fminf(100.0f, rudderPct + 2.0f));
	else if (input->keys[KB_KEY_E])
		planeSetRudderPct(simPlane, fmaxf(0.0f, rudderPct - 2.0f));
	else
		planeSetRudderPct(simPlane, 50.0f);
}

// Keep plane in front of camera, facing the same direction, offset slightly below view center
static void placePlaneInFrontOfCamera(Object *plane, const Camera *camera) {
	float3 fwd = Float3_Normalize(camera->forward);
	plane->position = Float3_Add(
		Float3_Add(camera->position, Float3_Scale(fwd, 10.0f)),
		Float3_Scale(Float3_Normalize(camera->up), -2.5f));
	plane->rotation = (float3){0.0f, atan2f(fwd.x, fwd.z) + (float)(M_PI * 1.5), 0.0f};
	Object_UpdateWorldBounds(plane);
}

int main() {
	srand((uint32)getpid());

	Input input;
	Camera camera;
	initCamera(&camera, WIDTH, HEIGHT, 90.0f, (float3){5.0f, 5.0f, -15.0f}, (float3){0.0f, -0.15f, 1.0f}, (float3){0.0f, 80.0f, -60.0f});

	MaterialLib matLib;
	MaterialLib_Init(&matLib, 256);

	ObjectList scene;
	ObjectList_Init(&scene, 1);

	Client c = {.host = "127.0.0.1", .port = 8081};

	idRegister objectRegistry;
	idRegister_Init(&objectRegistry, 1);

	RequestData request;
	RequestData_Init(&request, 1);

	Scene_BuildShowcase(&scene, &matLib);

	uint32 f16SceneIndex = (uint32)scene.count;
	Object *plane = ObjectList_Add(&scene);
	uint32 f16Id = generateId(MODEL_F16);
	LoadObj("assets/models/f16.bin", plane, &matLib);
	idRegister_Add(&objectRegistry, f16Id, f16SceneIndex);
	plane->position = (float3){0.0f, 10.0f, 20.0f};
	plane->rotation = (float3){0.0f, 0.0f, 0.0f};
	plane->scale = (float3){0.75f, 0.75f, 0.75f};
	CreateObjectBVH(plane, &plane->bvh);
	Object_UpdateWorldBounds(plane);

	uint32 palaceSceneIndex = (uint32)scene.count;
	Object *palace = ObjectList_Add(&scene);
	LoadObj("assets/models/palace2.bin", palace, &matLib);
	palace->position = (float3){-15.0f, 0.0f, 15.0f};
	palace->rotation = (float3){0.0f, 40.0f, 0.0f};
	palace->scale = (float3){1.0f, 1.0f, 1.0f};
	CreateObjectBVH(palace, &palace->bvh);
	Object_UpdateWorldBounds(palace);

	Plane simPlane;
	loadPlaneBin(&simPlane, "./simulation/simModels/F-16C.bin",
				 (float3){0.0f, 0.0f, 1.0f},	 // forward direction
				 (float3){0.0f, 1000.0f, 20.0f}, // position (x, altitude, z)
				 220.0f, 0.5f);					 // speed m/s, throttle 0-1

	addFromRegistry(&request, &objectRegistry, &scene, f16Id);
#ifndef BENCH_MODE
	postObjects(&c, &request);
	RequestData_Reset(&request);
#endif

	struct mfb_window *window = mfb_open_ex("my display", WIDTH, HEIGHT, WF_RESIZABLE);
	if (!window) {
		fprintf(stderr, "Failed to create window\n");
		ObjectList_Destroy(&scene);
		destroyCamera(&camera);
		return 1;
	}
	mfb_set_target_fps(0);

	struct Alphabet alphabet;
	LoadAlphabet(&alphabet, "assets/chars");

	editorUi editor;
	createEditorUi(&scene, &editor, &camera, &input, &alphabet);

	Skybox skybox;
	LoadSkybox(&skybox, "skybox");

	// two workers per core hide the row kernel's memory latency, capped at the old 32
	int workerCount = 2 * (int)sysconf(_SC_NPROCESSORS_ONLN);
	if (workerCount > 32) workerCount = 32;
	if (workerCount < 1) workerCount = 1;

	// queue must hold one task per row OR per column — column dispatch uses screenWidth
	// tasks (WIDTH >= HEIGHT), so size the pool to WIDTH to avoid ring-buffer overflow
	ThreadPool *threadPool = poolCreate(workerCount, WIDTH);
	RayTraceTaskQueue rayTaskQueue;
	SSRTask *ssrTasks = malloc(sizeof(SSRTask) * ((HEIGHT + 3) / 4));

	printf("Demo scene loaded. Total Tris: %d\n", ObjectList_CountTriangles(&scene));

	Volume cloudVol;
	LoadVolume(&cloudVol, "assets/models/cloud.bin",
			   (float3){0.0f, 70.0f, 80.0f, 0.0f},
			   (float3){0.0f, 0.0f, 0.0f, 0.0f},
			   (float3){180.0f, 18.0f, 180.0f, 0.0f},
			   VOLUME_CLOUD);

	CloudRenderer cloudRenderer;
	CL_Context *clWindowCtx = mfb_get_cl_context(window);
	int useGpuPresent = clWindowCtx != NULL;
#ifdef BENCH_MODE
	useGpuPresent = 0; // frame hashes read camera.framebufferLdr
#endif
	CloudRenderer_Init(&cloudRenderer, WIDTH, HEIGHT,
					   "render/gpu/kernels/cloadrendering/render.cl", clWindowCtx);
	UploadVolumeToGpu(&cloudVol, &cloudRenderer.ctx);
	int frame = 0;
	int shadowResolution = 4;
	double frameTimes[4] = {0};
	double accumRenderTime = 0.0;
	double accumSetupTime = 0.0;
	double accumShadowTime = 0.0;
	double accumSSRTime = 0.0;
	double accumCompositeTime = 0.0;
	double accumConvertTime = 0.0;
	double accumSyncTime = 0.0;
	double accumPresentTime = 0.0;
	int accumFrames = 0;

	struct timespec wSyncStart, wA, wB;
	WNOW(wSyncStart);

	struct timespec lastEditorTime;
	WNOW(lastEditorTime);

	Bench bench;
	benchInit(&bench);

	while (1) {
		// Update prev postion rotation scale for motion vectors
		ComputePrevPostionRotationScale(&scene);
		ComputePrevCameraPos(&camera);

#ifndef BENCH_MODE
		// get current scene state from server
		getObjects(&c, &scene, &matLib, &objectRegistry);
#endif

		benchFrameStart(&bench);
		WNOW(wA);
		accumSyncTime += WDIFF(wSyncStart, wA);

		frame++;
		WNOW(wA); // setup timer covers clear + input + RenderSetup
		clearBuffers(&camera);
		const float2 jitterPattern[4] = {
			{1.5f, 1.5f}, {-1.5f, 1.5f}, {-1.5f, -1.5f}, {1.5f, -1.5f}};
		camera.jitter = jitterPattern[frame & 3];
		// unsigned: the shift overflows signed int from frame 1 on
		camera.seed = (int)(((unsigned)frame * 35527u << 16) | 11369u);

		Input_Poll(&input, window);
		if (input.keysDown[KB_KEY_ESCAPE]) break;

		struct timespec editorNow;
		WNOW(editorNow);
		float dt = (float)WDIFF(lastEditorTime, editorNow);
		lastEditorTime = editorNow;
		if (dt > 0.25f) dt = 0.25f; // clamp hitches so nothing teleports

		unsigned winWidth = mfb_get_window_width(window);
		unsigned winHeight = mfb_get_window_height(window);
		int mouseX = winWidth > 0 ? (int)((long long)input.mouseX * WIDTH / (int)winWidth) : input.mouseX;
		int mouseY = winHeight > 0 ? (int)((long long)input.mouseY * HEIGHT / (int)winHeight) : input.mouseY;

		if (editor.editorActive && input.mouseDown[MOUSE_LEFT]) {
			selectObject(&editor, mouseX, mouseY);
		}
		if (input.keys[KB_KEY_W]) CameraMoveForward(&camera, 0.2f);
		if (input.keys[KB_KEY_S]) CameraMoveForward(&camera, -0.2f);
		if (input.keys[KB_KEY_A]) CameraMoveRight(&camera, -0.2f);
		if (input.keys[KB_KEY_D]) CameraMoveRight(&camera, 0.2f);
		if (input.keys[KB_KEY_Q]) CameraMoveUp(&camera, 0.2f);
		if (input.keys[KB_KEY_E]) CameraMoveUp(&camera, -0.2f);
		if (input.mouse[MOUSE_LEFT]) CameraRotate(&camera, input.mouseDY * 0.005f, -input.mouseDX * 0.005f);

		// ObjectList_Add may have reallocated the scene array (setup adds + server sync); re-fetch by index
		plane = &scene.objects[f16SceneIndex];
		placePlaneInFrontOfCamera(plane, &camera);

		// SimObjToRenderObj(&simPlane, plane, &camera, &input, window);

		// post current scene
		addAllFromRegistry(&request, &objectRegistry, &scene);
#ifndef BENCH_MODE
		postObjects(&c, &request);
		RequestData_Reset(&request);
#endif

		RenderSetup(scene.objects, scene.count, &camera);
		WNOW(wB);
		double setupTime = WDIFF(wA, wB);
		accumSetupTime += setupTime;

		WNOW(wA);

		RayTraceScene(scene.objects, scene.count, &camera, &matLib, &rayTaskQueue, threadPool, &skybox);

		// RASTERIZE
		// for (int i = 0; i < OBJECT_COUNT; i++) {
		// 	RenderObject(&objects[i], &camera, &matLib);
		// }
		WNOW(wB);
		double frameRenderTime = setupTime + WDIFF(wA, wB);
		frameTimes[frame & 3] = frameRenderTime;
		accumRenderTime += frameRenderTime;

		WNOW(wA);
		// ShadowPostProcess(objects, OBJECT_COUNT, &camera, shadowResolution, 64);
		// DitherPostProcess(&camera, frame);
		// DitherOrderedPostProcess(&camera, frame);
		WNOW(wB);
		accumShadowTime += WDIFF(wA, wB);

#ifndef BENCH_MODE
		// CPU post passes run before the composite upload so their pixels land in the GPU frame
		if (editor.editorActive) {
			applyHighlightEdge(&editor, threadPool, mouseX, mouseY);
		}
		editorStep(&editor, window, dt, 20, 40, 320, 220);

		char text[64];
		double avgFrameTime = (frameTimes[0] + frameTimes[1] + frameTimes[2] + frameTimes[3]) * 0.25;
		snprintf(text, sizeof(text), "FPS: %.1f", avgFrameTime > 0.0 ? 1.0 / avgFrameTime : 0.0);
		RenderTextHdr(camera.framebufferHdr, WIDTH, HEIGHT, &alphabet, text, 20, 20, 1.0f, (float3){1.0f, 0.5f, 0.2f, 0.0f});
#endif

		WNOW(wA);
		// SSRPostProcess(&camera, threadPool, ssrTasks, 4);
		CloudRenderer_Render(&cloudRenderer, &cloudVol, &camera, (CloudParams){
																	 .baseColor = {1.0f, 1.0f, 1.0f, 0.0f},
																	 .extinctionScale = {10.5f, 11.0f, 12.5f, 0.0f}, // blue scatters more (Mie tinge)
																	 .shadowExtinction = {0.025f, 0.030f, 0.040f, 0.0f},
																	 .scatterG = 0.1f,
																	 .shadowDist = 1.0f,
																	 .ambientLight = {0.55f, 0.65f, 0.90f, 0.0f}, // sky-blue fill on shadow side
																	 .godRays = 1,
																	 .godRayColor = {1.0f, 0.95f, 0.8f, 0.0f},
																	 .godRayIntensity = 0.6f,
																	 .godRayDecay = 0.95f,
																	 .blurRadius = 5,
																 });
		WNOW(wB);
		accumSSRTime += WDIFF(wA, wB);

		WNOW(wA);
		CloudRenderer_Composite(&cloudRenderer, &camera, useGpuPresent);
		int gpuFrame = useGpuPresent ? CloudRenderer_Tonemap(&cloudRenderer, &camera) : 0;
		WNOW(wB);
		accumCompositeTime += WDIFF(wA, wB);

		WNOW(wA);
		if (!gpuFrame) {
			ConvertToLdrMp(camera.framebufferHdr, camera.framebufferLdr, WIDTH, HEIGHT, threadPool);
		}
		WNOW(wB);
		accumConvertTime += WDIFF(wA, wB);

		benchCaptureFrame(&bench, camera.framebufferLdr, WIDTH, HEIGHT);

		WNOW(wA);
		// Ambient occlusion debug output: convert 0..1 float AO to grayscale ARGB
		// for (int i = 0; i < WIDTH * HEIGHT; i++) {
		// 	float ao = camera.ambientOcclusionBuffer[i];
		// 	uint32_t v = (uint32_t)(ao * 255.0f);
		// 	camera.framebufferLdr[i] = 0xFF000000u | (v << 16) | (v << 8) | v;
		// }
		// if (mfb_update(window, camera.framebufferLdr) != STATE_OK) break;

		mfb_update_state presentState = gpuFrame
			? mfb_update_gpu(window, &cloudRenderer.ldrBuf)
			: mfb_update(window, camera.framebufferLdr);
		if (presentState != STATE_OK) break;
		WNOW(wB);
		accumPresentTime += WDIFF(wA, wB);

		accumFrames++;

		if ((frame % ACCUMULATE_STATS) == 0) {
			double avgRender = accumRenderTime / accumFrames * 1000.0;
			double avgSetup = accumSetupTime / accumFrames * 1000.0;
			double avgRasterize = avgRender - avgSetup;
			double avgShadow = accumShadowTime / accumFrames * 1000.0;
			double avgSSR = accumSSRTime / accumFrames * 1000.0;
			double avgComposite = accumCompositeTime / accumFrames * 1000.0;
			double avgConvert = accumConvertTime / accumFrames * 1000.0;
			double avgSync = accumSyncTime / accumFrames * 1000.0;
			double avgPresent = accumPresentTime / accumFrames * 1000.0;
			double avgTotal = avgRender + avgShadow + avgSSR + avgComposite + avgConvert + avgSync + avgPresent;
			double avgFps = 1000.0 / avgTotal;
			double targetFrameTime = 1.0 / 60.0;
			int maxTriangles60 = (int)(ObjectList_CountTriangles(&scene) * ((targetFrameTime * 1000.0) / avgRasterize));
			printf("Frame %d  setup: %.2f ms  raster: %.2f ms  shadow: %.2f ms  ssr: %.2f ms  composite: %.2f ms  convert: %.2f ms  sync: %.2f ms  present: %.2f ms  total: %.2f ms  FPS: %.1f  Est Tris@60: %d  ShadowRes: %d\n",
				   frame, avgSetup, avgRasterize, avgShadow, avgSSR, avgComposite, avgConvert, avgSync, avgPresent, avgTotal, avgFps, maxTriangles60, shadowResolution);
			accumRenderTime = accumSetupTime = accumShadowTime = accumSSRTime = accumCompositeTime = accumConvertTime = accumSyncTime = accumPresentTime = 0.0;
			accumFrames = 0;
		}

		WNOW(wSyncStart);
		if (benchFrameEnd(&bench)) break;
#ifdef PGO_MAX_FRAMES
		if (frame >= PGO_MAX_FRAMES) break;
#endif
	}

	mfb_close(window);
	benchReport(&bench);
	benchFree(&bench);

	for (int i = 0; i < 256; i++) {
		if (alphabet.letters[i].tile.pixels) {
			free((void *)alphabet.letters[i].tile.pixels);
		}
	}
	ObjectList_Destroy(&scene);
	CloudRenderer_Destroy(&cloudRenderer);
	free(cloudVol.density);
	DestroySkybox(&skybox);
	poolDestroy(threadPool);
	free(ssrTasks);
	MaterialLib_Destroy(&matLib);
	destroyCamera(&camera);
	return 0;
}

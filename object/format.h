#ifndef FORMAT_H
#define FORMAT_H

#include <stdint.h>
#include <stdbool.h>
#include <pthread.h>
#include <string.h>

#define WIDTH 1080
#define HEIGHT 720
// #define WIDTH 1920
// #define HEIGHT 1080

#define FLT_MAX 3.402823466e+38F
#define FLT_MIN -3.402823466e+38F
// Depth sentinel: memset(0x7F) gives 0x7F7F7F7F ~= 3.394e38 per pixel, which is
// less than FLT_MAX. Use DEPTH_FAR for all depth empty-pixel checks.
#define DEPTH_FAR 1e30f

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint8_t uint8;
typedef uint16_t uint16;
typedef uint32_t uint32;
typedef uint64_t u64;
typedef uint64_t uint64;
typedef int64_t int64;
typedef int8_t int8;
typedef int16_t int16;
typedef int32_t int32;

typedef uint32_t Color;

#define boll bool
#define memcopy memcpy

#define HexToUint32(hex) ((uint32)(0xFF000000 | (hex)))
#define RGBToUint32(r, g, b) ((uint32)(0xFF000000 | ((uint32)(r) << 16) | ((uint32)(g) << 8) | (uint32)(b)))

typedef struct float3 {
	float x;
	float y;
	float z;
	float w; // padding for alignment
} float3;

typedef struct float3_no_pad {
	float x;
	float y;
	float z;
	float w; // padding for alignment
} float3_no_pad;

typedef struct float2 {
	float x;
	float y;
} float2;

typedef struct float4 {
	float x;
	float y;
	float z;
	float w;
} float4;

typedef struct int4 {
	int x;
	int y;
	int z;
	int w;
} int4;

typedef struct int3 {
	int x;
	int y;
	int z;
	int w;
} int3;
typedef struct uvMap {
	uint16 x;
	uint16 y;
} uvMap;

typedef struct Error {
	int err;
	char msg[64];
} Error;

// Error_Make copies msg into the fixed-size buffer (truncates), Error_Ok is nil/"OK".
Error Error_Make(int code, const char *msg);
Error Error_Ok(void);

typedef struct Camera {
	float3 position;
	float3 forward;
	float3 right;
	float3 up;
	float fovScale;
	float aspect;

	float3 prevPosition;
	float3 prevForward;
	float3 prevRight;
	float3 prevUp;
	float prevFovScale;
	float prevAspect;

	float fov;
	float2 jitter;
	int screenWidth;
	int screenHeight;
	float3 lightDir;
	/* precomputed per-frame, set by RenderObjects */
	float3 viewDir;
	float3 halfVec;
	float3 renderLightDir;

	float seed;

	uint32 *framebufferLdr;
	float3 *framebufferHdr;
	float3 *tempFramebufferHdr; // stable snapshot for post passes (SSR) that read the HDR buffer
	float3 *normalBuffer;
	float3 *positionBuffer;
	float3 *reflectBuffer;
	float3 *bloomBuffer;
	float3 *bloomTemp;
	float3 *bloomDst;
	uvMap *uvBuffer;
	float *depthBuffer;

	float maxDepth;
	float minDepth;
	pthread_mutex_t depthLock; // guards maxDepth/minDepth across worker threads

	float *ambientOcclusionBuffer;
	float2 *motionVectorBuffer;
	float3 *reflectCache;
	float *tempBuffer_1;
	float *tempBuffer_2;
	float *shadowCache;
	int *objectIdBuffer;
	int *triangleIdBuffer;
	int frameCounter;
} Camera;

void setMaxDepth(Camera *camera, float maxDepth); // locks the max depth checks if provided value is more then the current max depth
void setMinDepth(Camera *camera, float minDepth); // locks the min depth checks if provided value is less then the current min depth
void clearBuffers(Camera *camera);
void initCamera(Camera *camera, int width, int height, float fov, float3 position, float3 forward, float3 lightDir);
void destroyCamera(Camera *camera);
void CameraMoveForward(Camera *camera, float amount);
void CameraMoveRight(Camera *camera, float amount);
void CameraMoveUp(Camera *camera, float amount);
void CameraRotate(Camera *camera, float pitch, float yaw);
void ComputePrevCameraPos(Camera *camera);

enum ErrorTypes {
	nil,
	E_INVALID_ARG,
	E_OUT_OF_MEMORY,
	E_FILE_NOT_FOUND,
	E_FILE_OPEN_FAILED
	// NOTE: add more error types here if needed
};

static inline bool HasPrefix(const char *str, const char *prefix) {
    return strncmp(str, prefix, strlen(prefix)) == 0;
}

// WrapIndex(-1, 4) -> 3
static inline int WrapIndex(int pos, int count) {
    return pos < 0 ? pos + count : pos;
}

// SetBit(0b1000, 2, true) -> 0b1100
static inline uint32 SetBit(uint32 in, int pos, bool val) {
    uint32 mask = 1u << WrapIndex(pos, 32);
    return val ? (in | mask) : (in & ~mask);
}

// GetBit(0b1100, 2) -> true
static inline bool GetBit(uint32 in, int pos) {
    return (in >> WrapIndex(pos, 32)) & 1u;
}

typedef struct DeferCall {
	void (*fn)(void *);
	void *arg;
} DeferCall;

static inline void Defer_Run(DeferCall *call) {
	if (call->fn) call->fn(call->arg);
}

// defer(free, ptr) runs the call when the enclosing scope exits, returns included
#define Defer_Cat(a, b) Defer_Cat_(a, b)
#define Defer_Cat_(a, b) a##b
#define defer(fn, arg) _Static_assert(__builtin_types_compatible_p(__typeof__(&(fn)), void (*)(void *)) || \
	__builtin_types_compatible_p(__typeof__((fn)), void (*)(void *)), "defer callback must be void (*)(void *)"); \
	__attribute__((cleanup(Defer_Run))) DeferCall \
	Defer_Cat(deferCall_, __COUNTER__) = {(void (*)(void *))(fn), (void *)(arg)}

#endif // FORMAT_H
#include "color.h"
#include "../../object/format.h"
#include <immintrin.h>

Color PackColor(float r, float g, float b) {
	uint8 r8 = (uint8)(r * 255.0f);
	uint8 g8 = (uint8)(g * 255.0f);
	uint8 b8 = (uint8)(b * 255.0f);
	return (Color)((r8 << 16) | (g8 << 8) | b8);
}

Color PackColorSafe(float r, float g, float b) {
	uint8 R = (uint8)(r > 1.0f ? 255 : r < 0.0f ? 0
												: (int)(r * 255.0f));
	uint8 G = (uint8)(g > 1.0f ? 255 : g < 0.0f ? 0
												: (int)(g * 255.0f));
	uint8 B = (uint8)(b > 1.0f ? 255 : b < 0.0f ? 0
												: (int)(b * 255.0f));
	return 0xFF000000 | (Color)(R << 16) | (Color)(G << 8) | B;
}

// Single HDR -> LDR stage for the whole frame. Tonemap matches the old per-pixel
// hdrToLDR: overflow spreads from the max channel into the others, then clamps; no gamma.
static inline uint32 ConvertPixelToLdr(float3 c) {
	float e = fmaxf(c.x, fmaxf(c.y, c.z)) - 1.0f;
	if (e > 0.0f) {
		c.x = fminf(c.x + e, 1.0f);
		c.y = fminf(c.y + e, 1.0f);
		c.z = fminf(c.z + e, 1.0f);
	}
	return PackColorSafe(c.x, c.y, c.z);
}

static inline void ConvertPixelsToLdr4(const float3 *in, uint32 *out) {
	const __m128 zero = _mm_setzero_ps();
	const __m128 one = _mm_set1_ps(1.0f);
	const __m128 s255 = _mm_set1_ps(255.0f);
	const __m128i alpha = _mm_set1_epi32((int)0xFF000000u);
	__m128 p0 = _mm_loadu_ps(&in[0].x);
	__m128 p1 = _mm_loadu_ps(&in[1].x);
	__m128 p2 = _mm_loadu_ps(&in[2].x);
	__m128 p3 = _mm_loadu_ps(&in[3].x);
	_MM_TRANSPOSE4_PS(p0, p1, p2, p3);
	__m128 mx = _mm_max_ps(p0, _mm_max_ps(p1, p2));
	__m128 e = _mm_sub_ps(mx, one);
	__m128 add = _mm_and_ps(e, _mm_cmpgt_ps(e, zero));
	__m128 x = _mm_min_ps(_mm_max_ps(_mm_add_ps(p0, add), zero), one);
	__m128 y = _mm_min_ps(_mm_max_ps(_mm_add_ps(p1, add), zero), one);
	__m128 z = _mm_min_ps(_mm_max_ps(_mm_add_ps(p2, add), zero), one);
	__m128i xi = _mm_cvttps_epi32(_mm_mul_ps(x, s255));
	__m128i yi = _mm_cvttps_epi32(_mm_mul_ps(y, s255));
	__m128i zi = _mm_cvttps_epi32(_mm_mul_ps(z, s255));
	__m128i packed = _mm_or_si128(_mm_or_si128(_mm_slli_epi32(xi, 16), _mm_slli_epi32(yi, 8)), zi);
	_mm_storeu_si128((__m128i *)out, _mm_or_si128(packed, alpha));
}

void ConvertToLdr(const float3 *inHdr, uint32 *outLdr, int width, int height) {
	if (!inHdr || !outLdr) return;
	const int count = width * height;
	for (int i = 0; i < count; i++)
		outLdr[i] = ConvertPixelToLdr(inHdr[i]);
}

typedef struct {
	const float3 *inHdr;
	uint32 *outLdr;
	int startRow;
	int rows;
	int width;
} ConvertToLdrTask;

static void ConvertToLdrRows(void *arg) {
	const ConvertToLdrTask *task = arg;
	const int start = task->startRow * task->width;
	const int count = task->rows * task->width;
	int i = 0;
	for (; i + 4 <= count; i += 4)
		ConvertPixelsToLdr4(&task->inHdr[start + i], &task->outLdr[start + i]);
	for (; i < count; i++)
		task->outLdr[start + i] = ConvertPixelToLdr(task->inHdr[start + i]);
}

void ConvertToLdrMp(const float3 *inHdr, uint32 *outLdr, int width, int height, ThreadPool *threadPool) {
	if (!inHdr || !outLdr || !threadPool || width <= 0 || height <= 0) return;
	const int rowsPerTask = 45;
	const int taskCount = (height + rowsPerTask - 1) / rowsPerTask;
	ConvertToLdrTask tasks[taskCount];
	for (int t = 0; t < taskCount; t++) {
		const int row = t * rowsPerTask;
		const int rows = height - row < rowsPerTask ? height - row : rowsPerTask;
		tasks[t] = (ConvertToLdrTask){inHdr, outLdr, row, rows, width};
		poolAdd(threadPool, ConvertToLdrRows, &tasks[t]);
	}
	poolWait(threadPool);
}

static const uint32 VIEW_SKY_PIXEL = 0xFF000000u;

static inline bool depthIsSky(float d) {
	return d <= 0.0f || d >= DEPTH_FAR;
}

static inline uint32 hashIdColor(uint32 id) {
	uint32 h = id * 2654435761u;
	h ^= h >> 13;
	return VIEW_SKY_PIXEL | ((h & 0xFF) << 16) | (h & 0xFF00) | ((h >> 16) & 0xFF);
}

void VisualizeBuffer(const Camera *camera, int mode) {
	if (mode == 0) return; // VIEW_COLOR
	const int n = camera->screenWidth * camera->screenHeight;

	if (mode == 1) { // VIEW_NORMALS
		for (int i = 0; i < n; i++) {
			float3 nm = camera->normalBuffer[i];
			camera->framebufferLdr[i] = PackColorSafe(
				nm.x * 0.5f + 0.5f,
				nm.y * 0.5f + 0.5f,
				nm.z * 0.5f + 0.5f);
		}
		return;
	}

	if (mode == 3) { // VIEW_REFLECT
		for (int i = 0; i < n; i++) {
			float3 r = camera->reflectBuffer[i];
			camera->framebufferLdr[i] = PackColorSafe(
				r.x * 0.5f + 0.5f,
				r.y * 0.5f + 0.5f,
				r.z * 0.5f + 0.5f);
		}
		return;
	}

	if (mode == 2) { // VIEW_DEPTH
		float dMin = DEPTH_FAR, dMax = 0.0f;
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (d > 0.0f && d < DEPTH_FAR) {
				if (d < dMin) dMin = d;
				if (d > dMax) dMax = d;
			}
		}
		float range = dMax - dMin;
		if (range < 1e-6f) range = 1.0f;
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			float t = depthIsSky(d) ? 0.0f : 1.0f - (d - dMin) / range;
			camera->framebufferLdr[i] = PackColorSafe(t, t, t);
		}
		return;
	}

	if (mode == 4) { // VIEW_POSITION
		float3 pMin = {DEPTH_FAR, DEPTH_FAR, DEPTH_FAR};
		float3 pMax = {-DEPTH_FAR, -DEPTH_FAR, -DEPTH_FAR};
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) continue;
			float3 p = camera->positionBuffer[i];
			if (p.x < pMin.x) pMin.x = p.x;
			if (p.y < pMin.y) pMin.y = p.y;
			if (p.z < pMin.z) pMin.z = p.z;
			if (p.x > pMax.x) pMax.x = p.x;
			if (p.y > pMax.y) pMax.y = p.y;
			if (p.z > pMax.z) pMax.z = p.z;
		}
		float3 invRange = {
			pMax.x > pMin.x ? 1.0f / (pMax.x - pMin.x) : 0.0f,
			pMax.y > pMin.y ? 1.0f / (pMax.y - pMin.y) : 0.0f,
			pMax.z > pMin.z ? 1.0f / (pMax.z - pMin.z) : 0.0f};
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) {
				camera->framebufferLdr[i] = VIEW_SKY_PIXEL;
				continue;
			}
			float3 p = camera->positionBuffer[i];
			camera->framebufferLdr[i] = PackColorSafe(
				(p.x - pMin.x) * invRange.x,
				(p.y - pMin.y) * invRange.y,
				(p.z - pMin.z) * invRange.z);
		}
		return;
	}

	if (mode == 5) { // VIEW_OBJECT_ID
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) {
				camera->framebufferLdr[i] = VIEW_SKY_PIXEL;
				continue;
			}
			camera->framebufferLdr[i] = hashIdColor((uint32)camera->objectIdBuffer[i]);
		}
		return;
	}

	if (mode == 6) { // VIEW_TRIANGLE_ID
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) {
				camera->framebufferLdr[i] = VIEW_SKY_PIXEL;
				continue;
			}
			camera->framebufferLdr[i] = hashIdColor((uint32)camera->triangleIdBuffer[i]);
		}
		return;
	}

	if (mode == 7) { // VIEW_UV
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) {
				camera->framebufferLdr[i] = VIEW_SKY_PIXEL;
				continue;
			}
			uvMap uv = camera->uvBuffer[i];
			camera->framebufferLdr[i] = 0xFF000000u | (((uint32)uv.x >> 8) << 16) | (((uint32)uv.y >> 8) << 8);
		}
		return;
	}

	if (mode == 8) { // VIEW_EMISSION
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) {
				camera->framebufferLdr[i] = VIEW_SKY_PIXEL;
				continue;
			}
			float3 e = camera->bloomBuffer[i];
			camera->framebufferLdr[i] = PackColorSafe(e.x * 100.0f, e.y * 100.0f, e.z * 100.0f);
		}
		return;
	}

	if (mode == 9) { // VIEW_MOTION
		float maxAbs = 1e-6f;
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) continue;
			float2 m = camera->motionVectorBuffer[i];
			if (fabsf(m.x) > maxAbs) maxAbs = fabsf(m.x);
			if (fabsf(m.y) > maxAbs) maxAbs = fabsf(m.y);
		}
		float scale = 0.5f / maxAbs;
		for (int i = 0; i < n; i++) {
			float d = camera->depthBuffer[i];
			if (depthIsSky(d)) {
				camera->framebufferLdr[i] = VIEW_SKY_PIXEL;
				continue;
			}
			float2 m = camera->motionVectorBuffer[i];
			camera->framebufferLdr[i] = PackColorSafe(m.x * scale + 0.5f, m.y * scale + 0.5f, 0.0f);
		}
		return;
	}
}

int4 UnpackColorInt(Color c) {
	int r = (c >> 16) & 0xFF;
	int g = (c >> 8) & 0xFF;
	int b = c & 0xFF;
	return (int4){r, g, b, 0};
}

// Operates on the .bin texel layout (R in bits 0-7, G 8-15, B 16-23, A 24-31)
// so it mirrors boostColor in tools/parseObj.go, alpha included.
Color BoostColor(Color c, float satAmount, float brightFactor) {
	if (satAmount == 1.0f && brightFactor == 1.0f) return c;

	float rf = (float)(c & 0xFF) / 255.0f;
	float gf = (float)((c >> 8) & 0xFF) / 255.0f;
	float bf = (float)((c >> 16) & 0xFF) / 255.0f;
	uint32 alpha = (c >> 24) & 0xFF;
	float lum = 0.299f * rf + 0.587f * gf + 0.114f * bf;

	float red = fminf(fmaxf((lum + satAmount * (rf - lum)) * brightFactor, 0.0f), 1.0f);
	float green = fminf(fmaxf((lum + satAmount * (gf - lum)) * brightFactor, 0.0f), 1.0f);
	float blue = fminf(fmaxf((lum + satAmount * (bf - lum)) * brightFactor, 0.0f), 1.0f);

	uint32 r8 = (uint32)(red * 255.0f);
	uint32 g8 = (uint32)(green * 255.0f);
	uint32 b8 = (uint32)(blue * 255.0f);
	return r8 | (g8 << 8) | (b8 << 16) | (alpha << 24);
}
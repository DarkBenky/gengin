#include "render.h"

#include <math.h>

#include "../math/vector3.h"

// Both entry points share this loop; blend is constant after inlining, so the
// optimizer emits two specialized loops from one source.
static inline void renderParticlesCore(const float3 *restrict positions, const float3 *restrict colors, const float3 *restrict size, int count,
									   const Camera *restrict camera,
									   float3 *restrict outColor, float *restrict outDistance, float *restrict outOpacity,
									   const bool blend) {
	if (!positions || !colors || !size || count <= 0 || !camera || !outColor || !outDistance || !outOpacity) return;

	const int width = camera->screenWidth;
	const int height = camera->screenHeight;
	const int pixelCount = width * height;

	for (int i = 0; i < pixelCount; i++) {
		outColor[i].x = 0.0f;
		outColor[i].y = 0.0f;
		outColor[i].z = 0.0f;
		outDistance[i] = DEPTH_FAR;
		outOpacity[i] = 0.0f;
	}

	const float3 fwd = Float3_Normalize(camera->forward);
	const float3 rgt = Float3_Normalize(camera->right);
	const float3 up_ = Float3_Normalize(camera->up);
	const float3 camPos = camera->position;
	const float aspectFov = camera->aspect * camera->fovScale;
	const float invFov = 1.0f / camera->fovScale;
	const float halfW = 0.5f * (float)width;
	const float halfH = 0.5f * (float)height;
	const float invMaxDepth = 1.0f / fmaxf(camera->maxDepth, 1e-3f);

	// Screen footprint of one world-space box, projected exactly like
	// rayProjectAABBRect in render/cpu/ray.c: all 8 corners through the same
	// ndc formula, bounding rectangle, clamped to the screen. A particle of
	// size N therefore covers the same pixels as a ray-traced object of size N.
	// A particle with any corner at or behind the camera plane is skipped:
	// the ray tracer would give that box the full screen, and a full-screen
	// splat per particle would be wrong.
	for (int i = 0; i < count; i++) {
		const float hx = 0.5f * size[i].x;
		const float hy = 0.5f * size[i].y;
		const float hz = 0.5f * size[i].z;

		float xmin = 1e30f, xmax = -1e30f, ymin = 1e30f, ymax = -1e30f;
		bool behind = false;
		for (int c = 0; c < 8; c++) {
			const float qx = positions[i].x + (c & 1 ? hx : -hx) - camPos.x;
			const float qy = positions[i].y + (c & 2 ? hy : -hy) - camPos.y;
			const float qz = positions[i].z + (c & 4 ? hz : -hz) - camPos.z;

			const float A = qx * fwd.x + qy * fwd.y + qz * fwd.z;
			if (A <= 1e-3f) {
				behind = true;
				break;
			}
			const float invA = 1.0f / A;
			const float ndcX = (qx * rgt.x + qy * rgt.y + qz * rgt.z) * invA / aspectFov;
			const float ndcY = (qx * up_.x + qy * up_.y + qz * up_.z) * invA * invFov;
			const float sx = (ndcX + 1.0f) * halfW - 0.5f;
			const float sy = (1.0f - ndcY) * halfH - 0.5f;
			if (sx < xmin) xmin = sx;
			if (sx > xmax) xmax = sx;
			if (sy < ymin) ymin = sy;
			if (sy > ymax) ymax = sy;
		}
		if (behind) continue;

		// same pre-cast clamp as rayProjectAABBRect: huge coordinates would overflow the int cast
		if (xmin < -2.0f) xmin = -2.0f;
		if (xmin > (float)width + 2.0f) xmin = (float)width + 2.0f;
		if (xmax < -2.0f) xmax = -2.0f;
		if (xmax > (float)width + 2.0f) xmax = (float)width + 2.0f;
		if (ymin < -2.0f) ymin = -2.0f;
		if (ymin > (float)height + 2.0f) ymin = (float)height + 2.0f;
		if (ymax < -2.0f) ymax = -2.0f;
		if (ymax > (float)height + 2.0f) ymax = (float)height + 2.0f;

		const int x0 = (int)ceilf(xmin);
		const int x1 = (int)floorf(xmax);
		const int y0 = (int)ceilf(ymin);
		const int y1 = (int)floorf(ymax);
		if (x0 > x1 || y0 > y1) continue;
		if (x1 < 0 || y1 < 0 || x0 >= width || y0 >= height) continue;

		const float cr = colors[i].x;
		const float cg = colors[i].y;
		const float cb = colors[i].z;
		const float alpha = colors[i].w;
		const float A = (positions[i].x - camPos.x) * fwd.x + (positions[i].y - camPos.y) * fwd.y + (positions[i].z - camPos.z) * fwd.z;

		for (int y = y0 < 0 ? 0 : y0; y <= (y1 >= height ? height - 1 : y1); y++) {
			const int rowBase = y * width;
			for (int x = x0 < 0 ? 0 : x0; x <= (x1 >= width ? width - 1 : x1); x++) {
				const int idx = rowBase + x;
				if (blend) {
					const float w = alpha * (1.0f - fminf(A * invMaxDepth, 1.0f));
					outColor[idx].x += w * cr;
					outColor[idx].y += w * cg;
					outColor[idx].z += w * cb;
					outOpacity[idx] += w;
					outDistance[idx] = fminf(outDistance[idx], A);
				} else {
					if (A < outDistance[idx]) {
						outColor[idx].x = cr;
						outColor[idx].y = cg;
						outColor[idx].z = cb;
						outDistance[idx] = A;
						outOpacity[idx] = alpha;
					}
				}
			}
		}
	}

	if (blend) {
		for (int i = 0; i < pixelCount; i++) {
			const float opacity = fminf(outOpacity[i], 1.0f);
			if (opacity > 0.0f) {
				const float inv = 1.0f / outOpacity[i];
				outColor[i].x *= inv;
				outColor[i].y *= inv;
				outColor[i].z *= inv;
			}
			outOpacity[i] = opacity;
		}
	}
}

void RenderParticles(const float3 *restrict positions, const float3 *restrict colors, const float3 *restrict size, int count,
					 const Camera *restrict camera,
					 float3 *restrict outColor, float *restrict outDistance, float *restrict outOpacity) {
	renderParticlesCore(positions, colors, size, count, camera, outColor, outDistance, outOpacity, false);
}

void RenderParticlesAlpha(const float3 *restrict positions, const float3 *restrict colors, const float3 *restrict size, int count,
						  const Camera *restrict camera,
						  float3 *restrict outColor, float *restrict outDistance, float *restrict outOpacity) {
	renderParticlesCore(positions, colors, size, count, camera, outColor, outDistance, outOpacity, true);
}

#ifndef PARTICLE_RENDER_H
#define PARTICLE_RENDER_H

#include "../format.h"

void RenderParticles(const float3 *restrict positions, const float3 *restrict colors, const float3 *restrict size, int count,
					 const Camera *restrict camera,
					 float3 *restrict outColor, float *restrict outDistance, float *restrict outOpacity);

void RenderParticlesAlpha(const float3 *restrict positions, const float3 *restrict colors, const float3 *restrict size, int count,
						  const Camera *restrict camera,
						  float3 *restrict outColor, float *restrict outDistance, float *restrict outOpacity);

#endif // PARTICLE_RENDER_H

#include "import.h"
#include "../../math/vector3.h"
#include <string.h>
#include <math.h>

static int readF3(FILE *f, float3 *out) {
	float v[3];
	if (fread(v, sizeof(float), 3, f) != 3) return 0;
	out->x = v[0];
	out->y = v[1];
	out->z = v[2];
	out->w = 0.0f;
	return 1;
}

static int writeF3(FILE *f, float3 v) {
	float a[3] = {v.x, v.y, v.z};
	return fwrite(a, sizeof(float), 3, f) == 3;
}

#define PLANE_SURFACE_FIELDS(X) \
	X(leftWing)                 \
	X(rightWing)                \
	X(verticalStabilizer)       \
	X(horizontalStabilizer)     \
	X(leftAileron)              \
	X(rightAileron)             \
	X(rudder)                   \
	X(leftFlap)                 \
	X(rightFlap)                \
	X(leftElevator)             \
	X(rightElevator)

#define SURFACE_SCALAR_FIELDS(X) \
	X(rotationAngle)             \
	X(rotationRate)              \
	X(maxRotationAngle)          \
	X(minRotationAngle)          \
	X(surfaceArea)               \
	X(liftCoefficient)           \
	X(dragCoefficient)           \
	X(aspectRatio)               \
	X(efficiency)                \
	X(stallAngle)                \
	X(camber)

static int readSurface(FILE *f, Surface *s) {
	if (!readF3(f, &s->relativePos)) return 0;
	if (!readF3(f, &s->rotationAxis)) return 0;
#define READ_FIELD(name) if (fread(&s->name, sizeof(float), 1, f) != 1) return 0;
	SURFACE_SCALAR_FIELDS(READ_FIELD)
#undef READ_FIELD
	uint8 active;
	if (fread(&active, 1, 1, f) != 1) return 0;
	s->active = (bool)active;
	s->targetRotationAngle = s->rotationAngle;
	return 1;
}

static int writeSurface(FILE *f, const Surface *s) {
	if (!writeF3(f, s->relativePos)) return 0;
	if (!writeF3(f, s->rotationAxis)) return 0;
#define WRITE_FIELD(name) if (fwrite(&s->name, sizeof(float), 1, f) != 1) return 0;
	SURFACE_SCALAR_FIELDS(WRITE_FIELD)
#undef WRITE_FIELD
	uint8 active = (uint8)s->active;
	return fwrite(&active, 1, 1, f) == 1;
}

int loadPlaneBin(Plane *plane, const char *path, float3 forward, float3 position, float speed, float throttle) {
	FILE *f = fopen(path, "rb");
	if (!f) return 1;

	memset(plane, 0, sizeof(*plane));

	if (fread(plane->name, 1, 16, f) != 16) {
		fclose(f);
		return 2;
	}

	if (!readF3(f, &plane->position)) {
		fclose(f);
		return 3;
	}
	if (!readF3(f, &plane->forward)) {
		fclose(f);
		return 3;
	}
	if (!readF3(f, &plane->rotation)) {
		fclose(f);
		return 3;
	}

#define SURFACE_PTR(name) &plane->name,
	Surface *surfaces[] = {
		PLANE_SURFACE_FIELDS(SURFACE_PTR)
	};
#undef SURFACE_PTR
	for (int i = 0; i < (int)(sizeof(surfaces) / sizeof(surfaces[0])); i++) {
		if (!readSurface(f, surfaces[i])) {
			fclose(f);
			return 4;
		}
	}

	float engine[7];
	if (fread(engine, sizeof(float), 7, f) != 7) {
		fclose(f);
		return 5;
	}
	plane->maxTrust = engine[0];
	plane->currentTrustPercentage = engine[1];
	plane->baseMass = engine[2];
	plane->fuelMass = engine[3];
	// engine[4] is the saved fuel fraction: honor it (clamped) instead of
	// forcing a full tank, so load -> save -> load no longer silently refills.
	// engine[1] (saved throttle) is deliberately overridden by the spawn
	// `throttle` parameter a few lines down.
	plane->currentFuelPercentage = fmaxf(0.0f, fminf(1.0f, engine[4]));
	plane->burnRate = engine[5];
	plane->burnWithoutAfterburner = engine[6];
	plane->forward = forward;
	plane->position = position;
	plane->rotation = (float3){0.0f, 0.0f, 0.0f, 0.0f};
	plane->currentSpeed = speed;
	plane->currentAltitude = position.y;
	plane->currentTrustPercentage = throttle;
	plane->velocity = (float3){forward.x * speed, forward.y * speed, forward.z * speed, 0.0f};

	// Seed the carried body frame from gravity; updatePlane integrates it from
	// here.  Derived state - intentionally not part of the file format.
	{
		float3 ref = (fabsf(plane->forward.y) < 0.9f) ? (float3){0.0f, 1.0f, 0.0f, 0.0f} : (float3){1.0f, 0.0f, 0.0f, 0.0f};
		float3 right = Float3_Normalize(Float3_Cross(ref, plane->forward));
		if (Float3_Length(right) < 0.5f) {
			// reference parallel to forward: retry around the z axis
			right = Float3_Normalize(Float3_Cross((float3){0.0f, 0.0f, 1.0f, 0.0f}, plane->forward));
		}
		plane->bodyRight = right;
		plane->bodyUp = Float3_Normalize(Float3_Cross(plane->forward, right));
	}

	fclose(f);
	return 0;
}

int savePlaneBin(const Plane *plane, const char *path) {
	FILE *f = fopen(path, "wb");
	if (!f) return 1;

	if (fwrite(plane->name, 1, 16, f) != 16) {
		fclose(f);
		return 2;
	}

	if (!writeF3(f, plane->position)) {
		fclose(f);
		return 3;
	}
	if (!writeF3(f, plane->forward)) {
		fclose(f);
		return 3;
	}
	if (!writeF3(f, plane->rotation)) {
		fclose(f);
		return 3;
	}

#define SURFACE_PTR(name) &plane->name,
	const Surface *surfaces[] = {
		PLANE_SURFACE_FIELDS(SURFACE_PTR)
	};
#undef SURFACE_PTR
	for (int i = 0; i < (int)(sizeof(surfaces) / sizeof(surfaces[0])); i++) {
		if (!writeSurface(f, surfaces[i])) {
			fclose(f);
			return 4;
		}
	}

	float engine[7] = {
		plane->maxTrust,
		plane->currentTrustPercentage,
		plane->baseMass,
		plane->fuelMass,
		plane->currentFuelPercentage,
		plane->burnRate,
		plane->burnWithoutAfterburner,
	};
	if (fwrite(engine, sizeof(float), 7, f) != 7) {
		fclose(f);
		return 5;
	}

	fclose(f);
	return 0;
}
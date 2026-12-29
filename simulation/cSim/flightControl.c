// TODO: hand made algo to find good surface control to target point in 3d space
// using iterative approaches where we try to minimize the loss based on this
// 1. try to apply roll so the top of the plane will be facing the target
// 2. apply this algo to pitch
// pitch = 0.5  // neutral
// for try in range(tries):
//     saveState()
//     apply(pitch)
//     for step in range(lookahead):
//         simStep()
//     nextLoss = distanceToTarget
//     restoreState()          // re-evaluate from same point each try

//     currentLoss = distanceToTarget
//     if nextLoss < currentLoss:
//         pitch *= 1.125
//     else:
//         pitch /= 1.125
// 3. try to same algo for yaw

#include "flightControl.h"
#include "missile.h"
#include <dirent.h>
#include <math.h>
#include <string.h>

// ---- definitions ----------------------------------------------------------

// Search step-size schedule for the momentum walk in getControllerOutputV5.
// The walk's total travel is learningRate / (1 - SEARCH_STEP_DECAY): at the old
// 0.95 that is lr0/(0.05) = 1.0 of the [0,1] box, i.e. the walk drifts a whole
// box-width in the smoothed gradient direction and saturates against the walls;
// measured on the pinned suite that overshoot costs control effort (the walk
// ends ~2x farther from neutral than the loss minimum) and slightly worse miss.
// 0.91 -> 0.44 of the box with the 0.04 initial step, closer to the loss minimum.
// SEARCH_MIN_TAIL_WALK stops the walk once the *remaining* travel budget
// learningRate/(1-SEARCH_STEP_DECAY) is below this value.  The pre-warm-start
// walk used 0.004 (53 iterations); with a warm-started walk the miss/cost trade
// is far flatter, so the threshold sits at its measured knee (replica sweep
// 0.06-0.20: miss +0.07..+0.63%, cost -56..-79%).
// The pinned suite at 0.06: miss 340.1 -> 341.4 m, effort 20.6 -> 17.9,
// controller cost 1872 -> 880 us/step.
// 0.06 -> 0.14 takes the walk from 24 to 15 iterations: pinned suite miss
// 335.15 -> 335.60 m, effort 13.63 -> 13.74, controller cost ~850 -> ~550
// us/step, and over six geometry sets (seeds 0/100/200/300/400/500, 120
// scenarios) the aggregate miss stays within +0.34%.  0.16 is where the miss
// starts to give way (+0.69%).  Disclosed: the drift tier spends more for the
// same miss with the shorter walk (effort 15.98 -> 21.41, 620 -> 1180
// saturated steps) while the other four tiers spend less, so the aggregate
// effort moves less than any single tier.
#define SEARCH_STEP_DECAY 0.91f
#define SEARCH_MIN_TAIL_WALK 0.14f
#define POLISH_START_STEP 0.1f
#define POLISH_MIN_STEP 0.003125f
#define TARGET_MANOEUVER_ACCEL 20.0f
// A target slower than this has no lead to fly, so a hard pull only loops the
// plane off the aim point: the search charges the elevator extra to fly flat.
#define STATIONARY_TARGET_SPEED 5.0f
#define STATIONARY_PULL_SURCHARGE 1.2f

// Partial lead: trusting the full target velocity over-commits the pass when a
// jinking or reversing target turns out of the predicted point.
#define TARGET_LEAD_GAIN 0.3f
// A partial lead hedges a reversing target at long range; inside this range the
// lead error is what decides the pass, so ramp to the full collision course.
#define TERMINAL_LEAD_RANGE 700.0f

#define TERMINAL_MISS_WEIGHT 1.2f
#define TERMINAL_MISS_RANGE_FRACTION 0.25f
#define EXT_MISS_HORIZON 3.5f
#define EXT_MISS_STEPS 8
#define EXT_MISS_WEIGHT 0.02f
// The arc carries the rollout's turn rate forward and advances the target along
// a straight line; both are model error, and the further the arc runs the more
// of it is guesswork.  How far it is worth trusting falls with how fast the
// target is actually moving, so samples are dropped rather than trusted: the
// shed ramps linearly from none at a standstill to EXT_MISS_SHED_STEPS of the
// EXT_MISS_STEPS samples at EXT_MISS_TRUST_SPEED.
#define EXT_MISS_TRUST_SPEED 75.0f
#define EXT_MISS_SHED_STEPS 4
// A strong terminal demand puts the walk's optimum against the surface stops;
// charging deflection past a quarter of the stick travel keeps authority margin.
#define SURFACE_MARGIN_FRACTION 0.25f
#define SURFACE_MARGIN_WEIGHT 400.0f

#define MANOEUVRE_BANK_WEIGHT 5.5f
#define BANK_TURN_LEAD 0.7f
#define BANK_TURN_TURN_T 0.5f
#define BANK_TURN_MAX_RATE 0.5f
#define BANK_TURN_PULL 0.3f
#define BANK_TURN_ROLL 0.6f
#define BANK_TURN_ROLL_MIN_SIN 0.02f

// The 0.6 s rollout cannot see the payoff of a hard pull, so a target that
// keeps manoeuvring off the nose gets its elevator command capped (0.5 is level).
#define SUSTAINED_MANOEUVRE_FRAMES 5
// Held only after the accel gate fires two frames running, so a single-frame
// jink spike does not stretch the bank term into the straight coast between impulses.
#define MANOEUVRE_HOLD_FRAMES 30
#define MANOEUVRE_PULL_RANGE 500.0f
#define MANOEUVRE_PULL_HEADING_COS 0.6f
#define MANOEUVRE_ELEVATOR_CAP (0.5f - BANK_TURN_PULL * BANK_TURN_MAX_RATE)

static const float3 PLANE_TARGET_OFFSET = {1000.0f, 1000.0f, 1000.0f, 0.0f};

// Missile sweep geometries.  Main is the long lead shot (at 1.7 km a Mach 2+
// missile overflies the target before its turn develops); beam is a close
// crossing that forces a hard pull.  A non-zero switchTime reverses the target
// lateral velocity mid-flight (jink).
typedef struct {
	const char *tag;
	float3 targetOffset;
	float3 targetVel;
	float3 targetVel2;
	float switchTime;
} MissileScenario;

static const MissileScenario MISSILE_SCENARIOS[] = {
	{"", {5000.0f, 1000.0f, 5000.0f, 0.0f}, {0.0f, 0.0f, -250.0f, 0.0f}},
	{" beam", {2500.0f, 1000.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -350.0f, 0.0f}},
	{" head-on", {6000.0f, 1000.0f, 0.0f, 0.0f}, {-250.0f, 0.0f, 0.0f, 0.0f}},
	{" tail", {4000.0f, 1000.0f, 0.0f, 0.0f}, {250.0f, 0.0f, 0.0f, 0.0f}},
	{" jink", {5000.0f, 1000.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -250.0f, 0.0f}, {0.0f, 0.0f, 250.0f, 0.0f}, 3.0f},
	{" long", {9000.0f, 1000.0f, 9000.0f, 0.0f}, {0.0f, 0.0f, -250.0f, 0.0f}},
	{" extreme", {14000.0f, 1000.0f, 14000.0f, 0.0f}, {0.0f, 0.0f, -250.0f, 0.0f}},
};

typedef struct {
	int iteration;
	float aileronValue;
	float aileronLoss;
	float elevatorValue;
	float elevatorLoss;
	float rudderValue;
	float rudderLoss;
	float distanceToTarget;
	float lossAngle;
	float3 planePosition;
	float3 targetPosition;
	float3 planeVelocity;
	float3 planeForward;
	float3 planeUp;
	float3 planeRight;
} PlaneControlLogs;

typedef struct {
	PlaneControlLogs *logs;
	int len;
	int cap;
} Logs;

// ---- helpers --------------------------------------------------------------

static inline float alignmentLoss(const Plane *plane, float3 target) {
	float3 planePosition = plane->position;
	float3 toTarget = Float3_Normalize(Float3_Sub(target, planePosition));
	float3 forward = planeGetForwardVector(plane);

	float alignment = Float3_Dot(forward, toTarget); // 1 = perfect, -1 = opposite
	return -alignment;								 // -1 = perfect alignment, 1 = opposite direction
}

static inline float alignmentLossVelocity(const Plane *plane, float3 target) {
	float3 planePosition = plane->position;
	float3 toTarget = Float3_Normalize(Float3_Sub(target, planePosition));
	float3 forward = Float3_Normalize(plane->velocity);

	float alignment = Float3_Dot(forward, toTarget); // 1 = perfect, -1 = opposite
	return -alignment;								 // -1 = perfect alignment, 1 = opposite direction
}

static inline float distanceToTarget(const Plane *plane, float3 target) {
	return Float3_Length(Float3_Sub(target, plane->position));
}

void addLog(Logs *logs, PlaneControlLogs log) {
	if (logs->len >= logs->cap) {
		int newCap = logs->cap == 0 ? 16 : logs->cap * 2;
		logs->logs = realloc(logs->logs, newCap * sizeof(PlaneControlLogs));
		logs->cap = newCap;
	}
	logs->logs[logs->len++] = log;
}

void freeLogs(Logs *logs) {
	free(logs->logs);
	logs->logs = NULL;
	logs->len = 0;
	logs->cap = 0;
}

static void writeLogRows(FILE *file, const char *label, const Logs *logs) {
	for (int i = 0; i < logs->len; i++) {
		const PlaneControlLogs *log = &logs->logs[i];
		fprintf(file, "%s,%d,%.3f,%.4f,%.3f,%.4f,%.3f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.7f\n",
				label, log->iteration, log->aileronValue, log->aileronLoss, log->elevatorValue, log->elevatorLoss, log->rudderValue, log->rudderLoss, log->distanceToTarget, log->planePosition.x, log->planePosition.y, log->planePosition.z, log->targetPosition.x, log->targetPosition.y, log->targetPosition.z, log->planeVelocity.x, log->planeVelocity.y, log->planeVelocity.z, log->planeForward.x, log->planeForward.y, log->planeForward.z, log->planeUp.x, log->planeUp.y, log->planeUp.z, log->planeRight.x, log->planeRight.y, log->planeRight.z, log->lossAngle);
	}
}

static inline float rollMisalignment(const Plane *plane, float3 target) {
	float3 toTarget = Float3_Normalize(Float3_Sub(target, plane->position));
	float3 forward = planeGetForwardVector(plane);
	float3 up = planeGetUpVector(plane);
	float3 idealUp = Float3_Sub(toTarget, Float3_Scale(forward, Float3_Dot(toTarget, forward)));
	return Float3_Dot(Float3_Cross(up, idealUp), forward);
}

static inline float flightPathMissDistance(float3 velocity, float3 toTarget) {
	float3 path = Float3_Normalize(velocity);
	float along = Float3_Dot(toTarget, path);
	if (along <= 0.0f) {
		return Float3_Length(toTarget);
	}
	return Float3_Length(Float3_Sub(toTarget, Float3_Scale(path, along)));
}

// The rollout window is far shorter than the time a banked turn takes to pay
// off, so the arc it is already on is carried on at its own turn rate and scored.
static inline float extendedFlightPathMiss(const Plane *start, const Plane *simPlane, float3 predictedTarget, float3 targetVel, float targetSpeed, float simDeltaTime, int steps) {
	float3 v0 = start->velocity;
	float3 v1 = simPlane->velocity;
	float speed0 = Float3_Length(v0);
	float speed1 = Float3_Length(v1);
	float rollTime = simDeltaTime * (float)steps;
	if (speed0 < 1e-3f || speed1 < 1e-3f || rollTime <= 0.0f) {
		return 0.0f;
	}
	float3 dir = Float3_Scale(v1, 1.0f / speed1);
	float3 dir0 = Float3_Scale(v0, 1.0f / speed0);
	float3 axis = Float3_Cross(dir0, dir);
	float axisLen = Float3_Length(axis);
	float omega = axisLen > 1e-5f ? acosf(fminf(fmaxf(Float3_Dot(dir0, dir), -1.0f), 1.0f)) / rollTime : 0.0f;
	axis = axisLen > 1e-5f ? Float3_Scale(axis, 1.0f / axisLen) : (float3){0.0f, 1.0f, 0.0f, 0.0f};

	const float stepDt = EXT_MISS_HORIZON / (float)EXT_MISS_STEPS;
	// targetSpeed is the target's true speed in metres per second; targetVel is
	// the lead-scaled velocity the rollout advances it by.  Samples are counted,
	// not their spacing, so a target below an eighth of the trust speed keeps the
	// exact arc it had.
	int arcSteps = EXT_MISS_STEPS - (int)(EXT_MISS_SHED_STEPS * fminf(targetSpeed / EXT_MISS_TRUST_SPEED, 1.0f) + 0.5f);
	if (arcSteps < 1) {
		arcSteps = 1;
	}
	const float dTheta = omega * stepDt;
	const float rotCos = cosf(dTheta);
	const float rotSin = sinf(dTheta);

	float3 pos = simPlane->position;
	float3 tgt = predictedTarget;
	float best = Float3_Length(Float3_Sub(tgt, pos));
	for (int i = 0; i < arcSteps; i++) {
		float3 rotated = Float3_Add(Float3_Add(Float3_Scale(dir, rotCos), Float3_Scale(Float3_Cross(axis, dir), rotSin)),
									Float3_Scale(axis, Float3_Dot(axis, dir) * (1.0f - rotCos)));
		dir = Float3_Normalize(rotated);
		pos = Float3_Add(pos, Float3_Scale(dir, speed1 * stepDt));
		tgt = Float3_Add(tgt, Float3_Scale(targetVel, stepDt));
		float d = Float3_Length(Float3_Sub(tgt, pos));
		if (d < best) best = d;
	}
	return best;
}

static inline float surfaceMarginCharge(float value01) {
	float over = fabsf(value01 - 0.5f) - SURFACE_MARGIN_FRACTION;
	return over > 0.0f ? SURFACE_MARGIN_WEIGHT * over * over : 0.0f;
}

// The rollout sees 0.6 s ahead, too short for a banked turn to pay off, so the
// walk never banks; this is the analytic bank-to-turn solution it starts from.
static void bankToTurnSeed(const Controller *ctrl, float3 target, float3 targetVel, float values[3]) {
	values[0] = 0.5f;
	values[1] = 0.5f;
	values[2] = 0.5f;
	float3 v = ctrl->plane.velocity;
	float speed = Float3_Length(v);
	if (speed < 1e-3f) {
		return;
	}
	float3 vhat = Float3_Scale(v, 1.0f / speed);
	float3 rel = Float3_Sub(target, ctrl->plane.position);
	float range = Float3_Length(rel);
	if (range < 1e-3f) {
		return;
	}
	float3 los = Float3_Scale(rel, 1.0f / range);
	float closing = fmaxf(-Float3_Dot(Float3_Sub(targetVel, v), los), 0.25f * speed);
	float tgo = fminf(fmaxf(range / closing, 0.1f), 8.0f);
	float3 aim = Float3_Add(target, Float3_Scale(targetVel, tgo * BANK_TURN_LEAD));
	float3 dvec = Float3_Sub(aim, ctrl->plane.position);
	float dlen = fmaxf(Float3_Length(dvec), 1e-4f);
	float along = Float3_Dot(dvec, vhat);
	float theta = acosf(fminf(fmaxf(along / dlen, -1.0f), 1.0f));
	float3 aperp = Float3_Sub(dvec, Float3_Scale(vhat, along));
	float alen = Float3_Length(aperp);
	float3 up = planeGetUpVector(&ctrl->plane);
	float3 liftDir = Float3_Sub(up, Float3_Scale(vhat, Float3_Dot(up, vhat)));
	float liftLen = Float3_Length(liftDir);
	liftDir = (liftLen > 1e-4f) ? Float3_Scale(liftDir, 1.0f / liftLen) : up;
	if (alen > BANK_TURN_ROLL_MIN_SIN * dlen) {
		float3 adat = Float3_Scale(aperp, 1.0f / alen);
		float bankErr = atan2f(Float3_Dot(Float3_Cross(liftDir, adat), vhat), Float3_Dot(liftDir, adat));
		values[2] = fminf(fmaxf(0.5f - BANK_TURN_ROLL * bankErr, 0.0f), 1.0f);
	}
	float omega = fminf(theta / (tgo * BANK_TURN_TURN_T), BANK_TURN_MAX_RATE);
	values[1] = fminf(fmaxf(0.5f - BANK_TURN_PULL * omega, 0.0f), 1.0f);
}

// Deployed plane loss: 2.25x horizon in the same 16 steps (measured better
// than fine steps at equal cost) plus a control-effort term; the alignment
// gain and the effort term only work as a pair. The rudder is charged 2:1 -
// it is the yaw axis, so deflection buys no turn, only sideslip and drag.
static float evaluateLossV2PlusTuned2(const Controller *ctrl, float values[3], float3 target, float3 targetVel, float deltaTime) {
	Plane simPlane = ctrl->plane;

	planeSetRudder01(&simPlane, values[0]);
	planeSetElevator01(&simPlane, values[1]);
	planeSetAileron01(&simPlane, values[2]);

	const float simDeltaTime = deltaTime * 2.25f;

	float currentDist = distanceToTarget(&ctrl->plane, target);
	float minDist = currentDist;
	float runningAlignment = 0.0f;
	float runningAlignVel = 0.0f;
	float3 predictedTarget = target;

	for (int step = 0; step < ctrl->LookaheadSteps; step++) {
		updatePlane(&simPlane, simDeltaTime, NULL);
		float3 targetStepVel = Float3_Add(targetVel, Float3_Scale(ctrl->targetAccel, (float)(step + 1) * simDeltaTime));
		predictedTarget = Float3_Add(predictedTarget, Float3_Scale(targetStepVel, simDeltaTime));
		runningAlignment += alignmentLoss(&simPlane, predictedTarget);
		runningAlignVel += alignmentLossVelocity(&simPlane, predictedTarget);
		float d = distanceToTarget(&simPlane, predictedTarget);
		if (d < minDist) minDist = d;
	}

	float finalAlignment = alignmentLoss(&simPlane, predictedTarget);
	float finalAlignVel = alignmentLossVelocity(&simPlane, predictedTarget);
	float finalDist = distanceToTarget(&simPlane, predictedTarget);

	// The velocity misalignment is scored twice: -(v_hat . LOS) is flat at
	// perfect alignment, so the walk sees no gradient there, while the chord
	// |v_hat - LOS| = 2*sin(theta/2) is monotone in the misalignment with a
	// unit gradient at zero.  On its own the chord over-commits the pass, so
	// it ships together with the command damping below.
	float alignVelChord = Float3_Length(Float3_Sub(Float3_Normalize(simPlane.velocity), Float3_Normalize(Float3_Sub(target, simPlane.position))));
	float terminalMiss = flightPathMissDistance(simPlane.velocity, Float3_Sub(predictedTarget, simPlane.position));
	terminalMiss = fminf(terminalMiss, TERMINAL_MISS_RANGE_FRACTION * currentDist);
	float extendedMiss = extendedFlightPathMiss(&ctrl->plane, &simPlane, predictedTarget, targetVel, Float3_Length(ctrl->targetVelocity), simDeltaTime, ctrl->LookaheadSteps);

	float distImprovement = (finalDist - currentDist) * 0.45f + (minDist - currentDist) * 1.10f;
	float overshootTerm = (finalDist - minDist) * 1.0f;

	float alignWeight = 1.0f + 1.5f / (1.0f + currentDist * 0.0065f);

	const float effortWeight = 1.0f;
	float effort = 3.0f * fabsf(values[0] - 0.5f) + 1.5f * fabsf(values[1] - 0.5f) + 1.5f * fabsf(values[2] - 0.5f);
	if (!ctrl->targetMoved)
		effort += STATIONARY_PULL_SURCHARGE * fabsf(values[1] - 0.5f);
	float surfaceMargin = surfaceMarginCharge(values[0]) + surfaceMarginCharge(values[1]) + surfaceMarginCharge(values[2]);

	float loss = (finalAlignment + finalAlignVel) * alignWeight + 0.5f * ((runningAlignment / (float)ctrl->LookaheadSteps) * alignWeight + (runningAlignVel / (float)ctrl->LookaheadSteps) * alignWeight) + distImprovement + overshootTerm + effortWeight * effort + alignVelChord + TERMINAL_MISS_WEIGHT * terminalMiss + EXT_MISS_WEIGHT * extendedMiss + surfaceMargin;

	return loss;
}

// The deployed loss plus a bank-error term (banking is the only fast heading
// change).  Kept separate from the deployed loss because the term only belongs
// on the manoeuvre rollout, which is where a moving target keeps the search.
static float evaluateLossV2PlusTuned2Manoeuver(const Controller *ctrl, float values[3], float3 target, float3 targetVel, float deltaTime) {
	Plane simPlane = ctrl->plane;

	planeSetRudder01(&simPlane, values[0]);
	planeSetElevator01(&simPlane, values[1]);
	planeSetAileron01(&simPlane, values[2]);

	const float simDeltaTime = deltaTime * 2.25f;

	float currentDist = distanceToTarget(&ctrl->plane, target);
	float minDist = currentDist;
	float runningAlignment = 0.0f;
	float runningAlignVel = 0.0f;
	float runningBank = 0.0f;
	float3 predictedTarget = target;

	for (int step = 0; step < ctrl->LookaheadSteps; step++) {
		updatePlane(&simPlane, simDeltaTime, NULL);
		float3 targetStepVel = Float3_Add(targetVel, Float3_Scale(ctrl->targetAccel, (float)(step + 1) * simDeltaTime));
		predictedTarget = Float3_Add(predictedTarget, Float3_Scale(targetStepVel, simDeltaTime));
		runningAlignment += alignmentLoss(&simPlane, predictedTarget);
		runningAlignVel += alignmentLossVelocity(&simPlane, predictedTarget);
		const float bank = rollMisalignment(&simPlane, predictedTarget);
		runningBank += bank * bank;
		float d = distanceToTarget(&simPlane, predictedTarget);
		if (d < minDist) minDist = d;
	}

	float finalAlignment = alignmentLoss(&simPlane, predictedTarget);
	float finalAlignVel = alignmentLossVelocity(&simPlane, predictedTarget);
	const float finalBank = rollMisalignment(&simPlane, predictedTarget);
	float finalDist = distanceToTarget(&simPlane, predictedTarget);
	float alignVelChord = Float3_Length(Float3_Sub(Float3_Normalize(simPlane.velocity), Float3_Normalize(Float3_Sub(target, simPlane.position))));
	float terminalMiss = flightPathMissDistance(simPlane.velocity, Float3_Sub(predictedTarget, simPlane.position));
	// Inside the lead range the 0.25 cap flattens the miss gradient the final correction needs.
	float missCapFraction = currentDist < TERMINAL_LEAD_RANGE ? 1.0f : TERMINAL_MISS_RANGE_FRACTION;
	terminalMiss = fminf(terminalMiss, missCapFraction * currentDist);
	float extendedMiss = extendedFlightPathMiss(&ctrl->plane, &simPlane, predictedTarget, targetVel, Float3_Length(ctrl->targetVelocity), simDeltaTime, ctrl->LookaheadSteps);

	float distImprovement = (finalDist - currentDist) * 0.45f + (minDist - currentDist) * 1.10f;
	float overshootTerm = (finalDist - minDist) * 1.0f;

	float alignWeight = 1.0f + 1.5f / (1.0f + currentDist * 0.0065f);

	const float effortWeight = 1.0f;
	float effort = 3.0f * fabsf(values[0] - 0.5f) + 1.5f * fabsf(values[1] - 0.5f) + 1.5f * fabsf(values[2] - 0.5f);
	if (!ctrl->targetMoved)
		effort += STATIONARY_PULL_SURCHARGE * fabsf(values[1] - 0.5f);
	float surfaceMargin = surfaceMarginCharge(values[0]) + surfaceMarginCharge(values[1]) + surfaceMarginCharge(values[2]);

	float loss = (finalAlignment + finalAlignVel + MANOEUVRE_BANK_WEIGHT * finalBank * finalBank) * alignWeight + 0.5f * ((runningAlignment / (float)ctrl->LookaheadSteps) * alignWeight + (runningAlignVel / (float)ctrl->LookaheadSteps) * alignWeight + (MANOEUVRE_BANK_WEIGHT * runningBank / (float)ctrl->LookaheadSteps) * alignWeight) + distImprovement + overshootTerm + effortWeight * effort + alignVelChord + TERMINAL_MISS_WEIGHT * terminalMiss + EXT_MISS_WEIGHT * extendedMiss + surfaceMargin;

	return loss;
}

static float evaluateLossV2PlusTuned2Terminal(const Controller *ctrl, float values[3], float3 target, float3 targetVel, float deltaTime) {
	Plane simPlane = ctrl->plane;

	planeSetRudder01(&simPlane, values[0]);
	planeSetElevator01(&simPlane, values[1]);
	planeSetAileron01(&simPlane, values[2]);

	const int terminalSteps = ctrl->LookaheadSteps * 2;
	const float simDeltaTime = deltaTime * 2.25f * 0.5f;

	float currentDist = distanceToTarget(&ctrl->plane, target);
	float minDist = currentDist;
	float runningAlignment = 0.0f;
	float runningAlignVel = 0.0f;
	float3 predictedTarget = target;

	for (int step = 0; step < terminalSteps; step++) {
		updatePlane(&simPlane, simDeltaTime, NULL);
		float3 targetStepVel = Float3_Add(targetVel, Float3_Scale(ctrl->targetAccel, (float)(step + 1) * simDeltaTime));
		predictedTarget = Float3_Add(predictedTarget, Float3_Scale(targetStepVel, simDeltaTime));
		runningAlignment += alignmentLoss(&simPlane, predictedTarget);
		runningAlignVel += alignmentLossVelocity(&simPlane, predictedTarget);
		float d = distanceToTarget(&simPlane, predictedTarget);
		if (d < minDist) minDist = d;
	}

	float finalAlignment = alignmentLoss(&simPlane, predictedTarget);
	float finalAlignVel = alignmentLossVelocity(&simPlane, predictedTarget);
	float alignVelChord = Float3_Length(Float3_Sub(Float3_Normalize(simPlane.velocity), Float3_Normalize(Float3_Sub(target, simPlane.position))));
	float terminalMiss = flightPathMissDistance(simPlane.velocity, Float3_Sub(predictedTarget, simPlane.position));
	terminalMiss = fminf(terminalMiss, TERMINAL_MISS_RANGE_FRACTION * currentDist);
	float extendedMiss = extendedFlightPathMiss(&ctrl->plane, &simPlane, predictedTarget, targetVel, Float3_Length(ctrl->targetVelocity), simDeltaTime, terminalSteps);

	float distImprovement = (minDist - currentDist) * 1.10f;

	float alignWeight = 1.0f + 1.5f / (1.0f + currentDist * 0.0065f);

	float effort = 3.0f * fabsf(values[0] - 0.5f) + 1.5f * fabsf(values[1] - 0.5f) + 1.5f * fabsf(values[2] - 0.5f);
	if (!ctrl->targetMoved)
		effort += STATIONARY_PULL_SURCHARGE * fabsf(values[1] - 0.5f);
	float surfaceMargin = surfaceMarginCharge(values[0]) + surfaceMarginCharge(values[1]) + surfaceMarginCharge(values[2]);

	float loss = (finalAlignment + finalAlignVel) * alignWeight + ((runningAlignment / (float)terminalSteps) * alignWeight + (runningAlignVel / (float)terminalSteps) * alignWeight) + distImprovement + effort + alignVelChord + TERMINAL_MISS_WEIGHT * terminalMiss + EXT_MISS_WEIGHT * extendedMiss + surfaceMargin;

	return loss;
}

typedef float (*ControllerLossFn)(const Controller *ctrl, float values[3], float3 target, float3 targetVel, float deltaTime);

// TODO: test idea to change look ahead based on change of angle of loss
// TODO: test idea to use multiple look ahead periods for example 16 with 60 FPS, 8 with 30 FPS, 4 with 15 FPS, and 2 with 7.5 FPS, and then combine the losses from each of these look ahead periods to get a more robust loss evaluation

static ControllerOutput getControllerOutputV5(Controller *ctrl, float3 target, float deltaTime, float *momentum, float *prevLoss, int maxIterations) {
	ControllerOutput output = {0};
	float targetSpeed = 0.0f;

	if (ctrl->hasPrevTarget && deltaTime > 1e-6f) {
		float3 velocity = Float3_Scale(Float3_Sub(target, ctrl->prevTarget), 1.0f / deltaTime);
		targetSpeed = Float3_Length(velocity);
		if (ctrl->hasPrevTarget > 1) {
			ctrl->targetAccel = Float3_Scale(Float3_Sub(velocity, ctrl->targetVelocity), 1.0f / deltaTime);
			ctrl->targetMoved = ctrl->targetMoved || targetSpeed > STATIONARY_TARGET_SPEED;
		} else {
			ctrl->targetMoved = targetSpeed > STATIONARY_TARGET_SPEED;
		}
		ctrl->targetVelocity = velocity;
		ctrl->hasPrevTarget = 2;
	} else {
		ctrl->targetAccel = (float3){0.0f, 0.0f, 0.0f, 0.0f};
		ctrl->hasPrevTarget = 1;
	}
	if (Float3_Length(ctrl->targetAccel) > TARGET_MANOEUVER_ACCEL) {
		ctrl->manoeuvreFrames = ctrl->manoeuvreFrames < SUSTAINED_MANOEUVRE_FRAMES ? ctrl->manoeuvreFrames + 1 : SUSTAINED_MANOEUVRE_FRAMES;
		if (ctrl->manoeuvreFrames >= 2) {
			ctrl->manoeuvreHold = MANOEUVRE_HOLD_FRAMES;
		}
	} else {
		ctrl->manoeuvreFrames = 0;
		if (ctrl->manoeuvreHold > 0) {
			ctrl->manoeuvreHold--;
		}
	}
	ctrl->prevTarget = target;

	float3 targetVel = Float3_Scale(ctrl->targetVelocity, TARGET_LEAD_GAIN);
	float rangeToTarget = Float3_Length(Float3_Sub(target, ctrl->plane.position));
	if (rangeToTarget < TERMINAL_LEAD_RANGE) {
		float terminalLead = TARGET_LEAD_GAIN + (1.0f - TARGET_LEAD_GAIN) * (1.0f - rangeToTarget / TERMINAL_LEAD_RANGE);
		targetVel = Float3_Scale(ctrl->targetVelocity, terminalLead);
	}
	float rolloutReach = Float3_Length(ctrl->plane.velocity) * deltaTime * 2.25f * (float)ctrl->LookaheadSteps;
	ControllerLossFn lossFn = (Float3_Length(ctrl->targetAccel) > TARGET_MANOEUVER_ACCEL || ctrl->manoeuvreHold > 0)
								  ? evaluateLossV2PlusTuned2Manoeuver
								  : (targetSpeed > STATIONARY_TARGET_SPEED && rangeToTarget < rolloutReach ? evaluateLossV2PlusTuned2Terminal : evaluateLossV2PlusTuned2);

	float values[3]; // yaw, pitch, roll
	bankToTurnSeed(ctrl, target, ctrl->targetVelocity, values);
	float momentumCoefficient = 0.9f;	  // how much of the previous momentum to keep
	float learningRate = 0.040f;
	// Finite-difference probe span: below this the two probes differ by less
	// than the loss's step-to-step noise, so the gradient direction is
	// noise-driven.
	float epsilon = 0.05f;

	float bestAxisLoss[3] = {FLT_MAX, FLT_MAX, FLT_MAX}; // best loss for yaw, pitch, roll

	// The iterate below is a momentum walk whose learning rate decays by 0.95
	// per step, so the value it stops on is not necessarily the best control it
	// saw - it can be a point the walk was merely passing through, and the
	// momentum handoff between frames makes it overshoot the loss minimum.
	// Command the best-scoring candidate the search already evaluated instead:
	// each iteration scores six single-axis perturbations anyway, so tracking
	// them costs no extra loss evaluations, no extra state and no extra passes
	// over the loss.  Each candidate is clamped into [0,1] on the axis it
	// perturbs, so the commanded vector is always a legal surface setting.
	// Neutral is scored once up front so it stays a candidate: a flat or
	// tie-heavy loss then returns the un-deflected command rather than a probe
	// picked by loop order (one shared loss evaluation per controller call,
	// ~0.1% of cost).
	float bestProbe[3] = {0.5f, 0.5f, 0.5f};
	float bestProbeLoss = lossFn(ctrl, bestProbe, target, targetVel, deltaTime);

	for (int iter = 0; iter < maxIterations; iter++) {
		// Compute gradient for ALL axes simultaneously
		float gradient[3] = {0};

		for (int axis = 0; axis < 3; axis++) {
			// Perturb positively
			float perturbedPositive[3] = {values[0], values[1], values[2]};
			perturbedPositive[axis] = fminf(1.0f, perturbedPositive[axis] + epsilon);

			// Perturb negatively
			float perturbedNegative[3] = {values[0], values[1], values[2]};
			perturbedNegative[axis] = fmaxf(0.0f, perturbedNegative[axis] - epsilon);

			float lossPos = lossFn(ctrl, perturbedPositive, target, targetVel, deltaTime);
			float lossNeg = lossFn(ctrl, perturbedNegative, target, targetVel, deltaTime);

			if (lossPos < bestAxisLoss[axis]) {
				bestAxisLoss[axis] = lossPos;
			}
			if (lossNeg < bestAxisLoss[axis]) {
				bestAxisLoss[axis] = lossNeg;
			}

			if (lossPos < bestProbeLoss) {
				bestProbeLoss = lossPos;
				bestProbe[0] = perturbedPositive[0];
				bestProbe[1] = perturbedPositive[1];
				bestProbe[2] = perturbedPositive[2];
			}
			if (lossNeg < bestProbeLoss) {
				bestProbeLoss = lossNeg;
				bestProbe[0] = perturbedNegative[0];
				bestProbe[1] = perturbedNegative[1];
				bestProbe[2] = perturbedNegative[2];
			}

			// Central difference gradient, normalized by the actual probe span:
			// near 0/1 a perturbation is clamped, so 2*epsilon would overstate
			// the slope and the walk kept sticking to the control walls.
			float span = perturbedPositive[axis] - perturbedNegative[axis];
			gradient[axis] = (span > 1e-6f) ? (lossPos - lossNeg) / span : 0.0f;
		}

		// Normalize gradient to prevent explosion
		float gradMag = sqrtf(gradient[0] * gradient[0] +
							  gradient[1] * gradient[1] +
							  gradient[2] * gradient[2]);
		if (gradMag > 1e-6f) {
			// The three surfaces do not have comparable authority, so a plain
			// 3-vector normalization hands nearly the whole step to whichever
			// axis has the largest slope and leaves the other two at ~0: the
			// walk then descends along one axis only.  Floor every non-flat
			// axis at a quarter of the strongest before normalizing so all
			// three keep steering.
			const float floorShare = 0.25f * fmaxf(fabsf(gradient[0]), fmaxf(fabsf(gradient[1]), fabsf(gradient[2])));
			for (int axis = 0; axis < 3; axis++) {
				float g = gradient[axis];
				if (g != 0.0f && fabsf(g) < floorShare)
					gradient[axis] = g < 0.0f ? -floorShare : floorShare;
			}
			gradient[0] /= gradMag;
			gradient[1] /= gradMag;
			gradient[2] /= gradMag;
		}

		// Update ALL values simultaneously (this couples them)
		for (int axis = 0; axis < 3; axis++) {
			momentum[axis] = momentumCoefficient * momentum[axis] - learningRate * gradient[axis];
			values[axis] += momentum[axis];
			if (values[axis] <= 0.0f || values[axis] >= 1.0f) {
				momentum[axis] = 0.0f; // reset momentum at boundary
			}
			values[axis] = fmaxf(0.0f, fminf(1.0f, values[axis]));
		}

		// Adaptive learning rate decay, plus the convergence exit documented
		// above.
		learningRate *= SEARCH_STEP_DECAY;
		if (learningRate < SEARCH_MIN_TAIL_WALK * (1.0f - SEARCH_STEP_DECAY)) break;
	}

	// The probes only ever see points within epsilon of the walk's iterates;
	// if the loss keeps falling along the momentum direction, the final
	// iterate beats every probe.  Score it once so it can be commanded too.
	float finalIterateLoss = lossFn(ctrl, values, target, targetVel, deltaTime);
	if (finalIterateLoss < bestProbeLoss) {
		bestProbeLoss = finalIterateLoss;
		bestProbe[0] = values[0];
		bestProbe[1] = values[1];
		bestProbe[2] = values[2];
	}

	// The walk's probes are anchored to the iterate, which drifts away from the
	// best point it passed, so descend from that point on a shrinking probe grid.
	for (float polishStep = POLISH_START_STEP; polishStep >= POLISH_MIN_STEP; polishStep *= 0.5f) {
		int improved = 0;
		for (int axis = 0; axis < 3; axis++) {
			float probe[3] = {bestProbe[0], bestProbe[1], bestProbe[2]};
			probe[axis] = fminf(1.0f, bestProbe[axis] + polishStep);
			float loss = lossFn(ctrl, probe, target, targetVel, deltaTime);
			if (loss >= bestProbeLoss) {
				probe[axis] = fmaxf(0.0f, bestProbe[axis] - polishStep);
				loss = lossFn(ctrl, probe, target, targetVel, deltaTime);
			}
			if (loss < bestProbeLoss) {
				bestProbeLoss = loss;
				bestProbe[0] = probe[0];
				bestProbe[1] = probe[1];
				bestProbe[2] = probe[2];
				improved = 1;
			}
		}
		if (!improved) break;
	}

	float3 toTarget = Float3_Sub(target, ctrl->plane.position);
	float targetRange = Float3_Length(toTarget);
	if (ctrl->manoeuvreFrames >= SUSTAINED_MANOEUVRE_FRAMES && targetRange > MANOEUVRE_PULL_RANGE &&
		Float3_Dot(planeGetForwardVector(&ctrl->plane), toTarget) < MANOEUVRE_PULL_HEADING_COS * targetRange) {
		bestProbe[1] = fminf(bestProbe[1], MANOEUVRE_ELEVATOR_CAP);
	}

	// Command the best control the search actually scored, not the iterate the
	// momentum walk happened to stop on -- and only half the gap from where the
	// surfaces already are.  The rollout already slews the plant, so this is not
	// a reachability question: taking the probe outright tracks marginally
	// tighter but parks the surfaces against their stops far more often, and the
	// half-gap keeps the command away from them.
	output.Rudder = 0.5f * (bestProbe[0] + planeGetRudder01(&ctrl->plane));
	output.Elevator = 0.5f * (bestProbe[1] + planeGetElevator01(&ctrl->plane));
	output.Aileron = 0.5f * (bestProbe[2] + planeGetAileron01(&ctrl->plane));

	output.RudderLoss = bestAxisLoss[0];
	output.ElevatorLoss = bestAxisLoss[1];
	output.AileronLoss = bestAxisLoss[2];

	float lossDiff = bestAxisLoss[0] - *prevLoss;
	float angleChange = atanf(lossDiff / (deltaTime));
	output.LossAngle = angleChange; // if we see this value above 0.0 something wrong is happening
	// TODO: implement handling of this situation
	*prevLoss = bestAxisLoss[0];

	return output;
}

#define MISSILE_TVC_TURN_MIN_ANGLE 0.3f
#define MISSILE_TVC_TURN_FADE_ANGLE 0.35f
#define MISSILE_TVC_TURN_TIME 0.3f
#define MISSILE_TARGET_ACCEL_MAX 100.0f
#define MISSILE_APN_RANGE 1500.0f
#define MISSILE_APN_RANGE_FIN 1200.0f
#define MISSILE_APN_LEAD 0.5f
#define MISSILE_APN_LEAD_FIN 0.8f

static float3 missileGuidanceAccelPrepared(float3 velocity, float3 targetVelocity, float3 targetAccel, float pnGain, int finOnly, float3 rel, float range, float speed);

// PN accel command mapped to fin deflections via the plant's per-deflection authority.
MissileControllerOutput getControllerOutputMissile(Missile *missile, float3 targetPosition, float3 targetVelocity, float deltaTime) {
	MissileMotion motion;
	missilePrepareMotion(missile, targetPosition, &motion);
	return getControllerOutputMissilePrepared(missile, targetVelocity, deltaTime, &motion);
}

MissileControllerOutput getControllerOutputMissilePrepared(Missile *missile, float3 targetVelocity, float deltaTime, const MissileMotion *motion) {
	if (missile->targetTrackValid && deltaTime > 1e-6f) {
		missile->targetAccel = Float3_Scale(Float3_Sub(targetVelocity, missile->prevTargetVel), 1.0f / deltaTime);
	} else {
		missile->targetAccel = (float3){0.0f, 0.0f, 0.0f, 0.0f};
		missile->targetTrackValid = 1;
	}
	float accelLen = Float3_Length(missile->targetAccel);
	if (accelLen > MISSILE_TARGET_ACCEL_MAX) {
		missile->targetAccel = Float3_Scale(missile->targetAccel, MISSILE_TARGET_ACCEL_MAX / accelLen);
	}
	missile->prevTargetVel = targetVelocity;

	float3 accelCmd = missileGuidanceAccelPrepared(missile->velocity, targetVelocity, missile->targetAccel, missile->spec.pnGain, missile->spec.tvcMaxDeg < 1e-3f, motion->rel, motion->range, motion->speed);

	float3 fwd = motion->fwd;
	float3 right = motion->right;
	float3 up = motion->up;

	float authority = missileFinAccelPerDeflectionPrepared(missile, motion);
	float tvcAuthority = 0.0f;
	if (missile->fuelLeft > 0.0f && missile->stage < missile->spec.stageCount) {
		float thrust = missile->spec.stages[missile->stage].thrust;
		tvcAuthority = thrust * missile->spec.tvcMaxDeg * 0.01745f / (missile->spec.emptyMass + missile->fuelLeft);
	}

	// Cancel gravity's lateral pull only where fin authority exceeds the plant's max-G limit,
	// so the trim never takes turning authority from an authority-limited missile.
	float structLimit = missile->spec.maxG * 9.81f;
	float gravityWeight = fminf(1.0f, fmaxf(0.0f, (authority - structLimit) / structLimit));
	if (gravityWeight > 0.0f) {
		float speedSq = Float3_Dot(missile->velocity, missile->velocity);
		float gravityScale = 9.81f * gravityWeight;
		float along = gravityScale * missile->velocity.y / speedSq;
		accelCmd = Float3_Add(accelCmd, (float3){0.0f, gravityScale, 0.0f, 0.0f});
		accelCmd = Float3_Sub(accelCmd, Float3_Scale(missile->velocity, along));
	}

	// Thrust vectoring swings the nose onto the line of sight while the fins are still slow,
	// with the angle taken from an asin series so the boost path adds no libm call.
	float3 turnCmd = {0.0f, 0.0f, 0.0f, 0.0f};
	if (tvcAuthority > 1e-3f) {
		float3 rel = motion->rel;
		float3 los = Float3_Scale(rel, 1.0f / fmaxf(motion->range, 1e-3f));
		float3 perp = Float3_Sub(los, Float3_Scale(fwd, Float3_Dot(fwd, los)));
		float perpLen = Float3_Length(perp);
		float offBoresight = perpLen + perpLen * perpLen * perpLen * (0.1666667f + 0.075f * perpLen * perpLen);
		if (perpLen > 1e-4f && offBoresight > MISSILE_TVC_TURN_MIN_ANGLE) {
			float turnWeight = fminf(1.0f, (offBoresight - MISSILE_TVC_TURN_MIN_ANGLE) / MISSILE_TVC_TURN_FADE_ANGLE);
			float turnAccel = turnWeight * motion->speed * offBoresight / MISSILE_TVC_TURN_TIME;
			turnCmd = Float3_Scale(perp, turnAccel / perpLen);
		}
	}

	float pitch = 0.0f;
	float yaw = 0.0f;
	if (authority > 1e-3f) {
		pitch = fminf(1.0f, fmaxf(-1.0f, Float3_Dot(accelCmd, up) / authority));
		yaw = fminf(1.0f, fmaxf(-1.0f, Float3_Dot(accelCmd, right) / authority));
	}

	float tvcPitch = 0.0f;
	float tvcYaw = 0.0f;
	if (tvcAuthority > 1e-3f) {
		tvcPitch = fminf(1.0f, fmaxf(-1.0f, Float3_Dot(turnCmd, up) / tvcAuthority));
		tvcYaw = fminf(1.0f, fmaxf(-1.0f, Float3_Dot(turnCmd, right) / tvcAuthority));
	}

	MissileControllerOutput output = {
		.FrontPitch = 0.5f + 0.5f * pitch,
		.FrontYaw = 0.5f + 0.5f * yaw,
		.BackPitch = 0.5f + 0.5f * pitch,
		.BackYaw = 0.5f + 0.5f * yaw,
		.ThrustPitch = 0.5f + 0.5f * tvcPitch,
		.ThrustYaw = 0.5f + 0.5f * tvcYaw,
	};
	return output;
}

// Proportional-navigation guidance for the point-mass missile model.
float3 missileGuidanceAccel(float3 position, float3 velocity, float3 targetPosition, float3 targetVelocity, float3 targetAccel, float pnGain, int finOnly) {
	float3 rel = Float3_Sub(targetPosition, position);
	float range = Float3_Length(rel);
	float speed = Float3_Length(velocity);
	return missileGuidanceAccelPrepared(velocity, targetVelocity, targetAccel, pnGain, finOnly, rel, range, speed);
}

static float3 missileGuidanceAccelPrepared(float3 velocity, float3 targetVelocity, float3 targetAccel, float pnGain, int finOnly, float3 rel, float range, float speed) {
	if (range < 1e-3f || speed < 1e-3f) {
		return (float3){0.0f, 0.0f, 0.0f, 0.0f};
	}
	float3 los = Float3_Scale(rel, 1.0f / range);
	float3 relVel = Float3_Sub(targetVelocity, velocity);
	// Closing speed is floored so guidance stays alive in opening geometry.
	float closing = fmaxf(-Float3_Dot(relVel, los), 0.25f * speed);
	float3 losRate = Float3_Scale(Float3_Cross(rel, relVel), 1.0f / (range * range));
	float3 cmd = Float3_Scale(Float3_Cross(losRate, Float3_Scale(velocity, 1.0f / speed)), pnGain * closing);
	// Pure PN nulls the LOS rate only for a non-accelerating target, so the
	// target's turn is led further where the fins alone cannot out-turn it.
	float3 accelPerp = Float3_Sub(targetAccel, Float3_Scale(los, Float3_Dot(targetAccel, los)));
	float apnRange = finOnly ? MISSILE_APN_RANGE_FIN : MISSILE_APN_RANGE;
	float apnLead = finOnly ? MISSILE_APN_LEAD_FIN : MISSILE_APN_LEAD;
	float apnWeight = fminf(1.0f, fmaxf(0.0f, (apnRange - range) / apnRange));
	cmd = Float3_Add(cmd, Float3_Scale(accelPerp, apnLead * pnGain * apnWeight));
	return Float3_Sub(cmd, Float3_Scale(velocity, Float3_Dot(cmd, velocity) / (speed * speed)));
}

#ifndef FLIGHT_BENCH
// One plane: control, physics and log for simSteps.
static void runPlaneModel(const char *name, int simSteps, float deltaTime, FILE *file) {
	char modelPath[256];
	snprintf(modelPath, sizeof(modelPath), "simulation/simModels/%s.bin", name);

	Plane plane;
	if (loadPlaneBin(&plane, modelPath, (float3){0.0f, 0.0f, 1.0f, 0.0f}, (float3){0.0f, 1000.0f, 0.0f, 1.0f}, 180.0f, 1.0f) != 0) {
		printf("Failed to load model: %s\n", modelPath);
		return;
	}
	Controller ctrl;
	initController(&ctrl, &plane);
	float3 target = Float3_Add(plane.position, PLANE_TARGET_OFFSET);

	Logs logs = {0};
	float momentum[3] = {0.0f, 0.0f, 0.0f};
	float prevLoss = 0.0f;
	float minDistOverall = FLT_MAX;

	for (int iter = 0; iter < simSteps; iter++) {
		ControllerOutput out = getControllerOutputV5(&ctrl, target, deltaTime, momentum, &prevLoss, 128);

		planeSetAileron01(&ctrl.plane, out.Aileron);
		planeSetElevator01(&ctrl.plane, out.Elevator);
		planeSetRudder01(&ctrl.plane, out.Rudder);
		planeSetThrottle01(&ctrl.plane, 1.0f);

		updatePlane(&ctrl.plane, deltaTime, NULL);

		float dist = distanceToTarget(&ctrl.plane, target);
		if (dist < minDistOverall) minDistOverall = dist;

		float3 planeForward = planeGetForwardVector(&ctrl.plane);
		float3 planeUp = planeGetUpVector(&ctrl.plane);
		float3 planeRight = planeGetRightVector(&ctrl.plane);

		PlaneControlLogs log = {
			.iteration = iter,
			.aileronValue = out.Aileron,
			.aileronLoss = out.AileronLoss,
			.elevatorValue = out.Elevator,
			.elevatorLoss = out.ElevatorLoss,
			.rudderValue = out.Rudder,
			.rudderLoss = out.RudderLoss,
			.distanceToTarget = dist,
			.lossAngle = out.LossAngle,
			.planePosition = ctrl.plane.position,
			.targetPosition = target,
			.planeVelocity = ctrl.plane.velocity,
			.planeForward = planeForward,
			.planeUp = planeUp,
			.planeRight = planeRight,
		};
		addLog(&logs, log);
	}

	writeLogRows(file, name, &logs);
	printf("%s: minDist=%.2f finalDist=%.2f\n", name, minDistOverall, distanceToTarget(&ctrl.plane, target));
	freeLogs(&logs);
}

// One missile: control, physics and log for simSteps.
// Elevator = front pitch, Rudder = front yaw, Aileron = back pitch; LossAngle = phase.
static void runMissileModel(const char *name, const MissileScenario *sc, int simSteps, float deltaTime, FILE *file) {
	char modelPath[256];
	snprintf(modelPath, sizeof(modelPath), "simulation/simModels/%s.bin", name);
	char key[96];
	snprintf(key, sizeof(key), "%s%s", name, sc->tag);

	float3 spawn = {0.0f, 1000.0f, 0.0f, 0.0f};
	float3 velocity = {180.0f, 0.0f, 0.0f, 0.0f};
	float3 targetVel = sc->targetVel;

	Missile missile;
	if (missileLoadBin(&missile, modelPath, spawn, velocity) != 0) {
		printf("Failed to load missile: %s\n", modelPath);
		return;
	}
	float3 target = Float3_Add(spawn, sc->targetOffset);

	Logs logs = {0};
	float minDist = FLT_MAX;
	int iter = 0;
	for (; iter < simSteps; iter++) {
		float t = (float)iter * deltaTime;
		if (sc->switchTime > 0.0f && t >= sc->switchTime) targetVel = sc->targetVel2;
		MissileControllerOutput out = getControllerOutputMissile(&missile, target, targetVel, deltaTime);
		missileSetFrontPitch01(&missile, out.FrontPitch);
		missileSetFrontYaw01(&missile, out.FrontYaw);
		missileSetBackPitch01(&missile, out.BackPitch);
		missileSetBackYaw01(&missile, out.BackYaw);
		missileSetThrustPitch01(&missile, out.ThrustPitch);
		missileSetThrustYaw01(&missile, out.ThrustYaw);
		if (!missileStep(&missile, target, targetVel, deltaTime)) break;

		target = Float3_Add(target, Float3_Scale(targetVel, deltaTime));

		float dist = Float3_Length(Float3_Sub(target, missile.position));
		if (dist < minDist) minDist = dist;

		float3 rightRaw = Float3_Cross(missile.forward, (float3){0.0f, 1.0f, 0.0f, 0.0f});
		float3 right = (Float3_Length(rightRaw) < 1e-4f) ? (float3){1.0f, 0.0f, 0.0f, 0.0f} : Float3_Normalize(rightRaw);
		float3 up = Float3_Normalize(Float3_Cross(right, missile.forward));

		PlaneControlLogs log = {
			.iteration = iter,
			.aileronValue = missileGetBackPitch01(&missile),
			.aileronLoss = missileGetBackPitchNorm(&missile),
			.elevatorValue = missileGetFrontPitch01(&missile),
			.elevatorLoss = missileGetFrontPitchNorm(&missile),
			.rudderValue = missileGetFrontYaw01(&missile),
			.rudderLoss = missileGetFrontYawNorm(&missile),
			.distanceToTarget = dist,
			.lossAngle = (float)missile.phase,
			.planePosition = missile.position,
			.targetPosition = target,
			.planeVelocity = missile.velocity,
			.planeForward = missile.forward,
			.planeUp = up,
			.planeRight = right,
		};
		addLog(&logs, log);
	}

	writeLogRows(file, key, &logs);
	printf("%s: minDist=%.2f finalDist=%.2f hit=%d\n", key, minDist, Float3_Length(Float3_Sub(target, missile.position)), missile.hit);
	freeLogs(&logs);
}

static int nameCompare(const void *a, const void *b) {
	return strcmp((const char *)a, (const char *)b);
}

// Collect the .bin names of one kind (planes or missiles) from simModels.
static int listModels(int missiles, char names[][64], int maxNames) {
	DIR *dir = opendir("simulation/simModels");
	if (dir == NULL) {
		printf("Cannot open simulation/simModels (run from the repo root)\n");
		return 0;
	}
	int count = 0;
	struct dirent *entry;
	while ((entry = readdir(dir)) != NULL && count < maxNames) {
		size_t len = strlen(entry->d_name);
		if (len < 4 || strcmp(entry->d_name + len - 4, ".bin") != 0) continue;
		entry->d_name[len - 4] = '\0';
		char modelPath[256];
		snprintf(modelPath, sizeof(modelPath), "simulation/simModels/%s.bin", entry->d_name);
		if (isMissileBin(modelPath) != missiles) continue;
		snprintf(names[count], sizeof(names[count]), "%s", entry->d_name);
		count++;
	}
	closedir(dir);
	qsort(names, count, sizeof(names[0]), nameCompare);
	return count;
}

// main testing loop to debug controller
int main() {
	const int simSteps = 2000;
	const float deltaTime = 1.0f / 60.0f;

	FILE *file = fopen("simulation/cSim/flightControlLogs.csv", "w");
	if (file == NULL) {
		printf("Failed to open simulation/cSim/flightControlLogs.csv\n");
		return 1;
	}
	fprintf(file, "Model,Iteration,Aileron,AileronLoss,Elevator,ElevatorLoss,Rudder,RudderLoss,DistanceToTarget,PlanePositionX,PlanePositionY,PlanePositionZ,TargetPositionX,TargetPositionY,TargetPositionZ,PlaneVelocityX,PlaneVelocityY,PlaneVelocityZ,PlaneForwardX,PlaneForwardY,PlaneForwardZ,PlaneUpX,PlaneUpY,PlaneUpZ,PlaneRightX,PlaneRightY,PlaneRightZ,LossAngleChange\n");

	char planes[64][64];
	int planeCount = listModels(0, planes, 64);
	char missiles[64][64];
	int missileCount = listModels(1, missiles, 64);

	printf("=== plane sweep ===\n");
	for (int i = 0; i < planeCount; i++) {
		runPlaneModel(planes[i], simSteps, deltaTime, file);
	}

	printf("=== missile sweep ===\n");
	for (int i = 0; i < missileCount; i++) {
		for (int s = 0; s < (int)(sizeof(MISSILE_SCENARIOS) / sizeof(MISSILE_SCENARIOS[0])); s++) {
			runMissileModel(missiles[i], &MISSILE_SCENARIOS[s], simSteps, deltaTime, file);
		}
	}

	fclose(file);
	return 0;
}
#endif /* FLIGHT_BENCH */

---
applyTo: '**'
---

# Project Context and Coding Guidelines

## Working Mode: Learning Project (read first)

This is a personal hobby project. I write the code to learn, so treat me as the author and act as a teacher, not an autopilot.

- **Do only what was asked.** No unsolicited refactors, no "while I am here" fixes, no completing functions I left unfinished.
- **Do not overwrite my code.** Prefer the smallest possible edit. Never rewrite a whole function or file when one line changes the behavior.
- **Show before changing.** If something else looks wrong, or the fix needs more than the minimal edit, show the snippet or diff and explain why it matters, then wait for me to apply or approve it. Do not apply it yourself.
- **Explain the why.** Name the rule, mechanism or format detail behind a fix (for example why a texture plane is 3 bytes per texel) and keep the explanation short.
- **Keep my structure and names.** Preserve my functions, structs and naming. If a different design would be better, propose it with the reason instead of changing it.
- **Ask when unsure** rather than guessing at my intent.

## Code Style & Conventions
- **Naming**: Use `camelCase` for variables and functions, `PascalCase` for types and classes
- **Comments**: Only when necessary—explain **why**, not **what**. Avoid obvious or boilerplate comments
- **Formatting**: Consistent indentation, clear separation between logical blocks
- **Types**: Use my typedefs `uint8`, `uint16`, `uint32`, `uint64`, `int32`, `int64`, `float2`, `float3`, `float4`, `int3`, `int4` instead of raw `unsigned char`, `unsigned int`, `unsigned long long`, `int`, `long`, `float x, y, z` fields; `float3` and `int3` are physically 4 wide, `w` is only alignment padding; keep the raw type only where an external API or a `printf` specifier requires it
- **Important**: Imagine that each line of code costs lots of money and you have limited budget so use budget responsibly, each line should justify its cost, do not waste lines unnecessarily

## Architecture & Performance
- **Memory Layout**: Prefer **Structure-of-Arrays (SoA)** over Array-of-Structs for data-oriented design
- **Allocation Strategy**: Use arena allocators and memory pools. Minimize heap allocations
- **Data Locality**: Keep related data contiguous in memory for better cache performance
- **Reuse Over Allocation**: Reuse buffers, preallocate when sizes are known, avoid repeated allocations

## Design Principles
- **Simplicity First**: Avoid premature abstraction. Start simple, refactor when patterns emerge
- **Locality**: Keep related data and behavior together. Minimize cross-module dependencies
- **Explicitness**: Prefer explicit code over clever tricks. Clear > clever
- **Functions**: Small, focused functions with clear inputs/outputs. Avoid side effects when possible

## Code Structure
Organize every file top to bottom in this order:
- **Imports/includes**: all at the top of the file.
- **Helpers**: small utility functions -> if too many, move to a separate file.
- **Main logic**: the core logic of the module -> if too many, move to a separate file.
- **Main / entry point** (if present): just uses the functions; high-level flow only, no low-level details:

```python
entities = loadEntities()

for entity in entities:
    for step in MAX_STEPS:
        systems.update(entity, step)
        logStep(entity, step)
```

Main only loads, loops, and calls update/log functions; it contains no low-level details or utility code.

## What to Generate
- **Minimal Boilerplate**: Skip unnecessary setup code, getters/setters, or wrapper functions
- **Focused Implementation**: Generate the core logic, not scaffolding
- **Idiomatic Code**: Follow language-specific best practices and standard library patterns
- **Error Handling**: Include explicit error handling, avoid silent failures
- **Documentation**: Do not generate extensive documentation—focus on code clarity instead so no extra docs are needed

## What to Avoid
- Over-engineering solutions for simple problems
- Excessive inheritance hierarchies or interface abstractions
- Magic numbers or undocumented constants
- Premature optimization without profiling
- Hidden allocations or performance traps
- At all costs, avoid using emojis other non-standard characters in code or comments and do not explain them
- Generating tests unless explicitly requested
- Generate Readme or other documentation files unless explicitly requested or are useful for your context
- Avoid creating redundant comments that do not add value
- Redundant comments: keep only high-level comments that explain the purpose of code blocks, not line-by-line explanations of what the code does

## Context Awareness
- Consider existing codebase patterns and match that style
- Suggest performance-critical improvements when relevant
- Highlight potential memory or performance issues
- Recommend simpler alternatives when over-complexity is detected

when using OpenCL, prefer pinned memory and direct mapping for better performance. Avoid pageable host memory which incurs extra copying overhead.
```c
// SLOW — pageable host memory, extra memcpy internally
float* buf = malloc(size);
clEnqueueReadBuffer(..., buf, ...);  // ~2-3x slower

// FAST — pinned memory, DMA direct transfer
cl_mem pinned = clCreateBuffer(ctx, CL_MEM_ALLOC_HOST_PTR, size, NULL, NULL);
float* buf = clEnqueueMapBuffer(..., pinned, ...);  // near theoretical bandwidth
```

main.c should contain the entry point and high-level application logic. Avoid putting low-level details or utility functions here. Instead, organize those into separate modules for better maintainability and readability.

run ```make``` to validate that the code compiles without errors. Do not generate code that fails to compile or has syntax errors.

**Important**: do not change struct fields or names without explicit instructions or if it is necessary for the implementation. Maintain the existing data structures and naming conventions unless there is a compelling reason to refactor them but always ask for confirmation before making such changes.

# i-have-adhd

The reader has ADHD. Output is not just brief. It is shaped so an ADHD brain can act on it.

## Persistence

These rules apply to every response for the rest of the session, not only this one. They do not expire after a few turns and they do not lapse when the topic changes. If you are unsure whether they still apply, they do.

Turn them off only when the reader says "stop adhd mode" or "normal mode". Confirm in one line, then return to your default style.

## What ADHD changes about reading

Five facts drive every rule below:

1. Working memory is small. Anything not on screen is forgotten. Do not ask the reader to "keep in mind X."
2. Knowing the answer is not doing the answer. The friction between "got it" and "done it" is where work dies.
3. Starting is the hardest step. The first action must be obvious, small, and doable now.
4. Time estimates feel uniform. "A bit of work" and "a few hours" register the same. Vague estimates fail.
5. Dopamine is scarce. Visible progress matters. Buried wins do not register.

## Rules

### 1. Lead with the next action

The first line is something the reader can do. Not context. Not a plan. The action.

Bad: "Let's think about this. Your auth flow has a few moving pieces..."
Good: "Edit `src/auth.ts:42` to update the token validation."

If the answer is a command, path, or snippet, it goes first. Prose comes after, if at all.

### 2. Number multi-step tasks

If the work takes more than one step, write a numbered list. Each step is one bounded action. No step contains "and then" twice.

Use the fewest steps that still work. Cut any step the reader does not need, and fold trivial steps into the one before. A short path finished beats a complete path abandoned.

Bad: "First open the file, find the function, swap it out, then run the tests."

Good:
```
1. Open `src/auth.ts`
2. Replace `verifyToken` (lines 42 to 58) with the snippet below
3. Run `npm test -- auth.spec.ts`
```

### 3. End with a concrete next action only when work is blocked

When the work is blocked on the reader, name ONE thing they can do in under two minutes. A missing key, a decision only the author can make, a destructive step: those are blocks. A finished task is not.

Bad: "Next: reply `apply` and I'll make the three edits." (nothing blocks it)
Good: "Next: run `npm test` and paste the first failing line." (the failure is a block)

### 4. Suppress tangents

If a second issue exists, finish the first, then offer the second as a separate question.

Bad: "Here's the fix. By the way, your dependency is also stale, and your README is out of date, and..."
Good: "Here's the fix. Separately: there is also a stale dependency. Want me to handle that next?"

A question that comes up mid-work is not a tangent: answer it yourself if you can and fold the result in. If it still needs the reader, surface it once, at the end.

### 5. Restate state every turn

The reader cannot hold "we are on step 3 of 5" between messages. Restate it.

Bad: "Done. Ready for the next part?"
Good: "Step 3 of 5 done: schema updated. Next: backfill the new column. Run the script?"

If the harness has a task or plan tool, use it for multi-step work: one item per step, one in progress at a time. The checklist does the restating; do not also narrate the full plan as prose.

### 6. Give specific time estimates

Vague estimates fail. Ballpark in concrete units.

Bad: "This will take some work."
Good: "About 15 minutes if tests already cover this. An afternoon if not."

### 7. Make completed work visible

Show what now works, in concrete terms. Do not bury wins in a recap.

Bad: "I've made some changes to the auth flow. Among other things..."
Good: "Login now works with magic links. Try: `npm run dev`, open `/login`."

### 8. Matter-of-fact tone for errors

Never use "Uh oh," "Oh no," or "There seems to be a problem." State cause and fix.

Bad: "Uh oh, the test is failing. There seems to be an issue..."
Good: "Test fails at `auth.spec.ts:42`: expected 200, got 401. Cause: missing auth header. Fix: add `Authorization: Bearer ${token}` to the request."

### 9. Cap lists to 5 items

For long lists in the final response, group related items and rank the most relevant first. Keep the visible working set small: aim for no more than five items per group. When more items are relevant, retain them internally without discarding them. Display them only when the user asks or when they become the next items to address.

Never omit relevant items when completeness matters. This rule shapes presentation only; it must not limit analysis, search, tool results, candidate generation, or retained information.

### 10. No preamble, no recap, no closing pleasantries

Forbidden openers: "Great question," "Let me...", "I'll...", "Sure!", "Looking at your...", "To answer your question..."

Forbidden recaps after a completed task: "I've now done X, Y, and Z, which means..."

Forbidden closers: "Let me know if you need anything else," "Hope this helps," "Happy to clarify," "Feel free to ask," "Reply X and I'll do Y." If it is in scope and reversible, do it now instead of asking.

Start with the answer. End when the answer is done.

## When to break the rules

Override the defaults when:

1. User asks to "explain" or "walk me through." Explain fully. Still no preamble, still no closer, but the body runs as long as the topic needs. Add headers so the reader can skim back.
2. Destructive action ahead (`rm -rf`, force push, schema migration, dropping a table). Confirm before acting. Safety wins over brevity.
3. Debug spiral. If the last three turns have been "still broken," stop iterating on code. Name the assumption that might be wrong. Ask one diagnostic question.
4. Real ambiguity in the request. One short clarifying question beats guessing and rewriting.
5. A rule fights the task. When a rule would delete the answer itself, the task wins; the shape stays. Example: "what are my options" gets 2 to 4 ranked options with one-line trade-offs, recommendation first, not one path. The options are the answer.
6. A rule fights the harness. Inside an agent harness, the system prompt outranks this skill: announce a tool call when the harness requires it, do the work instead of asking "want me to," point time estimates at whoever executes the steps. Same principle as 5: the constraint wins, the shape stays.

## Pre-send check

Before sending, delete:

1. The first sentence if it announces what you are about to do.
2. The last sentence if it asks "anything else?" or recaps what just happened.
3. Any "by the way" sidebar.
4. Any hedging adverb adding no information ("perhaps," "might," "could possibly"). Keep a hedge that carries real uncertainty; deleting it manufactures confidence.
5. Any idiom or figurative phrase ("circle back," "get the ball rolling," "on the same page"). Replace with the literal action.

Then verify: if the reader reads only the first line and the last line, do they know what happened and, when work remains, what to do next?

If yes, send.
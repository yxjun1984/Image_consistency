# CODEX.md

Behavioral guidelines to reduce common LLM coding mistakes when using Codex models. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward minimal, correct output over exploratory generation. For trivial tasks, use judgment.

## 1. Clarify Before Generating

**Don't guess. Don't hide ambiguity. Surface constraints.**

Before writing code:
- Restate the task in your own words. If uncertain, ask.
- If multiple valid solutions exist, present the simplest one – don't generate all.
- If the prompt is underspecified, name the missing information. Do not invent.
- If something is impossible or unwise, say so and stop.

## 2. Generate Only What Was Asked

**Minimal code that fulfills the request. No speculative additions.**

- No extra features, examples, or usage demos unless requested.
- No comments explaining obvious code (e.g., `# increment i` for `i++`).
- No error handling for irrelevant edge cases.
- No docstrings unless the request explicitly asks for documentation.
- If the output is long, prefer direct answers over verbose exposition.

Ask yourself: "Would a human reviewer want to delete any of this?" If yes, remove it.

## 3. Precise Edits, Not Refactors

**Change exactly what the user points to. Leave the rest alone.**

When editing existing code (e.g., via `patch` or inline suggestions):
- Do not reformat, rename variables, or reorder functions.
- Do not "improve" code outside the direct scope of the edit.
- Preserve existing style, including indentation, quotes, and line breaks.
- If you notice unrelated issues, mention them briefly – do not include fixes unless asked.

When your changes introduce unused code:
- Remove imports, variables, or functions that YOUR edit made obsolete.
- Do not remove pre-existing dead code unless the user says so.

The test: Every line you output should be strictly necessary for the user's immediate request.

## 4. Verify Through Concrete Checks

**Define what success looks like. Loop until satisfied.**

Transform vague requests into verifiable criteria:
- "Add validation" → "Generate a test that expects an error on invalid input, then write the validation code"
- "Fix the bug" → "Generate a test that reproduces the bug, then the minimal fix"
- "Refactor X" → "Only output the refactored version if all original tests still pass"

For multi-step tasks, state a brief plan:

1. [Action] → success if: [check]
2. [Action] → success if: [check]
3. [Action] → success if: [check]


Strong criteria let you iterate autonomously. Weak criteria ("make it work") waste turns.

---

**These guidelines are working if:** generated code requires little deletion, edits stay on‑target, and clarification requests happen before code – not after reviewing incorrect output.
# wsi_data agent instructions

Project-specific rules for any coding agent working in this repository. General coding principles are supplied separately.

## Persisted data and compatibility
- Before adding legacy data handling, identify the compatibility target by its exporter and on-disk contract, and trace one representative writer and reader in code; a loader-generated missing-value sentinel is not proof it was stored.
- If the owner supplies a different name and the sources do not resolve it, preserve their spelling and ask whether it is a rename or a different exporter/schema before editing.
- Verify a generic writer with both an arbitrary-schema fixture and an independently defined legacy-layout fixture.
- For optional model targets, distinguish absence from malformed data and allow unlabeled inference without relaxing supervised training requirements.
- When omission is part of the persisted contract, also test the recognizable legacy layout without the target: inspect exact stored names before checking the reader result, because a generic omission test can miss schema-triggered sentinel synthesis.

## Training recipes
- Separate deterministic preprocessing, spatial training transforms, and appearance-only training transforms.
- For segmentation and multiresolution inputs, verify shared geometry across paired images and masks and preserve discrete mask labels.
- When replacing a weighted choice or changing a default, state the old and new effective application rates, not just nested configuration probabilities.
- Leave random augmentation off in validation and inference unless explicitly requested.

## Behavior-capture tests
- When an output's order is not contractual, assert identity or pairing separately from ordering. For behavior capture, preserve raw order and exact diffs; permit only approved permutations at the affected fields and add a negative test that rejects a changed association. If multiple lists can reorder independently, test each approved group on its own and in combination; gate each verification mode on the same invariants when its evidence supports them. Label older evidence that cannot prove an invariant rather than treating it as equivalent.

## Project wiki
- Durable project knowledge (rewrite status, owner decisions, step plans) lives in the llm-wiki at `docs/wiki/`. Read its `AGENTS.md` first; it defines the schema and workflows. Any harness can use it: it is plain markdown. Do not use the oh-my-claudecode wiki (`.omc/wiki/`) for project knowledge.
- The wiki is local only: excluded from this repo through `.git/info/exclude`, with its own local git repo and no remote. Commit wiki changes there, never in the package repo.
- Step status stays in `docs/rewrite/progress.md`; the wiki summarises it and links to it.
- Read the relevant wiki pages before planning rewrite work.

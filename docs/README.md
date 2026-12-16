# Documentation Index

This is the map of the repository's documentation. Each document carries a
header with its **type** and **status**:

| Type | Meaning |
|---|---|
| `reference` | Describes how the system or its configuration works **today** |
| `decision` | Agreed rules or a pending proposal; not evidence of implementation |
| `evidence` | Dated validation record; numbers are immutable once recorded |
| `history` | Superseded designs and rollout protocols; not authoritative for current behavior |

## Start here

| Document | Type | Status | Last reviewed | What it answers |
|---|---|---|---|---|
| [README.md](../README.md) | reference | current | 2026-12-16 | What the project is, how to run it, current status |
| [BASELINE.md](BASELINE.md) | reference (verified snapshot) | current | 2026-12-16 | What was last checked and measured: environment, suite result, shipped settings, asset hashes, what was not re-verified |
| [ROADMAP.md](ROADMAP.md) | reference | current | 2026-12-16 | What is in progress, agreed, pending, planned, and the open code-level findings |
| [TESTING.md](TESTING.md) | reference | current | 2026-12-16 | How to verify changes, test ownership, intentional gaps |

## System reference

| Document | Type | Status | Last reviewed | What it answers |
|---|---|---|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | reference | current | 2026-12-16 | Runtime topology, lifecycles, state ownership, exploration policy, coordination protocol, navigation and rendering boundaries |
| [CONFIGURATION.md](CONFIGURATION.md) | reference | current | 2026-12-16 | Settings files, precedence, saving, every field with defaults and shipped values, legacy keys, fixed runtime constants |

## Decisions and proposals

| Document | Type | Status | Last reviewed | What it answers |
|---|---|---|---|---|
| [decisions/BATTERY.md](decisions/BATTERY.md) | decision | agreed rules (implementation tracked in ROADMAP) | 2026-12-16 | What finite-energy behavior is agreed: capacities, rates, launch floor, charging, return and recovery outcomes |
| [decisions/ROVER_RECOVERY_PROPOSAL.md](decisions/ROVER_RECOVERY_PROPOSAL.md) | decision | **pending** (not agreed settings) | 2026-12-16 | Proposed rover sortie deadline, collection allowance, overhead and margin |

## Evidence (dated validation records)

| Document | Type | Status | Date | What it recorded |
|---|---|---|---|---|
| [validation/2026-10-08-highway-backbone.md](validation/2026-10-08-highway-backbone.md) | evidence | historical record | 2026-10-08 | Frozen-map comparison of the corridor-backbone highway and the tiled builder, live trace findings |
| [validation/2026-10-09-cleanup-audit.md](validation/2026-10-09-cleanup-audit.md) | evidence | historical record | 2026-10-09 | Behavior-preserving cleanup audit, verification counts, retained compatibility, finding D1 |
| [validation/2026-10-28-navigation-recovery.md](validation/2026-10-28-navigation-recovery.md) | evidence | historical record | 2026-10-28 | Recovery of rover/drone route corrections after the archived battery experiment |
| [validation/2026-10-28-battery-quote.md](validation/2026-10-28-battery-quote.md) | evidence | historical record | 2026-10-28 | Isolated replay validation of return-energy quotations |

Validation records preserve their original measurements. Later status notes
(such as commit state) may be appended; measured numbers are not rewritten.

## History and reference material

| Document | Type | Status | What it contains |
|---|---|---|---|
| [history/SLAM_EXPLORATION_PLAN.md](history/SLAM_EXPLORATION_PLAN.md) | history | historical design proposal | Original SLAM/localization/energy boundary plan; not the current runtime description |
| [history/BEHAVIOR_PATCH_PLAN.md](history/BEHAVIOR_PATCH_PLAN.md) | history | historical design and rollout plan | Patch A/A2, Highway, Incidental Scan and Focused Frontier Batching rationale and evidence |
| [history/ROLLOUT_VALIDATION_PROTOCOL.md](history/ROLLOUT_VALIDATION_PROTOCOL.md) | history | superseded | Staged observe/active rollout protocol formerly embedded in TESTING.md |
| [history/LEGACY_EXPLORATION_POLICY.md](history/LEGACY_EXPLORATION_POLICY.md) | history | historical compatibility surface | Weighted-random movement primitives, cul-de-sac escape, stagnation recovery and homing |
| `bibliography/*.pdf` | reference material | historical | Background papers used for design context |

## Conventions

- Repository instructions for coding agents live in [../AGENTS.md](../AGENTS.md).
- Verification comes from running the suite (`python -m unittest discover -s tests -v`).
  Live-mission figures recorded in evidence documents are measurements of the
  run that produced them, not a re-verified baseline. See
  [TESTING.md](TESTING.md) for current commands and manual checks.
- Approved next steps are tracked only in [ROADMAP.md](ROADMAP.md).
- When adding or moving a document, update this index and any relative links.

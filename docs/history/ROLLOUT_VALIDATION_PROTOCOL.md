# Highway and Focused Frontier Batching roll-out validation protocol

Type: history · Status: superseded protocol (not current instructions) ·
Moved from `docs/TESTING.md` on 2026-12-16

This was the staged `observe`/`active` rollout protocol written when
HIGHWAY, FOCUSED_FRONTIER_BATCH and INCIDENTAL_SCAN were still being
enabled. The shipped `GameConfig/simulation.default.ini` now sets all three
to `active`. The protocol is kept as historical rationale for the
measurements it defines; it does not override the shipped settings. Current
test instructions live in [TESTING](../TESTING.md).

## Highway and Focused Frontier Batching rollout validation

Keep the committed `[HIGHWAY] mode = off` and `[FOCUSED_FRONTIER_BATCH] mode = off`.
For live validation, first compare matched `HIGHWAY=observe` and `active`
missions with both Focused Frontier Batching and `[INCIDENTAL_SCAN]` off. Then
keep `HIGHWAY=active` and compare `FOCUSED_FRONTIER_BATCH=observe` with
`active`, still with Patch C off. Start with seeds 0 and 5, preserve each JSONL
trace, and analyze it with:

```powershell
python .\tools\analyze_runtime_trace.py <trace.jsonl>
```

For the highway stage compare build status/time, retained snapshots, physical
publications, eligible/selected routes, fallback reasons, query time,
circuity/distance, A* request count/time, check-in processing maxima, and report
delivery. For Focused Frontier Batching also compare planning pass time/status,
route queries and cache hits, opportunities and rejection reasons, seed count
before attachments, batch size, estimated separate/combined/avoided distance,
member and return distance, service time, provisional gain, bounds, stale or
failed members, rejected reports, replays, open leases, accepted reports,
quiescence, coverage, and universal rendezvous acknowledgements. A
`planning_budget` result must produce only ordinary singular assignments and
no new batch claim or lease.
`maximum_planning_ms` is measured as wall-clock time across graph queries,
cache hits, candidate ordering, and lease-preview rasterization.
Only after the isolated stage passes should
`FOCUSED_FRONTIER_BATCH=active` be paired with `INCIDENTAL_SCAN=active`, keeping
the highway setting identical. Full missions remain manual evidence runs
because they generate map assets and have asynchronous timing; automated tests
must not overwrite `Assets/Map/`.

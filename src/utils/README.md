# Shared progress reporting

`progress.py` provides optional presentation infrastructure. It does not change
artifact identities, start background threads, estimate time remaining, rebuild
data, or enable resumability. Stage integration is a separate step.

```python
from uuid import uuid4
from src.utils.progress import (
    NotebookProgressReporter, ProgressEvent, ProgressStatus,
)

reporter = NotebookProgressReporter()  # rich=False forces plain-text output
run_id = uuid4().hex
reporter.report(ProgressEvent(
    run_id, "feature_selection", "schemas", ProgressStatus.STARTED,
    total=216, unit="schemas",
))
# Emit after each successfully published schema, from the coordinator:
reporter.report(ProgressEvent(
    run_id, "feature_selection", "schemas", ProgressStatus.RUNNING,
    completed=1, total=216, unit="schemas", operation="published",
    target="Target_MaxReturn", horizon=5, fold=0, elapsed_seconds=42,
))
```

Use `LoggingProgressReporter` for ordinary logs with a structured
`record.progress_event`, or `NullProgressReporter` as a silent default. Logging
does not install handlers. Reporters are thread-safe within one process. Send
process-worker notifications back to the owning coordinator; do not share these
reporter instances across processes.

Counters are absolute snapshots owned by the coordinator. Concurrent workers
must not independently increment a shared logical counter. Use a stable task ID
per operation and a unique run ID per execution. Optional parent task IDs describe
hierarchy, without assuming different child operations have equal costs.

Running updates are throttled per task (one second by default); lifecycle events
are always emitted. Emit terminal events to release throttle state. The notebook
keeps only eight recent task lines by default, updating a single display without
requiring widgets. Plain-text fallback writes new lines. Throttling is per task,
not a global rate limit: emit overall stage updates rather than thousands of
tiny task events. Rich rendering is frontend-dependent; force `rich=False` if
the viewer hides displays. Transport errors warn once and do not fail the work.

Unknown totals display `?`, not a fabricated percentage. Optional ETA is explicitly
approximate and supplied by the coordinator. A long opaque library call cannot
produce internal progress without callbacks. Report its operation before entering
it and after returning. No heartbeat timer is created by this foundation.

Only emit COMPLETED after all required persistence succeeds. REUSED denotes a
successfully verified reusable artifact, not an unverified skip. FAILED and
CANCELLED do not display a successful percentage even if computation counters
have reached the total. These are reporting contracts, not a lifecycle state
machine: coordinator ordering and complete-coverage validation remain essential.

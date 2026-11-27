# Metal host diagnostics

The file `metal-host.patch` applies to the Step 8 production sources. It adds owner-thread counters and host clocks around existing operations. The Java harness looks up `org.dynamisengine.gpu.api.compute.spi.Step9Trace` reflectively. `begin(enabled)` and `end()` bracket one entire synchronous token, from before the caller starts the token clock to after the submission and encoder close. `fields()` describes the returned long array. The ordinary native Metal bridge, shaders and GPU timestamp path are used throughout. The overlay belongs only in the diagnostic checkout.

```sh
git apply --check docs/evidence/benchmarks-1.15-step9/instrumentation/metal-host.patch
git apply docs/evidence/benchmarks-1.15-step9/instrumentation/metal-host.patch
```

Time columns are Java monotonic nanoseconds, accumulated per token. A disabled token does not read inner clocks and returns zeros for all internal columns. The same overlay branch guards and bridge counter lookup are present in the clocks-on and clocks-off arms. Paired clocks-off throughput includes this shared diagnostic-code footprint. Clocks-on versus off estimates the incremental cost of clocks and counters. Neither configuration enables dispatch profiling.

| Scope or metric | Operations included |
|---|---|
| `batch_create_ns` | Native batch creation from Java, including its FFM boundary. |
| `command_walk_ns` | Entire Metal command-list loop. Contains the three per-command categories below. |
| `upload_encode_ns` | Encoding Upload commands from staging allocation and copying Java input bytes through the native copy command. |
| `upload_staging_ns` | Subset of upload encoding. Allocating a pooled range, filling it with Java bytes and retaining it on the job. |
| `dispatch_encode_ns` | Sum of complete dispatch encoding spans. Includes pipeline selection, labels, buffer bindings, scalar parameters and direct or indirect dispatch calls. |
| `other_transfer_encode_ns` | Sum of Fill, Copy and Download encoding spans, including their applicable staging allocations. |
| `commit_ns` | `dg_commit` downcall, including native encoder closure, installation of the completion handler and command-buffer commit. |
| `native_wait_ns` | Sum of blocking `job.await` calls. The 10 ms wait slices can make this more than one call. |
| `poll_ns` | Time in `Submission.poll()` across pending and complete polls; contains backend polling, error parsing, job closure and resource retirement on the terminal poll. |
| `backend_poll_ns` | `job.poll()` including native status queries, final GPU duration fetch and readback materialization. |
| `readback_copy_ns` | Subset of backend poll. Copies staged bytes into Java readbacks, including the 64 ordinary/persistent RoPE reports. The comparison's mapped report parsing is in the harness clock. |
| `error_parse_ns` | Parsing this submission’s ordinary Java error readbacks and deciding its public success or failure. |
| `job_close_ns` | Backend job close, including native batch release and staging range retirement. |
| `stage_release_ns` | Subset of job close. Returning each staging allocation to the Metal memory pool. |
| `resource_cleanup_ns` | Terminal `done.run()` callback including retirement of encoder references and command-list clear or replay in-flight references. Excludes native batch and staging release. |
| `rope_alloc_ns`, `rope_final_release_ns` | Per-label scopes for real `rope-errors` buffer allocations and final resource disposal. Allocation includes view construction and memory-class accounting; final release includes backend buffer release and live-resource bookkeeping. In a fresh arm these are normally inside recording and terminal resource cleanup, respectively. |
| `commands`, `uploads`, `dispatches`, `copies`, `fills`, `downloads` | Commands actually walked. The five command-class counts sum to `commands`. A logical Fill encodes a staged copy on this Metal backend. |
| `staging_allocations`, `staging_bytes` | Number and sum of requested bytes of pooled ranges allocated specifically for Upload, Fill and Download. One range does not imply one native allocation. |
| `completed_readbacks`, `parsed_reports` | Java readbacks populated by the backend and native-submission error reports parsed by the compute runtime. Mapped arms parse the status slots separately in the harness. |
| `rope_allocations`, `rope_final_releases` | Numbers of `rope-errors` compute resources acquired and finally disposed of during this token. |
| `retired_resources` | Distinct resources touched by the completion callback. In fresh mode `release()` drops a retain; in replay only the in-flight count is decremented, while the recording continues to retain the resource. |
| `polls`, `native_wait_calls`, `bridge_calls`, `submit_bridge_calls`, `binding_calls` | Pending/terminal polls, calls into backend wait, all Java-initiated FFM invocations during a token, the subset inside native submitBatch through commit, and dispatch buffer bindings. These describe different scopes. |

For a phase reconciliation, compute per-token differences first and report their means. Subtract `batch_create_ns + command_walk_ns + commit_ns` from the outer submit duration to obtain the submit remainder. This includes Java validation and queue bookkeeping, argument preparation outside the loop, arena teardown and clock bookkeeping. Subtract `poll_ns + native_wait_ns` from the outer wait duration for the synchronous one-submission workload. The wait remainder includes progress/wait-loop overhead. Subtract backend poll, error parsing, job closure and resource cleanup from poll to expose additional status/accounting work. Use only one level of each hierarchy in a sum. GPU elapsed time spans the executing command buffer and overlaps host phases.

The buffered rows are emitted after timing. The overlay adds per-command clocks and increments one counter per downcall on enabled tokens; use the clocks-disabled arms for throughput and the relative cost of instrumentation. Counters count work within the owner-thread window. The experiment uses a fully awaited submission per token so earlier work cannot retire in a later token.

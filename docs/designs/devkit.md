# Devkit

Devkit observes real production execution through typed Hook Points. Transport,
Fabric, and FFN computation retain production control flow and resource lifetime.
Resolved Debug policy is immutable after native initialization.

## Collection ownership

Transport and Fabric Hooks publish immutable Events into one Device
Source per observed process/Device. Graph Host calls use the registered Host
Source. Runtime preparation distributes one Run UUID and registered Producer,
Generation, clock and Endpoint identities before capture. Observation state stays
outside production RequestMetadata and Transport/Fabric arenas. Successful
Mailbox Claim allocates Operation identity independently of Event admission;
Routing publication similarly allocates attachment identity independently of
Event or tensor capacity.

Each observed process shares one background Collector thread, one Writer thread,
and bounded Host, Device and disk ledgers. The Collector copies only committed
immutable slots, checks completion and reclaims slots after their copy retires.
Bounded Host batches transfer ownership to the Writer; file I/O never blocks the
Collector. Full capacity records explicit loss without changing production
execution. Disabled observation installs no workers or Hook storage.

Preparation admits actual layouts, alignment, Hook control, transfer buffers,
IPC regions and the coexistence of Routing tensor copies with Safetensors
serialization. Allocating owners retain those reservations through actual retirement. Unknown sizing,
overflow, inconsistent registration and insufficient budgets reject preparation.
Graph-only and Routing-only observation do not require Transport IPC identity.

A file error stops export and retains reliable Event prefixes. Transfer failure
preserves the first stop reason and bounded diagnostic while independently
tracking uncertain CUDA completion. Uncertain slots, tokens, frames, mappings
and memory charges remain owned until actual retirement proves release safe.
Timeout is not retirement; uncertain tails and totals remain explicitly unknown.
Runtime Quiesce/Detach/Drain boundaries supply producer-retirement proofs before
Source closure and worker joining.

## Hook contract

Host and Device call sites use the neutral typed surface:

```cpp
Point::hooks(Point::Context{...});
```

A production call site names only its owning Point. Host and Device adapters
form an explicit compile-visible catalog. Hook Points provide observation; the
production path owns control flow and execution selection.

Observe calls are additive, so the surrounding production code remains readable
and complete without them. Collective Device Points are reached by every
participating CTA thread; adapters that need only one observation select thread
zero themselves, while an Observer that copies a collective payload may use the
complete CTA.

## Protocol and Graph evidence

Protocol Events name actual publication or observation boundaries. Capacity and
delivery facts come from the FfnAgent that selected them; Coordinator evidence
does not infer those values. Transport anomalies retain original invalid request
values and actual local terminal observations. Readers cannot infer an absent
boundary or duration from repeated scalar facts or Source-wide loss counts.

Transport result codes describe their actual boundary. Successful result
observation and output copy can precede a Closed boundary with Shutdown; retain
each result instead of replacing it with an earlier value. Result presence is
set only after the actual local result boundary. Endpoint metadata follows the
contract schema; Arena handle suffixes remain internal pairing checks.

The Instance publishes Acknowledge before recording its Event. The retiring
kernel supplies its own request, result, and Operation facts. A later Claim
can therefore reuse the Endpoint's current observation state immediately
after Idle becomes visible.

When Transport and Fabric observation are both enabled, the AtnAgent
associates the Operation copied from the published Mailbox with the actual
InvocationKey at Submission preparation. Submission publication has its own
boundary. Pre-entry rejection or termination can leave Transport evidence
with no corresponding association.

Graph construction registers fresh Host-owned templates and installed structure
inventories. Lane templates reference their actual registered compute templates.
SGLang registers a template for each captured backend shape. Each backend
Replay call, including the eager breaks within a Breakable Graph, and each
standalone Eager call has a fresh Host execution identity. The Host call
interval measures submission on the Host. Hook diagnostics are bounded and
reported outside execution Hooks. Native structure attachments retain CUDA node kinds as integers,
binding-site counts and compute/delivery branch counts.

Routing captures CPU int32 IDs and float32 weights with live_rows by
effective_topk shape after actual producer drain. A budget-owned handoff keeps
tensors and their original Invocation, Lane/Lease, layer, PE, clock and raw time
alive through Writer serialization. The installed Safetensors library serializes
the payload; tensor-key positions locate data and never serve as attachment
identities. Dense and non-Router participants declare Routing not_applicable.

## Serialized observations

Raw chunks start with a 104-byte header and contain 256-byte Events.
Metadata and quality revisions are immutable. Reserved Event bytes 136–143 are
zero and presence bit 8 is forbidden. Readers and participants reject
unsupported artifact and IPC formats.
The Writer publishes required metadata before referencing chunks and closes
same-directory temporary files before atomic no-replace publication. Failed
extents remain charged to the disk quota. Legacy getters, reconstructed Records,
JSON/JSONL exports and snapshot reports are removed. Prefill-logit observation
has its separate qualification contract.

Independent mode selects classes with Observer flags and respects each class's
outdir. Each directory contains `timeline.<run_uuid>/`, including
`chunks/<producer>/<chunk_sequence>.xpool`, `metadata.<producer>.<revision>.json`
and `quality.<producer>.<revision>.json`. Graph structures live under `graph/`;
Routing tensors under `routing/`, with `attachments.<producer>.json` supplying
final outcomes. Artifact metadata registers relative paths.
Only published attachment outcomes have usable paths.

The native Writer and metadata registry serialize JSON with nlohmann/json.
Temporary JSON objects and serialized strings use the default allocator outside
the Host ledger. Metadata and quality documents still enforce their encoded
byte limits, and each file is admitted against the disk ledger before publication.
Invalid UTF-8 causes serialization to fail before that document is published.

Sources spanning multiple class directories keep one chunk sequence space and
count each Event once. Exact metadata and cumulative Source quality are copied
to each registered directory; every physical copy uses the shared disk ledger.
Equal directories coalesce publications. Configure sibling class directories
under a common capture root for convenient offline consumption. Offline
reconstruction takes explicit file inventories through the Python API.

Unified mode uses `debug.timeline.enable` and `debug.timeline.outdir` and
enables the applicable evidence classes. Independent Observer switches cannot
be enabled concurrently. Each participating process installs its paired clock
sampler and writes to the same Run directory. Independent observation does not
install a clock sampler.

After producer retirement, each Writer publishes a final Source record after
its final quality checkpoint and attachment work. The daemon retains the
expected Sources from committed Fabric Plans through shutdown. Once participants
have exited, it inventories the Run, verifies final Source records and
publishes `manifest.json` atomically. A missing final Source record prevents
publication. Explicitly accounted losses can be represented in a closed Run.
[Tooling](tooling.md#shared-serving-lifecycle) owns test-input validation and
semantic qualification assertions.

## Paired clock sampling

A sampler belongs to a process-local Device clock domain. Its dedicated
nonblocking CUDA Stream orders the Device global timer read, pinned Host
readback and completion event. The Collector reads CLOCK_MONOTONIC before
submission and after confirming completion. Scheduling and completion delays
stay within the observed window. The sampler uses the configured collection
cadence and permits one outstanding attempt. Busy ticks increment a diagnostic
without consuming attempt numbers.

Initialization, runtime and normal finalization share a sequence. An outstanding
attempt times out after one second or at the earlier shutdown deadline. Late
completion permits retirement of the storage and its budget charge. It does
not replace the recorded failure. Normal shutdown processes a final sample
before sealing the Host Source when the common deadline permits it. A raw clock
regression stops further attempts in that Epoch. The sampler records the first
regression in its final Source record independently of Event admission.

The Writer publishes sampling outcomes through the shared artifact and quota
path. Attempt counters are independent of Event admission and export.

Serving numerical qualification captures distributions through SGLang's public
generation API. Shared sampler recording and replay belong to
[Tooling](tooling.md#shared-serving-lifecycle); numerical verdicts belong to
[Qualification](qualification.md#numerical-and-graph-evidence).

## Offline event artifacts

`xpool.observability` reads explicitly supplied Event chunks,
metadata revisions, quality checkpoints and Routing attachment indices. These
artifacts use 104-byte chunk headers and 256-byte Events. The offline format is
separate from the runtime Observer snapshots described above; the existing
Observers continue to publish their own formats. The offline library does not
install runtime collection or convert those snapshots into Event artifacts.

Call `read_artifacts(ArtifactInputs(...))` with published file paths and an
attachment root, then pass the returned `ArtifactSet` to `reconstruct()`.
`parse_chunk()` and `encode_chunk()` expose the strict binary boundary directly.
Readers validate registered identities, Generation-scoped PE
membership, presence groups, reserved bytes, enum values and attachment facts.
Unsupported versions and malformed or conflicting evidence raise
`ObservationError` with a typed code and available path, offset, Producer,
Event and conflicting-source context.

Reconstruction retains local observations, explicit causal edges, raw intervals,
calibration samples and aggregate quality. Transport anomalies retain received
request values under `raw_forward_mode`, `raw_output_requirement` and
`raw_dp_row_layout`, plus an `invalid_fields` mask. Their actual protocol
boundary comes from `EventRecord.boundary`; their wire kind remains
TransportAnomaly. A local terminal Event supplies its actual result and time,
including zero. Missing boundaries remain unknown. Repeated scalar facts
cannot supply missing timestamps, and Producer loss counters cannot identify
a missing Operation. The anomalous Operation count is an observed lower bound.

Identical Event identities are retained once with all input locations. Local
protocol boundaries also deduplicate equivalent facts under different Event
identities. Conflicting boundary evidence and conflicting repeated facts have
separate structured error codes. Derived durations require retained endpoints,
a common raw clock domain and nondecreasing times. Legacy snapshot projections
are outside this library. Offline identity and provenance inventories grow with input size rather than using the
runtime collection budgets.

## Offline clock calibration

`build_calibration()` joins reconstructed paired samples with explicit sampler
declarations. Algorithm version 1 uses fixed ten-attempt blocks, with positions
4 and 9 held out for validation. Exact rational affine fitting preserves Host
bracketing constraints and reports unavailable blocks when evidence is missing,
failed or inconsistent. Declarations supply attempted ranges; retained samples
alone cannot establish completeness. Clock jumps invalidate subsequent blocks
within the same raw-clock Epoch.

`map_event()` and `CalibrationIndex.map_raw()` preserve raw clock identity and
map through exactly one supported model to the common Host reference. Queries
outside support or covered by multiple models remain unavailable. Duration and
drift estimates retain conditional uncertainty bounds; a mapped timestamp never
establishes a causal edge.

`build_calibration_report()` emits deterministic JSON with
algorithm version 1, sampler diagnostics, domain coverage and retained quality
evidence. Time coverage and retained-event coverage use separate denominators.
Missing caller measurements remain unavailable, and process-wide counters are
never apportioned to sampler Epochs. The library operates on immutable offline
artifacts; synthetic agreement does not establish loaded, MPS, multiprocess or
multi-Device hardware precision.

## Offline Perfetto traces

Pass `--input` to `xpool trace validate` or `xpool trace export` with either
the completed Run directory or its manifest file. The manifest inventories raw
files relative to its own directory. Offline analysis derives sampler
declarations from final Source records and quality checkpoints. An exact
closing sample count supplies the attempt range. A confirmed regression
fails validation and export before either creates its output directory.

`xpool trace export --input <run-directory> --output-dir <new-directory>`
publishes standard Perfetto protobuf traces, calibration and quality reports,
then `bundle.json` as the completion marker.

Each raw clock domain has its own trace; supported calibrated Events also enter
a unified trace per Run and common Host. Perfetto clock snapshots preserve the
evidenced correspondence. Raw Events, including TransportAnomaly payloads,
remain queryable independently of derived slices. Missing boundaries remain
partial evidence, and flows require explicit reconstructed causal edges.

`quality.json` and the `xpool.quality_summary` query evidence retain the observed
anomalous Operation count lower bound and its false exactness flag. The summary
covers the complete input inventory; `run_ids` explicitly identifies that scope.
Display partitions repeat this summary, and built-in queries deduplicate it by
evidence identity. Loss counters never supply an exact anomalous request total.
Every Run retains a trace for its metadata, quality and calibration evidence,
including Runs with no retained Events in a mixed input inventory.

`xpool trace setup` explicitly installs the checksum-pinned Trace Processor.
`xpool trace query` checks bundle members and tool versions, then runs built-in
identity queries or user SQL. Queries perform no implicit downloads. Built-ins
prefer unified evidence and deduplicate its raw copies; user SQL returns each
trace member independently. Display durations do not replace raw timestamps,
calibration coverage or conditional uncertainty bounds in the evidence payload.


### Transport boundary results

Transport results are local to each retained boundary. An Instance can observe
Ok, copy successful output, and then close with Shutdown. The raw Events and
the read-only `Observation.transport_results` mapping retain every actual
boundary result; Transport `Observation.facts` contains only stable facts and
does not expose one aggregate result_code. Input order and timestamps never
select a final Operation result. A retained success does not exclude a later
shutdown close. An unknown_result finding means that no retained local Event
carries result evidence. Conflicting results at the same boundary remain
event_conflict; conflicting stable request facts remain identity_conflict.

Readers require the supported artifact version for chunks, metadata, quality
checkpoints and Routing tensor metadata.

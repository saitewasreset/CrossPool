# Operation Association And Dynamic Graph Context

## Goal

Associate Instance Graph executions with Transport Operations, those Operations
with real Fabric InvocationKeys, and FfnAgent activities with the actual selected
Compute Branch and Lane/Lease. Preserve missing evidence and distinguish Capture,
Host calls, Device execution, and long-lived Lane service launches.

The scoped implementation supplies Graph execution sequences, bounded Host
Context reservations, and the Transport-to-Fabric entry association. Device
Context installation and Graph integration remain separate increments.

## Baseline

The prerequisite is B1 commit `91b6f32e0cfe4026216f4817d7ec49554c684d5a`.
It supplies the P01 Operation, current Fabric Submission, shared recording
channel, revisioned metadata, Writer and retirement. Transport, Fabric and
Graph owners keep their respective execution and allocation authority.
See [the collection plan](../observability-b1/README.md) and the
[C0 v7 contract](https://github.com/saitewasreset/CrossPool/blob/202e08a3160f3a3d29386b483fae3274a85788c5/docs/plans/unified-timeline-observability/shared-contract.md).

## Graph owner and isolated control core

The existing Instance Host Graph owner allocates template and execution values
in `record_host_graph`. A production Context must consume that owner's returned
identity. The isolated `GraphExecutionSequence` models the two disjoint domains
and is not installed in a production owner. Host executions use 1 through
2^63−1. Device executions set bit 63 and carry a positive low counter. Each
owner serializes allocation independently of Event reservation and Context
admission. Counter exhaustion may never wrap into a prior identity.

### Context control and accounting

`GraphContextPool` is a concrete Host control table created with a registered
Instance or FfnAgent Host Producer and an existing shared Host `MemoryBudget`.
It does not register a Producer, own a CUDA allocation, start a service, or emit
events. One future production Graph owner creates one pool for its lifetime;
production registration remains outside this increment.

The fixed Host slot table and actual shared object/control-block allocation are
charged through the existing budget allocator. Reservation, state transitions,
and inspection allocate no storage. A bounded scan returns unavailable when full
or stopped. The caller allocates execution identities independently before trying
Context admission; no event-capacity condition controls identity allocation.

Each token retains its original pool and carries the slot and positive reuse
generation. Cross-pool, stale, repeated, and invalid-transition operations reject.
Reservation consumes a new generation, including subsequently cancelled work;
an exhausted generation never wraps. Different live reservations occupy different
slots, including queued executions on the same Stream.

Host control follows these phases:

1. Reserved: no operation that can access the Context has been submitted; cancel
   may reclaim the slot.
2. Submitted: set before any potentially enqueuing operation. Neither failed
   enqueue nor Host return permits cancellation.
3. Uncertain: an operation's completion cannot be established. Close admission
   and retain the slot, identities, owner, and budget.
4. Free: reached from Submitted/Uncertain only after the actual owner supplies
   proof that all accesses to this slot have retired. A false proof argument
   leaves state and accounting unchanged. Stopping does not provide proof.

The pool retains itself while any slot is live. Explicit cancellation or proven
retirement breaks that retention when the last slot ends. Tokens can keep the
whole fixed Host table alive afterwards; its charge ends only when the actual
allocation is freed. Unknown completion is not converted into deallocation by a
destructor. This is Host control ownership, not proof of CUDA/IPC retirement.

`GraphContextWord` describes the C0 recommended Device Context fields. Its pure
sizing query uses actual `sizeof` and the existing allocation alignment. The
query is the demand for that array only, not the complete Device provider demand.
Binding tables, counters, upload buffers, completion resources, and private
control must be added by their actual owners before any Device preparation.
The core allocates no Device memory and reserves no fictitious Device charge.

Context input contains an execution, optional template, and registered Stream
ordinal. Construction-only Capture has execution zero and a positive template;
Eager has a positive execution and no template. The core validates this shape;
mode/metadata coverage belongs to the eventual adapter. Returned descriptions
are retained Host inputs, not samples of live Device Context memory.

## Subsequent Integration

### Independent association point

Add `xpool::hooks::FabricAtnAgentAssociationEvent`, a Device observation Point
owned by Fabric. Keep `FabricAtnAgentProtocolEvent::Context` and its existing
SubmissionPrepared dispatch intact. The new Point is dispatched by the same
thread-zero path after validation and assignment of the real Submission,
immediately before the existing SubmissionPrepared dispatch and before
publication. Both points describe the same preparation boundary. Neither event
200 nor 450 establishes publication or successful computation.

Transport forwards its already copied `OperationFact` as a value argument to
`fabric::atnagent::execute`. The association Point's Context carries that value,
a value copy of the actual `Submission`, the actual Transport `instance_rank`,
and the current AtnAgent `pe`. This is a process-local call argument; the
production Submission, RequestMetadata, mailbox, IPC prefix and C0 wire format
keep their existing layouts. Only the observing thread consumes the copied
Operation. Fabric routing, validation and Invocation allocation do not depend on
its availability.

Place the Point and its Context in `xpool/fabric/association.hpp`. Context fields
use the existing OperationFact and Submission types, `std::size_t` for the
unconverted rank, and `std::int32_t` for PE. A separate Point avoids changing
the parameter contract of ordinary protocol adapters. Reuse the existing
compile-time DeviceAdapterRegistry; registering an adapter introduces neither
a listener thread nor an asynchronous subscription system.

### Association assembly and collection handoff

At a successful entry the Fabric owner prepares its current Submission. The
independent listener calls `fabric_recording_facts(view, context.submission.key)`.
The key must still match the instance and invocation sequence in the prepared
slot. The listener checks the copied P01 Operation against the admitted source,
generation and PE before sampling time and reserving its own slot. It never
reads the mailbox a second time. The ordinary Protocol listener can then emit
200 for the same Invocation even if 450 was lost.

450 carries the Endpoint, Operation, Invocation, request geometry, rank and PE.
For normal_dense its v7 presence is `0x30e27`. For 200 the mask is `0x20e21`.
Both encode zero at bytes 136–143, with bit 8 clear. An offline consumer can
follow a retained 450 by its Generation and InvocationKey without finding a
nearby 200. Each source attempt has its own event sequence. Neither boundary
carries a result. In one Operation 107 and 108 can report Ok while 110 reports
Shutdown. Each result describes that particular Transport boundary.
See [the v7 fixtures](../../../tests/resources/observability/v7/causality.json).

The listener reuses the Fabric DeviceChannel, source clock, bounded diagnostics,
metadata coverage, D2H and Writer. It owns no additional persistent allocation.
Slots occupied by 450 count towards the common event capacity. Publication and
completion follow the existing Fabric and collection retirement owners.

Resolve unavailable facts before reservation, in this order:

| Condition | Action |
| --- | --- |
| Binding disabled or Source stopped | Return without an Event attempt or new diagnostic |
| No matching prepared Submission | MissingTrace, or InvalidFacts for invalid Submission/index |
| Operation unavailable or exhausted | MissingOperation; never reuse an older sequence |
| Operation conflict | ConflictingOperation |
| Available identity contains zero, status is invalid, or PE is negative | InvalidFacts |
| Positive Producer/Generation/PE disagrees with the recording owner | SourceMismatch |
| Remaining Submission/rank validation fails | InvalidFacts |
| Source Full or stopped during reservation | Source owns the outcome and any counters |
| Commit rejected | CommitFailure; Source owns token diagnostics |

These are existing internal diagnostic bits, not new C0 fields or stop reasons.
Unavailable Operation evidence does not stop the independent Fabric Source.
Assembly completes before a token is acquired, so this adapter has no
post-reservation construction failure requiring its own abandonment path.

Early rejection has no association. A retained entry event does not establish
publication or return. Keep event 200 even when 450 is available; event merging
or replacing 200 requires a separate change to the external consumer contract.

### Graph integration

Install Context in Stream order before execution. Captured nodes resolve a
stable binding at execution time, not a Capture-time execution constant. Every
Replay receives a fresh execution. Instance Transport events carry the resolved
Graph fields, preserving one execution to many Operations without a second edge
format. IPC remains Operation-only. FfnAgent Compute activity uses its own Device
execution identity and actual selected template/Invocation/Lease; Lane service
has a separate lifetime.

All new allocations enter existing process Host/Device/disk ledgers. Context
capacity cannot expand at runtime. Unknown completion retains resources and
charges. Allocation release additionally requires retirement of captured address
references; slot-content reuse alone is insufficient. Use the common shutdown
deadline and service; do not introduce another collector, event pool, or writer.

## Validation

The core requires Host behavior coverage for identity range boundaries and
exhaustion, repeated allocation independent of Context capacity, construction
inputs, stale/foreign tokens, distinct concurrent reservations, cancellation
before submission, rejected cancellation after possible submission, unknown
completion, stop/retirement separation, retained ownership, shared-ledger
admission failure and release, and overflow-safe array sizing. Existing CMake
source/test discovery includes the new files without a parallel test target.

Required execution evidence includes canonical builds, independent headers,
focused Host tests and sanitizer checks. Static formatting and source review
alone do not satisfy those requirements. Subsequent integration requires real
CUDA/Replay/multi-Stream/IPC evidence and the C0 causality and identity-lifecycle
fixtures. Host state tests do not establish Device visibility or completion.

Association tests compare the full normal_dense 450 with the v7 fixture,
including reserved bytes, and check zero DP contribution, malformed facts,
full-width identities, multiple Operations per Invocation and independent loss
of 450 or 200. Device Hook tests decode Writer chunks, check both kinds against
the same prepared key across interleaved Instances, and check diagnostic-only
rejection for stale, finished and missing preparations. Actual Resident tests
send an invalid row count or DP layout through a real claimed mailbox, observe
ProtocolMismatch and require zero Fabric attempts, commits and decoded events.
Their cold setup completes an empty transfer on the registered Device channel
before JoinPost starts its workers and before the persistent Resident launches.

A successful real multi-process Instance → AtnAgent → Fabric → Instance return,
cross-PE contributions, failure after entry and full-load capacity still require
separate execution evidence. Measure retained events, drops and budgets at the
real endpoints. Host controls and controlled Device callbacks cannot supply
those measurements.

## Out Of Scope

Transport Operation/Endpoint numbering and IPC, the common collection/export
pipeline, process-wide budget assembly, public
shutdown, common multiprocess/fault/performance harnesses, Routing attachments,
clock calibration, and offline reconstruction remain with their existing owners.
No production RequestMetadata, wire schema, generated stub, or unified capability
guard changes in the core increment.

## Open Integration Questions

- Validate the complete Transport-to-Fabric execution path using the independent
  association adapter and delivered production Source interfaces; distinguish
  controlled Hook coverage from real mailbox and distributed-protocol evidence.
- Agree how dynamic Device Context consumes the existing Graph identity,
  registered metadata and common quality owner, including slot exhaustion.
- Verify the pinned SGLang Replay/Eager selection and actual Stream before
  choosing stable bindings and supported cross-Stream GraphExec behavior.
- Agree the concrete completion proof and retained-owner handoff, including full
  allocation demand and captured-reference retirement.
- Agree exact FFN Graph activity points around actual Compute Branch selection
  without moving existing protocol timestamps or extending C0 implicitly.

These questions gate integration, not the isolated core described above.

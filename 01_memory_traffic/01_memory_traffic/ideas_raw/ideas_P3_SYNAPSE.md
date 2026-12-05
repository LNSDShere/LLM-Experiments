# ideas_P3_SYNAPSE

- Persona: P3 SYNAPSE — The Neuro-Pragmatist
- Round: 01_memory_traffic
- Bottleneck: "Memory traffic — the new king" (metric: bytes_read + bytes_written per token; dense baseline touches every parameter = 32,768 B/token)
- Subspace: event triggers, sparsity of activation and of writes, local/state-dependent learning
- Angle: if a unit never activates, its weights are never read and its state is never written — event-driven sparsity drives memory traffic directly.
- Compliance: R1-R7 enforced — all triggers computed from local state (no stored tables, no retrieval), no mechanism scores all N parameters per token, all recurrent state bounded, every cost-cut carries a stated fidelity mechanism.

001. Push-not-Pull Propagation — active source units push weighted events along learned sparse fan-out instead of every target pulling all its inputs — per-token bytes = events x fan-out, structurally decoupled from P — family: event-driven
002. Membrane Threshold Trigger — pushed events integrate into per-unit potentials and only threshold-crossing units load their weight rows — weight reads scale with firings, not with P — family: event-driven
003. Prediction-Error Trigger — each unit holds a bounded one-step prediction of its aggregate push and fires (reads) only when mismatch beats tolerance — accurate predictions cost zero weight bytes — family: event-driven
004. Derivative Trigger — units fire on the token-over-token change of their aggregate input, not its level — static content emits no events and reads no weights — family: event-driven
005. Coincidence Gate — a unit proceeds to weight reads only if >=2 pushed events land in the same token window; lone events touch only a 4-byte potential — family: event-driven
006. Race-to-Threshold k-WTA — events add into decaying accumulators and the first k past threshold do all the reading — selection work is proportional to events, never to N — family: event-driven
007. Phase-Lock Activation — a global O(1) oscillator counter lets units fire only when global phase matches their learned preferred phase — the phase check replaces any per-token scan — family: event-driven
008. Stochastic Spike Sampling — fire decision = potential vs a state-seeded integer RNG draw whose rate matches the unit's sigmoid — byte cost tracks sampled spikes while expectation preserves output — family: event-driven
009. Habituation Gate — a per-unit repeated-event counter multiplicatively dampens gain — persistent inputs stop re-propagating and re-reading weights — family: event-driven
010. EMA-Deviation Novelty Trigger — a unit fires when its push deviates from its running push-EMA — stable input streams read nothing — family: event-driven
011. Hysteresis Latch — dual thresholds (ON at theta_hi, OFF at theta_lo) hold units in their state — potentials hovering at one threshold stop thrashing state writes — family: event-driven
012. Refractory Lockout — fired units refuse to re-fire for tau tokens and reuse their held bounded output — repeated triggers cost zero weight reads — family: event-driven
013. Residual Cascade — the winner's contribution is subtracted from the input and the next unit is triggered by the residual — reads stop as soon as residual < tolerance — family: event-driven
014. Shared Inhibition Accumulator — one running inhibition total is maintained from the event stream and a unit spends its push against it — pushes that lose never reach weights — family: event-driven
015. Winner-Nominates-Targets — the fired unit's already-loaded outgoing weights nominate candidate targets (computed routing, no table) — only nominees evaluate thresholds — family: event-driven
016. Error-Widened Duty Cycle — a per-token scalar error estimate raises/lowers the global firing threshold — hard tokens wake more units, easy tokens starve reads, fidelity held by the error loop — family: event-driven
017. Salience Fan-Out — event salience = variance of recent push magnitudes over a bounded window — salient events propagate, mundane events die at the potential — family: event-driven
018. Two-Source AND Gate — a unit reads weights only when a bottom-up push and a top-down expectation event coincide — either alone costs one potential write — family: event-driven
019. Token Read Budget — a per-token event budget set by closed-loop control on output error; once spent, further pushes only write potentials — hard byte ceiling with deferred, not dropped, computation — family: event-driven
020. Lateral Ring Competition — units are ordered in a learned preference ring and only the neighborhood of the last firer competes this token — competition locality caps reads — family: event-driven
021. Timestamped Lazy Decay — potentials are stored as (value, last-touch token) and decayed arithmetically on touch — idle units generate zero per-token state writes — family: state-design
022. 1-Byte Event Counters — potentials are saturating 1-byte spike counters with shift-decay — every gating touch moves 1 byte instead of fp32 state — family: state-design
023. Dirty-Bit Write Skip — a per-unit dirty bit suppresses the write-back when the touched value did not change — static potentials produce no write traffic — family: state-design
024. Bounded Active Roster — a fixed-size ring holds only currently-live units and per-token work iterates the roster, never N — membership is earned and evicted by events — family: state-design
025. Frozen Dormant Traces — eligibility traces decay only when their unit is touched, exactly equivalent to exponential decay — dormant units' state is never written — family: state-design
026. SLEEP/ARMED/FIRING Machine — units move through a 3-state machine via O(1) local transitions — weight rows are read only in the FIRING state — family: state-design
027. Commit-on-Fire Snapshots — full state snapshots are written only when a unit fires (event = commit point) — between events the state lives in roster registers — family: state-design
028. Correction-Encoded State — units store a prediction plus a sparse sum of pushed corrections instead of raw state — corrections are the events, so state bytes follow event count — family: state-design
029. Two-Scalar Sufficient Stats — a unit keeps only the running mean and variance of its pushes (Welford, online) and fires when |z|>z0 — no potential storage at all — family: state-design
030. Saturating Energy Budget — a per-unit energy scalar drains on firing and recharges at rest; empty energy blocks reads — per-unit duty cycles are bounded by construction — family: state-design
031. Three-Factor Write Gate — weight writes require pre-event x post-event x eligibility above bars — update traffic follows coincidences, not N — family: update-rule
032. Trace-Gated Optimizer State — Adam moments are read/written only when the unit's eligibility trace is above bar — dormant parameters skip all m,v traffic — family: update-rule
033. Loss-Conditional Writes — gradient writes only for units active on tokens whose loss exceeds the running median — well-predicted tokens write nothing — family: update-rule
034. Write-Coalescing Queue — qualifying writes are queued during the token and committed once at token end in address order — fewer, sequential write transactions per token — family: update-rule
035. Probabilistic Write Sampling — updates are written with probability proportional to local gradient magnitude under 1/p importance scaling — unbiased expectation with fewer moved bytes — family: update-rule
036. Event-Count Decimation — the local update applies only every c-th qualifying event using a 1-byte counter — update traffic divided by c at equal steady-state direction — family: update-rule
037. Pushed-Back Error Routing — error events are pushed backward along the same active event paths — units off the active path get zero gradient and zero traffic — family: update-rule
038. Consolidation Bar — a weight writes only after c consecutive qualifying coincidences tracked by an evidence counter — single-event plasticity is suppressed and write bytes drop — family: update-rule
039. Fused Read-Use-Write Pass — a fired unit's row is read once and used simultaneously for forward contribution and gradient accumulation — halves row bytes per active unit — family: update-rule
040. Rank-1 Template Updates — an episode's weight change is kept as (pre-vector trace x post-scalar) factors and the row is materialized only on the next full read — writes move two factors, not a row — family: factorization
041. On-the-Fly Top-r Writes — among this token's events only the r largest |push x error| products write — products are computed from active events, no global sort — family: update-rule
042. Post-Driven STDP Writes — pre-events leave decaying traces and updates are formed and written only at post-firing time — update traffic occurs at post-events only — family: update-rule
043. Local Objective Learning — each unit minimizes its own push-reconstruction loss locally and writes only when that loss exceeds a bar — no backward-pass reads at all — family: update-rule
044. Neuromodulator Gate — a single broadcast reward scalar (O(1)/token) multiplies write eligibility — writes require recent activity x reward above bar — family: update-rule
045. Block Sentry Scalars — each block maintains one sentry = max member push, updated incrementally by events — a sub-bar sentry skips the entire block's bytes — family: hierarchical
046. Sentry Tree Wake — sentries of sentries form a tree and wake-ups descend only branches whose ancestors crossed — log-depth skipping of untouched blocks — family: hierarchical
047. Co-Fire Blocks — units are clustered by learned co-firing statistics and events address blocks first, members second — per-token reads cover touched blocks only — family: hierarchical
048. Two-Level Habituation — habituation counters exist at unit AND block level — a repetitive block sleeps with one counter instead of many — family: hierarchical
049. Coarse-Gate Layer — a small learned coarse layer runs the same event rule first and fine units evaluate only inside woken regions — a hierarchical activation cascade caps fine-layer reads — family: hierarchical
050. Pooled Change Detection — block outputs are pooled into coarse codes and tokens whose coarse code is unchanged skip the fine layer's reads entirely — family: hierarchical
051. Multi-Rate Clocks — units carry learned sampling periods (every 1/4/16 tokens) retuned by event yield — slow-clock units read rarely by design — family: hierarchical
052. Fan-Out Decay by Depth — learned connectivity whose average fan-out decreases with depth — bytes = sum over layers of events x fan-out shrinks toward the top — family: hierarchical
053. Delta-Token Freeze — if the token's input delta norm (one O(d) pass) is below epsilon, propagation replays the previous roster with zero weight reads — near-static tokens cost almost nothing — family: amortization
054. Change-List Propagation — a bounded list tracks units whose inputs changed since last token — propagation touches only listed units — family: amortization
055. Potential-Keyed Output Reuse — a unit reuses its own held output when its potential value repeats within a bounded slot — identical states skip weight reads — family: amortization
056. Event Folding over k Tokens — events from k tokens are accumulated and propagated once (they commute in a linear layer) — weight rows are read once per fold — family: amortization
057. Batched Threshold Calibration — thresholds are retuned every B tokens from event-yield statistics — per-token cost collapses to pure event traffic — family: amortization
058. Row-Split Pipelining — a fired unit's row is fetched across two tokens via a bounded one-slot pipeline — per-token bytes halve at equal totals, latency absorbed — family: amortization
059. Dwell-Window Row Hold — a recently fired unit's row stays resident for a bounded dwell window and re-fires inside it skip the DRAM re-read — eviction is computed from events — family: amortization
060. Escalation Ladder — compute from the smallest event subset and escalate one level only when the per-token error estimate exceeds tolerance — escalations are rare so expected bytes stay low — family: amortization
061. Shared-Basis Coefficients — all rows are expressed in one shared learned basis of b vectors so a firing unit reads only its b scalars — basis vectors stay resident and per-unit bytes drop from d to b — family: factorization
062. Sign-Event Pre-Gate — gating decisions consume 1-byte event signs while magnitudes travel only with the weights of gated units — gating traffic is nearly free — family: reformulation
063. Low-Rank Event Basis — the token is projected once onto r << d learned event directions and units keyed to directions fire on match — one O(rd) projection replaces per-unit reads — family: factorization
064. Rate-Domain Recoding — replace per-token potentials with exponentially-weighted event rates that read only above bar — low-rate units almost never read — family: reformulation
065. Max-Plus Accumulation — potentials combine in a log-domain max-plus (tropical) semiring where decay is subtraction — each event touch moves 1-2 bytes with bounded approximation error — family: reformulation
066. Computed Sketch Wake — each arriving event carries a 4-slot computed hash sketch of the source's pattern and the target arms only on sketch match — O(1) per event, false wakes cost one row, misses impossible — family: reformulation
067. Influence-Bound Gate — a unit reads only if |potential| x its layout-time row norm can move the output beyond tolerance — an analytic bound kills inconsequential firings — family: reformulation
068. Rank-Order Coding — the token is encoded by arrival order of events and units read weights only for the first r ranks — late events decay at potential level with zero reads — family: reformulation
069. Coverage Watchdog — firings are counted per token and thresholds auto-relax when the count drops below the learned floor — the byte cut is tied to an explicit activity contract — family: event-driven
070. Sparse Audit Sampling — every B tokens a dense recomputation on a random 64-unit sample audits the event path's calibration — rare dense checks buy measured fidelity — family: event-driven
071. Margin-Tied Thresholds — each unit's threshold is a function of its local activity variance so estimated output error stays <=5% — the fidelity margin is carried by the threshold law — family: event-driven
072. Sparse Input Registration — only input coordinates whose value changed beyond tolerance since last token are registered as events (an O(d) scan of the 64-dim input, never O(N)) — the event stream starts sparse so all downstream bytes shrink — family: event-driven
073. Event-Major Layout — weights are stored grouped by source unit so each pushed event reads one contiguous span — layout converts event sparsity into byte sparsity with zero approximation — family: layout
074. Magnitude-Sorted Rows — rows are pre-sorted by |w| at build time (one-time engineering) and firing reads entries until 1-delta energy coverage — truncated reads with bounded error — family: layout
075. Hot/Cold Weight Split — each unit's row is split into a hot segment (recently event-used) and a cold segment — routine events read hot only and cold is read on high surprise — family: layout
076. Dormant Span Shrink — long-unused row entries are flagged at touch time and excluded from the row's read range — the read range itself contracts with disuse — family: layout
077. Gate-Adjacent First Weight — each unit's gate state is stored adjacent to its first weight byte so the firing decision and first fetch share one transaction — armed units touch memory once, not twice — family: layout
078. Edge-Triggered Firing — units fire on the rising edge of a threshold crossing only, not on sustained level — duplicate reads on persistent input are eliminated — family: event-driven
079. Push-Only Inhibition — inhibitory events cancel potentials by subtraction with no weight traffic — only excitatory crossings ever read — family: event-driven
080. Windowed Event Timing — a unit demands its events within a delta-token window and stale contributions decay at the potential — late events never trigger reads — family: event-driven
081. Episode Amortization — consecutive firing tokens are grouped into episodes: weights read once at episode start, state written once at episode end — bytes per episode, not per token — family: amortization
082. Activation-Flush Accumulator — while a unit stays active its delta-w accumulates in registers and the weight vector is written once on deactivation — one write per episode — family: update-rule
083. Norm-Normalized Thresholds — each unit's threshold is scaled by its layout-time row norm so high-norm units need smaller pushes — traffic balances across units with zero runtime norm reads — family: state-design
084. Homeostatic Rate Control — each unit holds a target fire rate and under-firing units relax thresholds until the target is met — total reads are bounded by the sum of targets — family: state-design
085. Duplicate-Responder Race — k redundant units per role with independent thresholds and only the first responder reads — redundancy buys fidelity, the race buys sparsity — family: event-driven
086. Self-Replay Re-Arming — when event count falls below the confidence floor, units replay their own recent bounded events to re-arm potentials — self-generated events, no input scan — family: event-driven
087. Two-Bar Traffic Split — inference reads gate at a high threshold while training writes gate at a lower one — each traffic type pays only its own evidence price — family: update-rule
088. Column-Activity Entry Gating — per-column running |input| traces decide which entries of a fired row are read — entry-level reads follow input co-activity — family: update-rule
089. Hebbian Support Growth — rows start with tiny support that grows only where repeated co-activity accumulates — reads never touch ungrown structure — family: update-rule
090. Half-Row Sentries — each row is split into two halves with per-half sentry scalars maintained during events — a dead half is skipped mid-read — family: hierarchical
091. Event Deduplication — identical (source, magnitude-bucket) events inside the window collapse into a dedup counter at the potential — repeats stop re-propagating — family: event-driven
092. Layer Event Check — if a layer's incoming event counter is zero this token, the layer's reads are skipped entirely — one O(1) counter guards a whole layer's bytes — family: event-driven
093. Context-as-Event Gating — the bounded recurrent context state emits its own events that modulate other units' thresholds — state-dependent activation without per-unit context scoring — family: state-design
094. Probe-Based Utility Ratchet — occasional synthetic probe events measure each touched unit's output usefulness and useless units' thresholds ratchet up — self-calibration from computed probes — family: state-design
095. Sensitivity-Budgeted Layers — per-layer byte budgets are allocated by occasionally probed error sensitivity — budget enforcement caps each layer's traffic — family: hierarchical
096. Inter-Level Residual Events — each level predicts the next level's events and only residuals cross levels — inter-level bytes shrink to surprise — family: hierarchical
097. Sign-Consensus Writes — an update writes only when the signs of the last c local gradients agree (2-bit history per unit) — contradictory evidence skips the write bytes — family: update-rule
098. Cohort Turn-Taking — units take turns by learned cohort phase offsets so correlated readers are smeared across tokens, collisions resolved by push magnitude — rows stay cold between turns — family: event-driven
099. Synaptic State Machines — each surviving synapse runs a 3-state FSM (idle -> candidate -> written) driven by local pre/post traces — bytes move only on state transitions — family: state-design
100. Oscillatory Burst Scheduling — a slow global excitability wave compresses firing into high-excitability windows — reads cluster into fewer sequential spans instead of scattered touches — family: event-driven

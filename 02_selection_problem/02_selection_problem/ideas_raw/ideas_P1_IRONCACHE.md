# P1 IRONCACHE — ideas_raw — Round 02: The Selection Problem

- Persona: **P1 IRONCACHE — The Hardware Realist** (cache lines, DRAM rows, DDR3 timings, prefetch; allergic to pointer chasing)
- Round: `02_selection_problem` — bottleneck: deciding WHICH k of N units/params to touch must cost far less than O(N); dense scoring of all N units is the banned wall
- Subspace: memory hierarchy, data layout, locality, access-pattern engineering — array-layout trees, blocked routing, contiguous group tests
- Compliance: every route is COMPUTED from state (R1: no stored lookup of which unit), bounded state (R2), executed ops counted (R3), bytes counted separately (R4), scalar-CPU realistic (R6), toy-scale testable ≤120s (R7). No idea scores all N parameters.

001. Eytzinger Gate Tree — implicit multiway gate tree in heap array layout; child addresses are pure index arithmetic, no pointers — descent costs O(B·log_B N) ops and ~log_B N cache lines, flat as N grows — family: layout
002. vEB Recursive Router — van Emde Boas recursive block ordering so each descent level spans only a few pages — selection shrinks toward log-log levels of tiny contiguous scans — family: layout
003. Line-Granular Super-Blocks — one learned gate per 64-byte weight line, lines pre-aggregated into super-blocks so only super-block gates are tested first — selection ops scale with super-blocks, not units — family: layout
004. Blocked Gate Cascade — gates evaluated as blocked matvecs over contiguous block rows, level by level, each level only over survivors — no random access and ops sum over shrinking survivor sets — family: layout
005. Learned Bound Head — tiny per-top-level-block net predicts a trained over-estimate (score+delta) of its best unit — prune blocks whose bound misses the incumbent kth score — family: hierarchical
006. Ball-Tree Cauchy Descent — array-stored ball tree over unit vectors; node bound |q·c|+||q||·r drives best-first descent — exact top-k visiting only balls that can contain it — family: hierarchical
007. Quota-Split Descent — parent splits quota k proportionally to computed child scores; descent halts when quotas exhaust — O(k·B) ops independent of N, no thresholds to tune — family: hierarchical
008. Bounded Best-First Heap — fixed 2B-slot heap of computed child scores expanded until k leaves win — exact tree top-k with bounded frontier memory and ops — family: hierarchical
009. Epsilon-Margin Guard — expand any node whose computed score is within epsilon of the running kth-best; epsilon adapted online to hold recall >= 0.99 — the fidelity dial that makes approximate trees safe — family: update-rule
010. Sibling Repair Pass — after tree top-k, rescore only the sibling frontier (<= k·log_B N units) to recover missed true top-k — recall insurance at logarithmic extra cost — family: hierarchical
011. Int8 Resident Gate Tree — all gate levels stored int8 so routing lives in L1 while fp32 weights stay in DRAM — selection ops tiny and cache-flat across the N sweep — family: quantization
012. SWAR Top-Level Argmax — eight int8 top-level gates packed per 64-bit word; word-level max via SWAR (no SSE needed) — coarse winner scan at word throughput, refine winners only — family: quantization
013. Majority-Bit Signature Hierarchy — learned 64-bit unit signatures OR-ed into block bits then super-block bits one-time; query-sign XOR+popcount ranks super-blocks — branchless word tests per node, contiguous — family: quantization
014. Precision Cascade — candidates pass an int1 test, survivors an int4 test, survivors an fp32 test; each stage computed only for survivors — geometric candidate shrink with contiguous stages — family: quantization
015. Int4 Residual Gates — gate = block-mean score plus per-unit int4 residual loaded only for selected blocks — routing bytes and fine-gate ops shrink while detail survives — family: quantization
016. 8-Dim Routing Projection — all gate scores computed on one learned 8-dim projection of the query, computed once per token — block scoring costs 8 MACs regardless of d or N — family: reformulation
017. One-Projection-All-Levels — the same projected query reused at every tree level; levels differ only in int8 bias vectors — routing ops collapse to G·8 plus depth·children — family: amortization
018. Orthogonalized Blocks — one-time Jacobi rotation of the layout so block centroids are near-orthogonal — coarse block scores decouple, making cheap group tests recall-safe — family: layout
019. Sticky Path Reuse — reuse last token's tree path while its computed margin test passes; recompute from root only on collapse — amortized O(depth) ops on stable tokens — family: amortization
020. Resume-From-Depth Descent — a new token resumes descent from the deepest node whose computed gate still wins, backtracking only on failure — walk-up/walk-down costs proportional to path change, not N — family: amortization
021. Temporal Blocks, Fresh Units — block-level picks carried in bounded state, unit-level picks inside blocks recomputed fresh each token — reuse where variance is low, compute where it matters — family: state-design
022. Incumbent Challenge — previous k winners rescored (k ops) plus computed challengers from sibling blocks; admission only by beating an incumbent — bounded working set, every member re-tested — family: state-design
023. Decaying Block Histogram — fixed-size EMA of block usage computed every token to order the descent — early exit arrives sooner; blocks still re-tested, so no stale lookup — family: state-design
024. Delta-Gated Rescore — rescore a block only when its fresh cheap score exceeds the decayed incumbent minimum; max tracked over visited deltas only — rescoring work sublinear across tokens — family: update-rule
025. Zoom Ladder — score units at strides 1024 to 32 to 1, each zoom confined to windows around coarse winners — ops about N/1024 plus window work, log-log slope well under 1 — family: hierarchical
026. Morton-Order Blocks — units laid on a Z-order curve of two learned feature axes so 2D neighborhoods are 1D contiguous — descent keeps locality on both axes at once — family: layout
027. Hilbert Segment Routing — experts placed along a Hilbert curve over computed 2D query coordinates; only the local curve segment is scored — selection cost = fixed segment length, O(1) in N (wild) — family: layout
028. Angular Sector Sort — units sorted by learned gate-weight angle one-time; computed query direction bisects the sorted array, sector refined — O(log N) contiguous binary search, zero pointer chasing — family: layout
029. Transposed Gate Bank — gate matrix stored transposed so the coarse pass is d sequential streaming accumulations — same op count but all-contiguous bytes (R4-clean complement) — family: layout
030. Prior-Ordered Early Exit — blocks streamed in descending learned static prior; stop when the computed incumbent bound proves the rest cannot qualify — sublinear scan when priors are tight, exact when not — family: layout
031. Dual-Rank Fusion — a block qualifies only if high in both cheap partial rankings (mean-dot rank AND norm-ladder rank) — rank-intersection pruning with no bound algebra — family: reformulation
032. Huge-Fanout Two-Level — top level = 256 int8 gates for N=1e6 (fanout 4096), one page total; descend winners only — slope about log_4096 N = 0.1 — family: hierarchical
033. L1-Sized Top Level — top gate level sized to fit 32KB of int8 in L1, deeper levels sized to L2 — every routing level is cache-resident by construction — family: layout
034. Roofline Fanout Tuning — fanout per level chosen so one level's scoring matches one DRAM burst or page — ops minimized against measured bus and page geometry — family: layout
035. Top-Level Histogram Selection — the <= 256 top-level int8 scores bucketed into 256 counters; walk buckets from the top until k collected, refine those blocks — selection = 256 evals plus counter walk — family: other
036. Prior-Proportional Probing — each token samples c·k blocks with probability proportional to a learned static prior via computed PRNG; only samples scored finely — recall tunable via c with ops independent of N (wild) — family: event-driven
037. Knockout Halving — each level keeps the top half of blocks by computed score until <= k remain — total ops B + B/2 + ... = 2B with B tiny at the top — family: hierarchical
038. Winner-Bracket Replay — single-elimination bracket over block winners yields top-1; runner-up paths replayed for top-k — fixed bracket size regardless of N — family: hierarchical
039. Register Min-Replace — streaming block winners into a fixed k-register array with branchless min-replace — zero heap pointers, one compare per block — family: layout
040. Sequential Without-Replacement Picks — pick a group via its gate, then each next pick from a tiny conditional gate over remaining groups — selection = k small computed steps, never an N-wide scan — family: state-design
041. Learned Pick Chain — after the first routed pick, a small chain network emits the remaining picks directly — k-1 picks become constant-cost computed emissions (wild) — family: state-design
042. Median-of-Medians Select — exact linear-time select over the top level's <= 4096 block scores (fanout-capped), refine winners — guaranteed O(top) worst case with no randomness — family: reformulation
043. Pivot-State Quickselect — computed partition pivots kept as bounded state; re-partition only the sides whose bounds straddle this token's threshold — amortized O(1) on stable queries — family: amortization
044. Fractional Cascading Levels — each level's sorted child scores pre-filter the next level's search — per-level comparisons drop below log B — family: layout
045. Subspace-Tight Bounds — block upper bound uses ||q_P||·max||w|| with q_P the query projected into the block's learned subspace — tighter bounds prune harder at equal recall — family: factorization
046. Mean+Spread Bounds — block upper bound = |q·mean| + ||q||·spread with mean and spread static per block — Chebyshev-style pruning from two static scalars per block — family: hierarchical
047. Batch-Shared Root — a token batch computes root-level gates once; per-token divergence begins at level 2 — routing ops per token drop by the root factor — family: amortization
048. Union-Bound Batch Prune — a batch of queries prunes blocks jointly against the max-over-batch bound — one pass serves all eight tokens — family: amortization
049. Arithmetic Prefetch Walk — next level's child cache line computed arithmetically and prefetched while the current level compares — descent latency hidden with op count unchanged (honest bytes win) — family: layout
050. Gate-Expert Overlap — selected block's children gate scores computed while its matvec runs on the already-resident query — gate cost hides inside expert compute — family: layout
051. Next-State Speculative Path — the tree path for a bounded predicted next state is computed ahead so the next token's routing lines are warm — prefetch from computed prediction, no lookup (R2-safe) — family: amortization
052. Co-Activation Layout Learning — offline permutation groups units by routing co-occurrence so tree siblings fire together — sharp coarse gates deepen pruning at fixed recall — family: layout
053. Norm-Sorted In-Block Order — units ordered by learned weight norm inside each block so per-block max-norm bounds are tight — the cheap bound becomes aggressive for free — family: layout
054. Nested Prefix Ordering — units ordered by learned nested importance; choosing k = choosing one computed depth scalar, prefix read directly — O(1) selection; fidelity = measured nesting quality (wild) — family: layout
055. Keep-Run Emission — layout clusters never-selected units; the router descends a run-boundary tree and emits contiguous keep-runs (start,stride) — selection output collapses to a few run headers — family: reformulation
056. Stride Arithmetic Router — selected indices = (start, stride, count) regressed from state as three scalars; layout co-trained so top-k approximates arithmetic runs — O(1) selection ops (wild) — family: reformulation
057. Bit-Slice Radix Routing — internal tree nodes replaced by direct bit-slices of the learned projected query; the path is a cascade of bit extractions — zero dot products on internal nodes, O(depth) ops — family: hierarchical
058. Bitplane Rank Descent — units ranked into learned significance bitplanes; the router picks the cutoff plane then descends within it — top-k found by plane descent, not unit scan — family: hierarchical
059. Packed Pass-Bit Words — top-level pass/fail bits packed 64 per word; candidate count from popcount prefix over words — candidate set built with word ops before any fine scoring — family: quantization
060. Sign-XOR Block Test — block relevance = popcount(query_sign XOR block_sign) with sign words contiguous — branchless one-op group test at word speed — family: quantization
061. Bit-Reversed Sibling Adjacency — level order permuted so siblings occupy adjacent cache lines; each descent level is one contiguous read — minimal misses per level, flat byte cost — family: layout
062. Bank-Colored Placement — expert blocks colored across DRAM banks by routing frequency so parallel block probes don't collide — routing bytes move without bank conflicts — family: layout
063. Row-Local Expert Bundles — co-routed experts share a DRAM row; the router selects rows and amortizes row activation across experts — byte cost per selection amortized by geometry — family: layout
064. Huge-Page Expert Regions — expert blocks aligned to 4MB pages so one selection touches one TLB entry — routing TLB misses engineered away on Pentium-class hardware — family: layout
065. Gate-Weight Line Fusion — each cache line holds a block's gate scalar plus its first weight rows — scoring and using a block share a single fetch — family: layout
066. Contiguous Dispatch Slices — selected blocks write into pre-partitioned contiguous output slices computed by index math — selection's write side stays contiguous, no scatter (R4-clean) — family: layout
067. Hybrid N Crossover — dense block scan below a measured crossover N, tree descent above it — the per-N cheapest mechanism, with the crossover measured not assumed — family: layout
068. Depth-Stepped Fanout — fanout 16 on register-resident shallow levels, 64 on line-resident deep levels — fanout matched to actual register/cache geometry per depth — family: layout
069. Recurrent Router Cell — a tiny recurrent cell emits per-level descent decisions from bounded routing state — O(depth) computed ops with fixed state size (R2-safe) — family: state-design
070. Factored Query Slices — after a learned permutation each block gate depends only on its query slice; barely-changed slices skip rescoring — recomputation cost tracks query change, not N — family: reformulation
071. k-Slot Consistency Alarm — winners' true scores recomputed (k ops) and compared to coarse scores; a large mismatch triggers one-level expansion — built-in fidelity detector at constant overhead — family: update-rule
072. Online Threshold Calibration — per-level pruning thresholds adapted each token from the gap between achieved and target k — selection count tracks k without fixed epsilon — family: update-rule
073. Score-Trie Priority Queue — computed int8 block scores inserted into a fixed 256-leaf bit-trie; extract-max pops in 8 bit-steps per winner — comparison-free priority queue in pure bit ops — family: hierarchical
074. Static Quantile Ladder — learned one-time score quantiles form a ladder; each block's computed coarse score snaps to a rung, only top rungs refined — rung placement replaces per-token histograms — family: hierarchical
075. Nested-Target Cascade Training — gate levels trained with nested targets so a winner's child is always scored next — descent monotonicity holds structurally, recall failures designed out — family: update-rule
076. Soft Top-k Joint Training — gate levels trained jointly with a soft top-k relaxation so coarse and fine ranks align during learning — recall emerges from the update rule, not lookup — family: update-rule
077. Rank-Consistency Penalty — penalty whenever a block gate's ordering disagrees with in-block unit scores computed on the fly — keeps coarse scores honest as pruning keys — family: update-rule
078. Learned Cell Point-Location — units partitioned into learned Voronoi cells; routing = point location of computed query coordinates via a cell tree — selection is an O(log cells) search — family: hierarchical
079. Entropy-Adaptive Width — nodes with high computed child-score entropy expand extra children; confident nodes take one argmax child — adaptive width spent only where uncertainty lives — family: hierarchical
080. Fixed-Slot Working Set — a 64-slot selection working set with computed margin-LRU replacement — bounded state (R2) with routing computed from slots plus fresh tests — family: state-design
081. Stochastic Slot Refresh — each token swaps one slot for a score-proportional computed challenger — bounded exploration preserves recall without global scans — family: state-design
082. Stateless Scratch Arena — all candidate scores live in one fixed 2KB scratch arena reused per token; zero persistent routing state — selection as a pure function of input (R2-clean) — family: state-design
083. Priority-Keyed Implicit Treap — units array-ordered by learned routing priority (treap order), rebuilt offline between phases — balanced descent depth with no runtime pointer churn — family: layout
084. Selection-Free Layer Handoff — the previous layer's computed block statistics (a byproduct) select the next layer's blocks — no separate gate pass exists at all — family: amortization
085. Argmax-Only Layer Floor — a k=1 layer measures the selection cost floor: one descent, no candidate list — establishes the minimum executable selection to compare against — family: hierarchical
086. Geometric Budget Decay — each layer declares a static budget k_b decaying geometrically with depth; quota descent enforces the total — total selection ops bounded by sum of k_b·B — family: hierarchical
087. Gain x Overlap Factorization — score_b = static int8 gain_b times dynamic overlap(q, block); the dynamic term computed only where the static prefilter passes — two-factor split shrinks dynamic work — family: factorization
088. Anytime Deadline Selection — blocks streamed in static prior order under a hard op deadline; returns the current top-k with a computed confidence label — selection cost chosen by budget, recall reported honestly — family: reformulation
089. Beacon Direction Test — each block keeps its strongest learned unit direction (static, one-time); coarse score = q·beacon — a one-dot group test via a single extreme vector per block — family: hierarchical
090. Self-Organizing Hot Region — blocks unused for many computed tokens migrate to a cold tail; the hot region stays small and contiguous — layout adapts from measured usage so scans shrink — family: layout
091. Recall-Ledger Exit — maintain a computed lower bound on achieved recall from calibrated bound tightness; stop descending when the ledger reads >= 0.99 — early exit driven by measured fidelity, not guesswork — family: update-rule
092. Schmitt-Trigger Blocks — blocks enter the active set above an entry threshold and leave only below a lower exit threshold, computed each token — hysteresis kills rescoring churn at the selection boundary — family: event-driven
093. Power-of-Two Gate Scales — gates quantized to power-of-two scales so score comparison reduces to exponent byte comparison — the per-block test becomes a single byte compare, no multiply — family: quantization
094. Duplicate Coarse Mirror — a compressed int8 mirror of all block gates kept contiguous purely for routing; fp32 originals touched only for winners — routing bandwidth decoupled from weight bandwidth — family: quantization
095. Verify-Resume Loop — refine the winners, then compare the kth score against computed bounds of unexplored blocks; resume descent only if threatened — a closed loop that guarantees recall with a measured expansion count — family: hierarchical
096. Query Quantized Once — the query is quantized to int8 once per token; every gate dot product runs int8 x int8 with fp32 accumulate — routing arithmetic at byte cost on every level — family: quantization
097. Grandparent Feature Reuse — each node's gate reuses its parent's already-computed child scores as cheap features — deeper levels need no new query projection — family: amortization
098. Adversarial Margin Floor — routing trained with a worst-case query-perturbation term so prune margins survive distribution shift — recall robustness engineered into the gate objective — family: update-rule
099. Demand-Event Rescore — blocks are re-scored only when the consuming layer's computed demand signal (e.g., residual magnitude) exceeds tau — selection work tracks downstream need; idle paths sleep — family: event-driven
100. Cross-Layer Gate Tying — one computed coarse gate pass serves several consecutive layers via learned gate tying — routing amortized across layers, ops per token cut by the tie factor — family: amortization

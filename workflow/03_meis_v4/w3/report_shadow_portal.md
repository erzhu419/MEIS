# Wave 3 Track 8A · Standalone shadow portal

Implemented all eight R4 arms and the optional compact R3 curriculum. The runner defaults to native R4, the development split, 800 successful updates and separate training and evaluation seeds. Each split records an ordered scene ID hash. FP16 retries reuse the same minibatch.

## Method

- The shadow path scores Wave 1 public peers only at visited vertical parents. It excludes unavailable, visited and duplicate destinations. The allocator, route loss, radius penalty, costs and payload reads remain vertical. The zero-valued corrections sum immediately before view adaptation, the first consumer of accumulated evidence.
- Sham rotates eligible public endpoints within each request and directory level after filtering. Each slot keeps its original toll. The degenerate fraction counts destinations still in that request's original offer set, including singleton buckets. Active rows count request and routing-round pairs with a legal edge.
- The runner reports the KL diagnostic for every arm. Only B and SB add it to training loss. Entropy averages the live gate entropies within each query before averaging queries. Maximum chart mass uses the aggregate gate distribution.
- Stripping rebuilds the original vertical executor with frozen weights. The physical H bridge retains actual routing edges and does not support lossless stripping.

## CPU verification

All 34 shadow tests passed. All 22 Track 3B and Wave 3 contract tests also passed. Fixed-weight logit error was exactly zero within each curvature setting. Active shadow gradients changed the scorer, null-detach matched every vertical gradient, and mutations of unpaid donor bytes and future tokens left shadow offers unchanged. Export preserved logits and width.

All eight arms completed a two-update FP16 smoke run at 4,096 tokens with one pair per batch and one evaluation pair at each of 4,096 and 16,384. The mixed shadow arms each made eight proposals and fixed S made four. All shadow arms recorded zero hard hops and zero evaluation proposals. Peak evaluation route width was 20 for every vertical and shadow arm. The physical bridge matched Wave 1 on a separate fixture with actual hops.

The protected diff against `744ff24` was empty. CUDA was unavailable. The full three-seed development screen and confirmation runs remain unevaluated, so these checks establish implementation behavior only.

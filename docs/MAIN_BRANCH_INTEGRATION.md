# Main-branch integration baseline

This branch is prepared to merge the integration/server algorithm foundation
into `main`, while retaining the RL verifier and rollout primitives already
merged there.

Included domains:
- General algorithms: graph search, linear algebra, optimization, ranking,
  scoring, retrieval and preference adaptation.
- Reliable integration: bounded retry/backoff, retry budgets, token bucket,
  GCRA, circuit breaker and process-local idempotency.
- Server primitives: round robin, smooth weighted round robin, power-of-two
  choices, EWMA latency selection, consistent hashing and LRU cache.
- Learning foundations: exact/numeric verifiers, GAE/PPO reference math and
  version-aware in-process rollout queue.

These are tested library primitives, not a distributed production service.
The idempotency store and rollout queue are process-local; load-balancing
policies do not provide service discovery, health checks or a network proxy.

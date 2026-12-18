# VANTHEX Fusion Evaluation Engine v1

## Positioning

The evaluation engine is a cross-domain measurement and scoring layer. It is
not a server load balancer, model router, autonomous learner, or raw-media
understanding model. It evaluates calibrated outputs produced by domain
algorithms and adapters.

The existing VXF scheduler, EWMA latency selector, and MultiDomainFusion
candidate ranker remain separate baselines. A later adapter may translate
evaluation reports into routing inputs, but this evaluator never performs routing.

## Pipeline

```text
domain algorithm / service
    -> metric adapter and calibration
    -> MetricSpec (domain, range, direction, weight)
    -> observation + confidence
    -> EWMA smoothing
    -> freshness filtering
    -> confidence-weighted score + coverage
    -> EvaluationReport
    -> downstream policy (optional)
```

## Metric contract

Each metric has a stable name, domain, finite calibration range, direction,
and non-negative weight. Lower normalized scores always indicate better
performance. Lower-is-better metrics use min-max scaling; higher-is-better
metrics invert the normalized value.

Each observation includes confidence in [0, 1]. Confidence is smoothed using
the EWMA coefficient. Stale observations are excluded after max_age_seconds;
set it to None only when the caller manages freshness.

For normalized cost x_i, configured weight w_i, and confidence q_i:

score = sum(x_i * w_i * q_i) / sum(w_i * q_i)

coverage = sum(observed w_i * q_i) / sum(all configured w_i)

Scores are in [0, 1], lower is better. Missing or stale metrics are not
imputed. A report below min_coverage is marked insufficient_data; callers
must not treat it as a pass. Hard safety requirements remain separate.

## API

- MetricSpec: metric schema and calibration contract.
- FusionEvaluationEngine.observe(subject_id, metric, value, confidence):
  add a measurement.
- evaluate(subject_id): return score, coverage, status, and per-metric detail.
- set_weights(...): explicit replacement of weights; no automatic SLA learning.
- reset(subject_id=None): clear accumulated observations.

## Domain separation

The same engine can evaluate server, AI, spatial, perception, audio, and video
systems, but their metrics must be defined separately and calibrated to
meaningful ranges. Do not compare raw latency, logits, IoU, localization error,
audio quality, or model confidence without a domain-specific metric contract.
Do not combine incompatible objectives without a documented policy.

## Experimental evidence

The reported 30,000-request VXF/EWMA study motivates keeping latency and error
feedback, leaving queue weight configurable (default zero in the server
scheduler), and retaining switching hysteresis in the scheduler. Those
observations are workload-specific. They do not establish universal weights
for other domains and do not prove that this evaluator improves production
outcomes.

## Limitations

This v1 implementation is an in-process Python evaluator. It has no durable
storage, distributed aggregation, authenticated telemetry ingestion,
uncertainty covariance propagation, automatic metric calibration, causal
attribution, or autonomous policy learning. Callers are responsible for
source/model versioning and hard safety gates.

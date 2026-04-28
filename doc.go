// Package bayex provides online Bayesian machine learning primitives for Go.
//
// All models are stateful and update incrementally in O(1) — no raw data is
// ever stored. Every estimate comes with a 90% credible interval. The full
// learned state marshals to JSON and restores exactly.
//
// # A/B Testing
//
// Use [NewBinaryABTest] for conversion-rate experiments (0/1 values) and
// [NewContinuousABTest] for revenue, latency, or any real-valued metric.
// [ABTest.Analyze] returns per-variant posterior statistics and a Monte Carlo
// P(best) across all variants.
//
// # Online Predictive Model
//
// [New] creates a logistic regression model that learns from [Observation]
// values online. Features may be continuous (float), categorical (string), or
// boolean — the type is detected automatically. [Model.Predict] returns a
// calibrated probability with a 90% credible interval and a ranked list of
// contributing factors.
//
// When [Observation.Measured] comes from a continuous distribution, normalise
// it to [0, 1] first using [MinMaxScaler] or [StandardScaler].
//
// # Serialisation
//
//	weights, _ := json.Marshal(m.Weights())   // save
//	var w bayex.Weights
//	json.Unmarshal(data, &w)
//	m = bayex.NewFromWeights(&w)              // restore
package bayex

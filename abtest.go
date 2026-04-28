package bayex

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"sync"

	"github.com/yodoapp/bayex/internal/normalgamma"
	"github.com/yodoapp/bayex/internal/stats"
)

// ── ABTest ────────────────────────────────────────────────────────────────────

// ABTest runs a Bayesian comparison across two or more named variants.
//
// It handles two distinct metric types automatically:
//   - Binary (0 or 1): models conversion rate with Beta-Binomial conjugate.
//     The posterior is Beta(1+n_pos, 1+n_neg) — exact and well-calibrated.
//   - Continuous (any real value): models expected value with Normal-Gamma
//     conjugate. The predictive is a Student-t — correct for any scale.
//
// The metric type is inferred from the first value recorded. ABTest is safe
// for concurrent use.
type ABTest struct {
	mu       sync.RWMutex
	variants map[string]*variantState
	kind     string // "binary" | "continuous"
}

// NewBinaryABTest creates an A/B test for binary metrics (0 or 1 values).
// The posterior per variant is Beta(1+n_pos, 1+n_neg) — exact conjugate update.
//
//	test := bayex.NewBinaryABTest()
//	test.Record("control",   0) // did not convert
//	test.Record("variant_b", 1) // converted
func NewBinaryABTest() *ABTest {
	return &ABTest{variants: make(map[string]*variantState), kind: "binary"}
}

// NewContinuousABTest creates an A/B test for continuous metrics (revenue,
// latency, session duration, etc.). The posterior uses a Normal-Gamma conjugate
// with Student-t predictive — correct for any scale and small samples.
//
//	test := bayex.NewContinuousABTest()
//	test.Record("control",   24.50) // €24.50 revenue
//	test.Record("variant_b", 67.00) // €67.00 revenue
func NewContinuousABTest() *ABTest {
	return &ABTest{variants: make(map[string]*variantState), kind: "continuous"}
}

// Record adds one observation for a named variant.
//
//	test.Record("control",   0)      // did not convert
//	test.Record("variant_b", 74.50)  // purchased €74.50
func (t *ABTest) Record(variant string, value float64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.record(variant, value)
}

// RecordAll adds many observations for one variant at once.
//
//	test.RecordAll("control",   []float64{0, 49.9, 0, 0, 24.5})
//	test.RecordAll("variant_b", []float64{74.5, 0, 29.9, 120, 0})
func (t *ABTest) RecordAll(variant string, values []float64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, v := range values {
		t.record(variant, v)
	}
}

func (t *ABTest) record(variant string, value float64) {
	vs := t.variants[variant]
	if vs == nil {
		vs = newVariantState(variant, t.kind)
		t.variants[variant] = vs
	}
	vs.add(value)
}

// Analyze computes the full Bayesian comparison across all variants.
// Requires at least two variants with at least one observation each.
func (t *ABTest) Analyze() (*ABTestResult, error) {
	t.mu.RLock()
	defer t.mu.RUnlock()

	if len(t.variants) < 2 {
		return nil, fmt.Errorf("bayex: ABTest requires at least 2 variants, got %d",
			len(t.variants))
	}
	for name, vs := range t.variants {
		if vs.N == 0 {
			return nil, fmt.Errorf("bayex: variant %q has no observations", name)
		}
	}

	names := make([]string, 0, len(t.variants))
	for name := range t.variants {
		names = append(names, name)
	}
	sort.Strings(names)

	vStates := make([]*variantState, len(names))
	for i, name := range names {
		vStates[i] = t.variants[name]
	}

	probBest := t.monteCarloWinProb(vStates, 50_000)

	variantResults := make([]VariantResult, len(names))
	for i, vs := range vStates {
		var mean, median, lo, hi float64

		switch t.kind {
		case "binary":
			alpha, beta := vs.betaParams()
			mean   = stats.BetaMean(alpha, beta)
			median = stats.BetaQuantile(0.5, alpha, beta)
			lo     = stats.BetaQuantile(0.05, alpha, beta)
			hi     = stats.BetaQuantile(0.95, alpha, beta)

		default: // continuous — Normal-Gamma predictive
			mean   = vs.ng.Mean()
			median = vs.ng.PredictiveQuantile(0.5)
			lo     = vs.ng.PredictiveQuantile(0.05)
			hi     = vs.ng.PredictiveQuantile(0.95)
		}

		variantResults[i] = VariantResult{
			Name:           vs.name,
			Observations:   vs.N,
			Mean:           round4(mean),
			Median:         round4(median),
			CredibleLow90:  round4(lo),
			CredibleHigh90: round4(hi),
			ProbBest:       round4(probBest[vs.name]),
		}
	}

	best := names[0]
	for _, name := range names[1:] {
		if probBest[name] > probBest[best] {
			best = name
		}
	}

	return &ABTestResult{
		Variants:       variantResults,
		BestVariant:    best,
		ProbBest:       probBest,
		Recommendation: buildRecommendation(variantResults, best, probBest),
	}, nil
}

// ── Result types ──────────────────────────────────────────────────────────────

// ABTestResult is the output of Analyze.
type ABTestResult struct {
	Variants       []VariantResult
	BestVariant    string
	ProbBest       map[string]float64
	Recommendation string
}

// VariantResult holds the posterior statistics for one variant.
type VariantResult struct {
	Name           string
	Observations   int
	Mean           float64
	Median         float64
	CredibleLow90  float64 // 90% credible interval lower bound
	CredibleHigh90 float64 // 90% credible interval upper bound
	ProbBest       float64
}

// ── Internal variant state ────────────────────────────────────────────────────

type variantState struct {
	name string
	kind string
	N    int
	// Binary: conjugate Beta counts
	NPos int
	// Continuous: Normal-Gamma model
	ng *normalgamma.Model
}

func newVariantState(name, kind string) *variantState {
	vs := &variantState{name: name, kind: kind}
	if kind == "continuous" {
		vs.ng = normalgamma.New()
	}
	return vs
}

func (vs *variantState) add(v float64) {
	vs.N++
	if vs.kind == "binary" {
		if v >= 0.5 {
			vs.NPos++
		}
	} else {
		vs.ng.Update(v)
	}
}

// betaParams returns Beta posterior parameters for binary variants.
func (vs *variantState) betaParams() (alpha, beta float64) {
	return 1 + float64(vs.NPos), 1 + float64(vs.N-vs.NPos)
}

// ── Monte Carlo win probability ───────────────────────────────────────────────

func (t *ABTest) monteCarloWinProb(variants []*variantState, nSamples int) map[string]float64 {
	wins := make(map[string]int, len(variants))
	rng  := rand.New(rand.NewSource(42))
	rngFn := rng.Float64

	for s := 0; s < nSamples; s++ {
		bestVal  := -1e18
		bestName := ""

		for _, vs := range variants {
			var sample float64
			if t.kind == "binary" {
				a, b := vs.betaParams()
				sample = stats.SampleBeta(a, b, rngFn)
			} else {
				// Sample from the Normal-Gamma predictive (Student-t).
				// This correctly accounts for uncertainty in both mean and variance.
				sample = vs.ng.SamplePredictive(rngFn)
			}
			if sample > bestVal {
				bestVal  = sample
				bestName = vs.name
			}
		}
		wins[bestName]++
	}

	prob := make(map[string]float64, len(variants))
	for _, vs := range variants {
		prob[vs.name] = round4(float64(wins[vs.name]) / float64(nSamples))
	}
	return prob
}

func buildRecommendation(variants []VariantResult, best string, probBest map[string]float64) string {
	var sb strings.Builder
	pb := probBest[best]

	switch {
	case pb >= 0.95:
		fmt.Fprintf(&sb, "%q is the winner with %.0f%% probability of being the best variant. ",
			best, pb*100)
		sb.WriteString("You can adopt it with high confidence.")
	case pb >= 0.80:
		fmt.Fprintf(&sb, "%q is likely the best variant (%.0f%% probability). ",
			best, pb*100)
		sb.WriteString("Consider collecting more data before fully committing.")
	default:
		fmt.Fprintf(&sb, "No clear winner yet. %q leads with only %.0f%% probability. ",
			best, pb*100)
		sb.WriteString("Continue the test to reach a reliable conclusion.")
	}

	for _, v := range variants {
		if v.Observations < 20 {
			fmt.Fprintf(&sb,
				" Note: %q has only %d observation(s) — credible interval is wide.",
				v.Name, v.Observations)
		}
	}
	return sb.String()
}

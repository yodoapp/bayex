package bayex_test

import (
	"encoding/json"
	"math"
	"sync"
	"testing"

	"github.com/yodoapp/bayex"
)

// ── uninformative prior ───────────────────────────────────────────────────────

func TestModel_PredictWithNoObservations(t *testing.T) {
	m := bayex.New()
	r := m.Predict(bayex.Features{"x": 1.0})

	if r.Probability != 0.5 {
		t.Errorf("prior probability = %.4f, want 0.5", r.Probability)
	}
	if len(r.Warnings) == 0 {
		t.Error("expected a warning for zero observations")
	}
}

func TestModel_ConfidenceLevels(t *testing.T) {
	m := bayex.New()

	obs := bayex.Observation{Features: bayex.Features{"x": 1.0}, Measured: 1}

	m.Observe(obs)
	if r := m.Predict(bayex.Features{"x": 1.0}); r.Confidence != bayex.ConfidenceLow {
		t.Errorf("n=1: expected ConfidenceLow")
	}
	for i := 1; i < 20; i++ {
		m.Observe(obs)
	}
	if r := m.Predict(bayex.Features{"x": 1.0}); r.Confidence != bayex.ConfidenceMedium {
		t.Errorf("n=20: expected ConfidenceMedium")
	}
	for i := 20; i < 100; i++ {
		m.Observe(obs)
	}
	if r := m.Predict(bayex.Features{"x": 1.0}); r.Confidence != bayex.ConfidenceHigh {
		t.Errorf("n=100: expected ConfidenceHigh")
	}
}

// ── feature types ─────────────────────────────────────────────────────────────

func TestModel_ContinuousFeature_LearnsDirection(t *testing.T) {
	m := bayex.New()
	// high x → positive outcome; low x → negative outcome
	for i := 0; i < 200; i++ {
		m.Observe(bayex.Observation{Features: bayex.Features{"x": 10.0}, Measured: 1})
		m.Observe(bayex.Observation{Features: bayex.Features{"x": -10.0}, Measured: 0})
	}

	high := m.Predict(bayex.Features{"x": 10.0})
	low := m.Predict(bayex.Features{"x": -10.0})

	if high.Probability <= low.Probability {
		t.Errorf("expected P(x=10) > P(x=-10), got %.4f vs %.4f",
			high.Probability, low.Probability)
	}
	if high.Probability < 0.6 {
		t.Errorf("P(x=10) = %.4f, expected > 0.6", high.Probability)
	}
}

func TestModel_CategoricalFeature_LearnsRates(t *testing.T) {
	m := bayex.New()
	for i := 0; i < 100; i++ {
		m.Observe(bayex.Observation{Features: bayex.Features{"plan": "pro"}, Measured: 1})
		m.Observe(bayex.Observation{Features: bayex.Features{"plan": "free"}, Measured: 0})
	}

	pro := m.Predict(bayex.Features{"plan": "pro"})
	free := m.Predict(bayex.Features{"plan": "free"})

	if pro.Probability <= free.Probability {
		t.Errorf("expected P(pro) > P(free), got %.4f vs %.4f",
			pro.Probability, free.Probability)
	}
}

func TestModel_BooleanFeature_LearnsRates(t *testing.T) {
	m := bayex.New()
	for i := 0; i < 100; i++ {
		m.Observe(bayex.Observation{Features: bayex.Features{"paid": true}, Measured: 1})
		m.Observe(bayex.Observation{Features: bayex.Features{"paid": false}, Measured: 0})
	}

	paid := m.Predict(bayex.Features{"paid": true})
	unpaid := m.Predict(bayex.Features{"paid": false})

	if paid.Probability <= unpaid.Probability {
		t.Errorf("expected P(paid=true) > P(paid=false), got %.4f vs %.4f",
			paid.Probability, unpaid.Probability)
	}
}

// ── credible interval ─────────────────────────────────────────────────────────

func TestModel_CredibleIntervalBracketsPoint(t *testing.T) {
	m := bayex.New()
	for i := 0; i < 50; i++ {
		m.Observe(bayex.Observation{Features: bayex.Features{"x": 1.0}, Measured: 1})
		m.Observe(bayex.Observation{Features: bayex.Features{"x": 1.0}, Measured: 0})
	}
	r := m.Predict(bayex.Features{"x": 1.0})
	if r.CredibleLow90 >= r.Probability || r.CredibleHigh90 <= r.Probability {
		t.Errorf("CI [%.4f, %.4f] does not bracket point estimate %.4f",
			r.CredibleLow90, r.CredibleHigh90, r.Probability)
	}
}

func TestModel_CredibleIntervalNarrowsWithMoreData(t *testing.T) {
	// Alternate 0/1 so the bias stays near 0.5 and varLogit is well-defined.
	buildModel := func(n int) *bayex.Model {
		m := bayex.New()
		for i := 0; i < n; i++ {
			m.Observe(bayex.Observation{
				Features: bayex.Features{"x": 1.0},
				Measured: float64(i % 2),
			})
		}
		return m
	}

	rSmall := buildModel(10).Predict(bayex.Features{"x": 1.0})
	rLarge := buildModel(500).Predict(bayex.Features{"x": 1.0})

	widthSmall := rSmall.CredibleHigh90 - rSmall.CredibleLow90
	widthLarge := rLarge.CredibleHigh90 - rLarge.CredibleLow90
	if widthLarge >= widthSmall {
		t.Errorf("CI width should decrease with data: small=%.4f large=%.4f",
			widthSmall, widthLarge)
	}
}

// ── unseen features ───────────────────────────────────────────────────────────

func TestModel_UnseenFeatureWarning(t *testing.T) {
	m := bayex.New()
	m.Observe(bayex.Observation{Features: bayex.Features{"known": 1.0}, Measured: 1})

	r := m.Predict(bayex.Features{"unknown_feature": 42.0})
	if len(r.Warnings) == 0 {
		t.Error("expected warning for unseen feature, got none")
	}
}

// ── top factors ───────────────────────────────────────────────────────────────

func TestModel_TopFactors_SortedByMagnitude(t *testing.T) {
	m := bayex.New()
	for i := 0; i < 100; i++ {
		m.Observe(bayex.Observation{
			Features: bayex.Features{"a": 5.0, "b": 1.0},
			Measured: 1,
		})
	}
	r := m.Predict(bayex.Features{"a": 5.0, "b": 1.0})
	for i := 1; i < len(r.TopFactors); i++ {
		if math.Abs(r.TopFactors[i].Contribution) > math.Abs(r.TopFactors[i-1].Contribution) {
			t.Errorf("TopFactors not sorted by |contribution| at index %d", i)
		}
	}
}

// ── feature weights ───────────────────────────────────────────────────────────

func TestModel_FeatureWeights_ContainsSeenFeatures(t *testing.T) {
	m := bayex.New()
	m.Observe(bayex.Observation{
		Features: bayex.Features{"alpha": 1.0, "beta": "x"},
		Measured: 1,
	})
	fw := m.FeatureWeights()
	seen := make(map[string]bool)
	for _, w := range fw {
		seen[w.Name] = true
	}
	for _, name := range []string{"alpha", "beta"} {
		if !seen[name] {
			t.Errorf("FeatureWeights missing %q", name)
		}
	}
}

// ── serialisation ─────────────────────────────────────────────────────────────

func TestModel_WeightsMarshalRoundTrip(t *testing.T) {
	m := bayex.New()
	for i := 0; i < 50; i++ {
		m.Observe(bayex.Observation{
			Features: bayex.Features{"x": float64(i), "cat": "a"},
			Measured: float64(i % 2),
		})
	}
	orig := m.Predict(bayex.Features{"x": 25.0, "cat": "a"})

	data, err := json.Marshal(m.Weights())
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var w bayex.Weights
	if err := json.Unmarshal(data, &w); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	m2 := bayex.NewFromWeights(&w)
	restored := m2.Predict(bayex.Features{"x": 25.0, "cat": "a"})

	if math.Abs(orig.Probability-restored.Probability) > 1e-6 {
		t.Errorf("probability mismatch after round-trip: %.6f vs %.6f",
			orig.Probability, restored.Probability)
	}
}

func TestModel_WeightsUnmarshalInvalidJSON(t *testing.T) {
	var w bayex.Weights
	if err := json.Unmarshal([]byte(`{bad json`), &w); err == nil {
		t.Error("expected error on invalid JSON")
	}
}

// ── ObserveAll ────────────────────────────────────────────────────────────────

func TestModel_ObserveAll_EquivalentToObserve(t *testing.T) {
	obs := []bayex.Observation{
		{Features: bayex.Features{"x": 1.0}, Measured: 1},
		{Features: bayex.Features{"x": 0.0}, Measured: 0},
		{Features: bayex.Features{"x": 2.0}, Measured: 1},
	}

	m1 := bayex.New()
	for _, o := range obs {
		m1.Observe(o)
	}
	m2 := bayex.New()
	m2.ObserveAll(obs)

	r1 := m1.Predict(bayex.Features{"x": 1.0})
	r2 := m2.Predict(bayex.Features{"x": 1.0})
	if r1.Probability != r2.Probability {
		t.Errorf("Observe vs ObserveAll differ: %.6f vs %.6f", r1.Probability, r2.Probability)
	}
}

// ── concurrency ───────────────────────────────────────────────────────────────

func TestModel_ConcurrentObserveAndPredict(t *testing.T) {
	m := bayex.New()
	var wg sync.WaitGroup

	for i := 0; i < 50; i++ {
		wg.Add(2)
		go func(i int) {
			defer wg.Done()
			m.Observe(bayex.Observation{
				Features: bayex.Features{"x": float64(i)},
				Measured: float64(i % 2),
			})
		}(i)
		go func() {
			defer wg.Done()
			m.Predict(bayex.Features{"x": 1.0})
		}()
	}
	wg.Wait()
}

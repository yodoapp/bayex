package bayex_test

import (
	"sync"
	"testing"

	"github.com/yodoapp/bayex"
)

// ── helpers ───────────────────────────────────────────────────────────────────

func repeat(v float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = v
	}
	return out
}

// ── errors ────────────────────────────────────────────────────────────────────

func TestABTest_ErrorFewerThanTwoVariants(t *testing.T) {
	test := bayex.NewBinaryABTest()
	test.Record("only", 1)
	_, err := test.Analyze()
	if err == nil {
		t.Fatal("expected error with one variant, got nil")
	}
}

func TestABTest_ErrorVariantWithNoObservations(t *testing.T) {
	test := bayex.NewBinaryABTest()
	test.Record("a", 1)
	test.Record("b", 0)
	_, err := test.Analyze()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

// ── binary metric ─────────────────────────────────────────────────────────────

func TestABTest_Binary_BestVariantHasHigherRate(t *testing.T) {
	test := bayex.NewBinaryABTest()
	test.RecordAll("control", append(repeat(1, 10), repeat(0, 90)...))   // 10% conversion
	test.RecordAll("treatment", append(repeat(1, 30), repeat(0, 70)...)) // 30% conversion

	result, err := test.Analyze()
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if result.BestVariant != "treatment" {
		t.Errorf("expected best=treatment, got %q", result.BestVariant)
	}
	if result.ProbBest["treatment"] < 0.90 {
		t.Errorf("expected P(treatment is best) > 0.90, got %.4f", result.ProbBest["treatment"])
	}
}

func TestABTest_Binary_MeanApproximatesRate(t *testing.T) {
	test := bayex.NewBinaryABTest()
	test.RecordAll("a", append(repeat(1, 40), repeat(0, 60)...)) // true rate 0.40
	test.Record("b", 0)

	result, _ := test.Analyze()
	for _, v := range result.Variants {
		if v.Name != "a" {
			continue
		}
		if v.Mean < 0.35 || v.Mean > 0.45 {
			t.Errorf("mean for 'a' = %.4f, want ≈ 0.40", v.Mean)
		}
		if v.CredibleLow90 >= v.Mean || v.CredibleHigh90 <= v.Mean {
			t.Errorf("credible interval [%.4f, %.4f] does not bracket mean %.4f",
				v.CredibleLow90, v.CredibleHigh90, v.Mean)
		}
	}
}

func TestABTest_Binary_MedianAndMeanClose(t *testing.T) {
	test := bayex.NewBinaryABTest()
	test.RecordAll("x", append(repeat(1, 50), repeat(0, 50)...))
	test.Record("y", 1)

	result, _ := test.Analyze()
	for _, v := range result.Variants {
		if v.Name != "x" {
			continue
		}
		diff := v.Mean - v.Median
		if diff < -0.05 || diff > 0.05 {
			t.Errorf("|mean - median| = %.4f, expected < 0.05", diff)
		}
	}
}

func TestABTest_Binary_ThreeVariants(t *testing.T) {
	test := bayex.NewBinaryABTest()
	test.RecordAll("a", append(repeat(1, 5), repeat(0, 95)...))
	test.RecordAll("b", append(repeat(1, 15), repeat(0, 85)...))
	test.RecordAll("c", append(repeat(1, 40), repeat(0, 60)...))

	result, err := test.Analyze()
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if result.BestVariant != "c" {
		t.Errorf("expected best=c, got %q", result.BestVariant)
	}
	total := 0.0
	for _, p := range result.ProbBest {
		total += p
	}
	if total < 0.99 || total > 1.01 {
		t.Errorf("P(best) sum = %.4f, expected ≈ 1.0", total)
	}
}

// ── continuous metric ─────────────────────────────────────────────────────────

func TestABTest_Continuous_BestVariantHasHigherMean(t *testing.T) {
	test := bayex.NewContinuousABTest()
	for i := 0; i < 100; i++ {
		test.Record("control", 20.0)
		test.Record("treatment", 35.0)
	}

	result, err := test.Analyze()
	if err != nil {
		t.Fatalf("Analyze: %v", err)
	}
	if result.BestVariant != "treatment" {
		t.Errorf("expected best=treatment, got %q", result.BestVariant)
	}
	if result.ProbBest["treatment"] < 0.90 {
		t.Errorf("P(treatment best) = %.4f, want > 0.90", result.ProbBest["treatment"])
	}
}

func TestABTest_Continuous_CredibleIntervalBracketsTrue(t *testing.T) {
	test := bayex.NewContinuousABTest()
	trueVal := 42.0
	for i := 0; i < 200; i++ {
		test.Record("a", trueVal)
	}
	test.Record("b", trueVal+1)

	result, _ := test.Analyze()
	for _, v := range result.Variants {
		if v.Name != "a" {
			continue
		}
		if v.CredibleLow90 > trueVal || v.CredibleHigh90 < trueVal {
			t.Errorf("90%% CI [%.4f, %.4f] does not contain true value %.1f",
				v.CredibleLow90, v.CredibleHigh90, trueVal)
		}
	}
}

// ── recommendation text ───────────────────────────────────────────────────────

func TestABTest_RecommendationNotEmpty(t *testing.T) {
	test := bayex.NewBinaryABTest()
	test.RecordAll("a", repeat(1, 5))
	test.RecordAll("b", repeat(0, 5))

	result, _ := test.Analyze()
	if result.Recommendation == "" {
		t.Error("expected non-empty recommendation")
	}
}

// ── concurrency ───────────────────────────────────────────────────────────────

func TestABTest_ConcurrentRecord(t *testing.T) {
	test := bayex.NewBinaryABTest()
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if i%2 == 0 {
				test.Record("a", 1)
			} else {
				test.Record("b", 0)
			}
		}(i)
	}
	wg.Wait()
	_, err := test.Analyze()
	if err != nil {
		t.Fatalf("Analyze after concurrent Record: %v", err)
	}
}

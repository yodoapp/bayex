package normalgamma_test

import (
	"math"
	"testing"

	"github.com/yodoapp/bayex/internal/normalgamma"
)

// ── helpers ───────────────────────────────────────────────────────────────────

func lcg(seed uint64) func() float64 {
	s := seed
	return func() float64 {
		s = s*6364136223846793005 + 1442695040888963407
		return float64(s>>11) / (1 << 53)
	}
}

func approx(t *testing.T, label string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %.6f, want ≈ %.6f (tol %.4f)", label, got, want, tol)
	}
}

// ── Aggiornamento online ──────────────────────────────────────────────────────

func TestNG_MeanConverges(t *testing.T) {
	// Con N osservazioni iid ~ N(50, 10²), la media posteriore deve
	// convergere a 50.
	trueMean := 50.0
	rng := lcg(42)
	m := normalgamma.New()
	for i := 0; i < 2000; i++ {
		// Box-Muller per campionare N(50, 100)
		u1, u2 := rng(), rng()
		for u1 == 0 {
			u1 = rng()
		}
		x := trueMean + 10*math.Sqrt(-2*math.Log(u1))*math.Cos(2*math.Pi*u2)
		m.Update(x)
	}
	approx(t, "mean", m.Mean(), trueMean, 1.0)
}

func TestNG_VarianceConverges(t *testing.T) {
	// Con dati N(0, σ²=25), la varianza posteriore converge a 25.
	trueVar := 25.0
	rng := lcg(99)
	m := normalgamma.New()
	for i := 0; i < 3000; i++ {
		u1, u2 := rng(), rng()
		for u1 == 0 {
			u1 = rng()
		}
		x := math.Sqrt(trueVar) * math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
		m.Update(x)
	}
	approx(t, "variance", m.Variance(), trueVar, 3.0)
}

func TestNG_UpdateAll_EquivalentToUpdate(t *testing.T) {
	data := []float64{10, 20, 30, 40, 50, 15, 25}

	m1 := normalgamma.New()
	for _, x := range data {
		m1.Update(x)
	}

	m2 := normalgamma.New()
	m2.UpdateAll(data)

	approx(t, "mean",     m2.Mean(),     m1.Mean(),     1e-9)
	approx(t, "variance", m2.Variance(), m1.Variance(), 1e-9)
	if m2.N() != m1.N() {
		t.Errorf("N: got %d, want %d", m2.N(), m1.N())
	}
}

func TestNG_N_CountsObservations(t *testing.T) {
	m := normalgamma.New()
	if m.N() != 0 {
		t.Errorf("N() = %d, want 0 before any observation", m.N())
	}
	for i := 1; i <= 5; i++ {
		m.Update(float64(i))
		if m.N() != i {
			t.Errorf("N() = %d after %d updates, want %d", m.N(), i, i)
		}
	}
}

// ── Distribuzione predittiva ──────────────────────────────────────────────────

func TestNG_PredictiveQuantile_MedianNearMean(t *testing.T) {
	// La mediana della distribuzione predittiva simmetrica deve essere
	// uguale alla media posteriore μ.
	m := normalgamma.New()
	m.UpdateAll([]float64{40, 45, 50, 55, 60})
	median := m.PredictiveQuantile(0.5)
	approx(t, "predictive median", median, m.Mean(), 0.01)
}

func TestNG_PredictiveQuantile_MonotonicInP(t *testing.T) {
	m := normalgamma.New()
	m.UpdateAll([]float64{10, 20, 30, 40, 50})
	prev := math.Inf(-1)
	for _, p := range []float64{0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95} {
		q := m.PredictiveQuantile(p)
		if q <= prev {
			t.Errorf("quantile non monotono: Q(%.2f)=%.4f <= Q(prev)=%.4f", p, q, prev)
		}
		prev = q
	}
}

func TestNG_PredictiveCDF_RoundTrip(t *testing.T) {
	m := normalgamma.New()
	m.UpdateAll([]float64{5, 10, 15, 20, 25})
	for _, p := range []float64{0.1, 0.25, 0.5, 0.75, 0.9} {
		q := m.PredictiveQuantile(p)
		got := m.PredictiveCDF(q)
		approx(t, "CDF(Quantile(p)) round-trip", got, p, 0.002)
	}
}

func TestNG_PredictiveInterval_NarrowsWithData(t *testing.T) {
	// Con più dati, l'intervallo predittivo deve restringersi
	// (meno incertezza sui parametri).
	rng := lcg(7)
	width := func(n int) float64 {
		m := normalgamma.New()
		for i := 0; i < n; i++ {
			u1 := rng()
			for u1 == 0 { u1 = rng() }
			m.Update(50 + 10*math.Sqrt(-2*math.Log(u1))*math.Cos(2*math.Pi*rng()))
		}
		lo := m.PredictiveQuantile(0.05)
		hi := m.PredictiveQuantile(0.95)
		return hi - lo
	}
	w10  := width(10)
	w100 := width(100)
	if w10 <= w100 {
		t.Errorf("intervallo con 10 obs (%.2f) dovrebbe essere più ampio che con 100 (%.2f)", w10, w100)
	}
}

// ── Intervallo di credibilità sulla media ─────────────────────────────────────

func TestNG_CredibleInterval_ContainsMean(t *testing.T) {
	m := normalgamma.New()
	m.UpdateAll([]float64{10, 20, 30, 40, 50})
	lo, hi := m.CredibleInterval(0.90)
	if lo > m.Mean() {
		t.Errorf("CI lo (%.4f) > mean (%.4f)", lo, m.Mean())
	}
	if hi < m.Mean() {
		t.Errorf("CI hi (%.4f) < mean (%.4f)", hi, m.Mean())
	}
}

func TestNG_CredibleInterval_EmpiricalCoverage(t *testing.T) {
	// Il CI 90% sulla media deve contenere il vero μ circa il 90% delle volte.
	if testing.Short() {
		t.Skip("skip in short mode")
	}
	trueMean, trueStd := 30.0, 8.0
	rng := lcg(55)
	hits, trials := 0, 400
	for trial := 0; trial < trials; trial++ {
		m := normalgamma.New()
		for i := 0; i < 20; i++ {
			u1, u2 := rng(), rng()
			for u1 == 0 { u1 = rng() }
			x := trueMean + trueStd*math.Sqrt(-2*math.Log(u1))*math.Cos(2*math.Pi*u2)
			m.Update(x)
		}
		lo, hi := m.CredibleInterval(0.90)
		if lo <= trueMean && trueMean <= hi {
			hits++
		}
	}
	cov := float64(hits) / float64(trials)
	if cov < 0.82 || cov > 0.97 {
		t.Errorf("copertura empirica CI 90%% = %.2f (atteso 0.82–0.97)", cov)
	}
}

// ── SamplePredictive ──────────────────────────────────────────────────────────

func TestNG_SamplePredictive_MeanConverges(t *testing.T) {
	// La media campionaria di molti sample deve convergere alla media posteriore.
	m := normalgamma.New()
	m.UpdateAll([]float64{10, 20, 30, 40, 50})
	rng := lcg(13)
	n := 10000
	sum := 0.0
	for i := 0; i < n; i++ {
		sum += m.SamplePredictive(rng)
	}
	empiricalMean := sum / float64(n)
	approx(t, "sample mean", empiricalMean, m.Mean(), 1.0)
}

func TestNG_SamplePredictive_HigherVarianceWithLessData(t *testing.T) {
	// Con meno dati la dispersione dei campioni deve essere maggiore
	// (più incertezza sui parametri → code più pesanti).
	rng := lcg(21)
	variance := func(n int) float64 {
		m := normalgamma.New()
		for i := 0; i < n; i++ {
			u1 := rng()
			for u1 == 0 { u1 = rng() }
			m.Update(50 + 10*math.Sqrt(-2*math.Log(u1))*math.Cos(2*math.Pi*rng()))
		}
		sum, sum2 := 0.0, 0.0
		k := 5000
		for i := 0; i < k; i++ {
			s := m.SamplePredictive(rng)
			sum += s
			sum2 += s * s
		}
		mean := sum / float64(k)
		return sum2/float64(k) - mean*mean
	}
	v5  := variance(5)
	v50 := variance(50)
	if v5 <= v50 {
		t.Errorf("varianza campioni con 5 obs (%.2f) dovrebbe essere > varianza con 50 (%.2f)", v5, v50)
	}
}

// ── Serializzazione ───────────────────────────────────────────────────────────

func TestNG_MarshalRoundTrip(t *testing.T) {
	m := normalgamma.New()
	m.UpdateAll([]float64{15, 25, 35, 45, 55, 65})

	data := m.Marshal()
	m2, err := normalgamma.Unmarshal(data)
	if err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}

	approx(t, "mean after round-trip",     m2.Mean(),     m.Mean(),     1e-9)
	approx(t, "variance after round-trip", m2.Variance(), m.Variance(), 1e-9)
	if m2.N() != m.N() {
		t.Errorf("N after round-trip: got %d, want %d", m2.N(), m.N())
	}
}

func TestNG_UnmarshalInvalidJSON(t *testing.T) {
	if _, err := normalgamma.Unmarshal([]byte("not json")); err == nil {
		t.Error("atteso errore su JSON non valido")
	}
}

// ── Prior con conoscenza di dominio ──────────────────────────────────────────

func TestNG_InformativePrior_GuidesWithFewData(t *testing.T) {
	// Con prior centrata su 100 e solo 1 osservazione a 0,
	// la media posteriore deve essere più vicina a 100 che a 0.
	m := normalgamma.NewWithPrior(100, 10, 2, 50)
	m.Update(0)
	if m.Mean() < 50 {
		t.Errorf("prior informativa ignorata: mean=%.2f (atteso > 50)", m.Mean())
	}
}

func TestNG_InformativePrior_FadesWithData(t *testing.T) {
	// Con molti dati la prior non conta più — la media deve convergere ai dati.
	m := normalgamma.NewWithPrior(100, 2, 2, 50) // prior a 100
	rng := lcg(88)
	for i := 0; i < 500; i++ {
		u1, u2 := rng(), rng()
		for u1 == 0 { u1 = rng() }
		x := 10 + 2*math.Sqrt(-2*math.Log(u1))*math.Cos(2*math.Pi*u2)
		m.Update(x) // dati centrati su 10
	}
	if m.Mean() > 20 {
		t.Errorf("prior non svanisce con 500 obs: mean=%.2f (atteso < 20)", m.Mean())
	}
}

// Package normalgamma implements the Normal-Gamma conjugate Bayesian model
// for estimating the mean of a continuous metric with unknown variance.
//
// # Mathematical background
//
// The model assumes observations x ~ Normal(μ, 1/τ) where τ is precision
// (= 1/variance). The conjugate prior is Normal-Gamma(μ₀, λ, α, β):
//
//	τ | α,β ~ Gamma(α, β)          (precision prior)
//	μ | τ   ~ Normal(μ₀, 1/(λτ))  (mean prior, scaled by precision)
//
// The predictive distribution for a new observation is:
//
//	x_new ~ t(2α,  μ,  β(λ+1)/(αλ))   (Student-t with 2α degrees of freedom)
//
// This correctly handles:
//   - Uncertainty in the mean (gets smaller as N grows)
//   - Uncertainty in the variance (estimated from data)
//   - Small-sample behaviour (heavy tails via t-distribution)
//
// # Bayesian update (conjugate, closed-form)
//
// After observing x₁…xₙ with sample mean x̄ and sum of squares SS = Σ(xᵢ-x̄)²:
//
//	μₙ = (λ₀μ₀ + n·x̄) / (λ₀ + n)
//	λₙ = λ₀ + n
//	αₙ = α₀ + n/2
//	βₙ = β₀ + SS/2 + λ₀·n·(x̄-μ₀)² / (2(λ₀+n))
//
// For online (sequential) updates with a single observation x at a time,
// the update simplifies to (derived by setting n=1, x̄=x, SS=0):
//
//	δ  = x - μ
//	μₙ = μ + δ/(λ+1)
//	βₙ = β + λ·δ²/(2(λ+1))
//	λₙ = λ + 1
//	αₙ = α + 0.5
package normalgamma

import (
	"encoding/json"
	"fmt"
	"math"
)

// Model is an online Normal-Gamma conjugate Bayesian model.
// It maintains the four posterior parameters {μ, λ, α, β} and updates
// them incrementally with each new observation — no raw data stored.
//
// Create with New; the zero value is not usable.
type Model struct {
	mu     float64 // posterior mean of μ
	lambda float64 // effective sample size for μ
	alpha  float64 // shape of the Gamma precision prior
	beta   float64 // rate  of the Gamma precision prior
	n      int     // total observations seen
}

// New creates a Model with a weakly informative prior.
// The prior parameters (μ₀=0, λ=1, α=1, β=1) are deliberately vague —
// after a handful of observations the data dominates completely.
func New() *Model {
	return &Model{mu: 0, lambda: 1, alpha: 1, beta: 1}
}

// NewWithPrior creates a Model with explicit prior parameters.
// Use this when you have domain knowledge about the expected mean and variance.
//
//	// Expect revenue around €50 with std ≈ €30:
//	m := normalgamma.NewWithPrior(50, 1, 2, 900) // β = α·σ² = 2·30² = 1800/2
func NewWithPrior(mu0, lambda0, alpha0, beta0 float64) *Model {
	return &Model{mu: mu0, lambda: lambda0, alpha: alpha0, beta: beta0}
}

// Update incorporates one new observation using the conjugate closed-form update.
// Complexity: O(1).
func (m *Model) Update(x float64) {
	delta  := x - m.mu
	m.mu    = m.mu + delta/(m.lambda+1)
	m.beta  = m.beta + m.lambda*delta*delta/(2*(m.lambda+1))
	m.lambda++
	m.alpha += 0.5
	m.n++
}

// UpdateAll incorporates a batch of observations.
func (m *Model) UpdateAll(xs []float64) {
	for _, x := range xs {
		m.Update(x)
	}
}

// Mean returns the posterior mean E[μ].
func (m *Model) Mean() float64 { return m.mu }

// Variance returns the expected variance of observations E[1/τ] = β/(α-1).
// Returns +Inf if α ≤ 1 (prior is improper or near-improper).
func (m *Model) Variance() float64 {
	if m.alpha <= 1 {
		return math.Inf(1)
	}
	return m.beta / (m.alpha - 1)
}

// StdDev returns √Variance().
func (m *Model) StdDev() float64 { return math.Sqrt(m.Variance()) }

// N returns the number of observations seen.
func (m *Model) N() int { return m.n }

// PredictiveQuantile returns the p-th quantile of the predictive distribution
// for a new observation. The predictive is a Student-t with:
//
//	df   = 2α
//	loc  = μ
//	scale = √(β(λ+1)/(αλ))
func (m *Model) PredictiveQuantile(p float64) float64 {
	loc, scale, df := m.predictiveParams()
	return loc + scale*tQuantile(p, df)
}

// PredictiveCDF returns P(X_new ≤ x) under the predictive distribution.
func (m *Model) PredictiveCDF(x float64) float64 {
	loc, scale, df := m.predictiveParams()
	if scale == 0 {
		if x >= loc {
			return 1
		}
		return 0
	}
	return tCDF((x-loc)/scale, df)
}

// CredibleInterval returns the [lo, hi] credible interval at confidence level
// for the mean μ (not for a new observation — tighter than predictive).
//
//	// 90% CI for the true mean:
//	lo, hi := model.CredibleInterval(0.90)
func (m *Model) CredibleInterval(confidence float64) (lo, hi float64) {
	// CI for μ: t-distribution with (2α) df, location μ, scale √(β/(α·λ))
	df    := 2 * m.alpha
	scale := math.Sqrt(m.beta / (m.alpha * m.lambda))
	z     := tQuantile((1+confidence)/2, df)
	return m.mu - z*scale, m.mu + z*scale
}

// SamplePredictive draws one sample from the predictive t-distribution.
// rng must return values in [0,1) (e.g. rand.Float64).
func (m *Model) SamplePredictive(rng func() float64) float64 {
	loc, scale, df := m.predictiveParams()
	return loc + scale*sampleT(df, rng)
}

// ── Serialisation ─────────────────────────────────────────────────────────────

type ngWire struct {
	Mu     float64 `json:"mu"`
	Lambda float64 `json:"lambda"`
	Alpha  float64 `json:"alpha"`
	Beta   float64 `json:"beta"`
	N      int     `json:"n"`
}

// Marshal encodes the model state as JSON bytes.
func (m *Model) Marshal() []byte {
	b, _ := json.Marshal(ngWire{m.mu, m.lambda, m.alpha, m.beta, m.n})
	return b
}

// Unmarshal restores a Model from JSON produced by Marshal.
func Unmarshal(data []byte) (*Model, error) {
	var w ngWire
	if err := json.Unmarshal(data, &w); err != nil {
		return nil, fmt.Errorf("normalgamma: Unmarshal: %w", err)
	}
	return &Model{w.Mu, w.Lambda, w.Alpha, w.Beta, w.N}, nil
}

// ── Internal helpers ──────────────────────────────────────────────────────────

// predictiveParams returns (location, scale, df) of the predictive t-distribution.
func (m *Model) predictiveParams() (loc, scale, df float64) {
	loc   = m.mu
	df    = 2 * m.alpha
	scaleVar := m.beta * (m.lambda + 1) / (m.alpha * m.lambda)
	scale = math.Sqrt(math.Max(0, scaleVar))
	return
}

// ── Student-t distribution ────────────────────────────────────────────────────

// tCDF returns P(T ≤ x) for T ~ t(df) via regularised incomplete beta.
// Uses the identity: P(T ≤ x) = I_{df/(df+x²)}(df/2, 1/2) / 2 for x ≤ 0,
// symmetrically extended.
func tCDF(x, df float64) float64 {
	if math.IsInf(df, 1) {
		// Limiting case: standard normal
		return normalCDF(x)
	}
	sign := 1.0
	if x < 0 {
		x, sign = -x, -1
	}
	// P(|T| ≤ x) = 1 - I_{df/(df+x²)}(df/2, 1/2)
	z := df / (df + x*x)
	ib := regIncBeta(z, df/2, 0.5)
	tail := ib / 2
	// P(T ≤ x) for x > 0: 1 - tail; for x ≤ 0: tail
	if sign > 0 {
		return 1 - tail
	}
	return tail
}

// tQuantile returns the p-th quantile of t(df) via bisection on tCDF.
func tQuantile(p, df float64) float64 {
	if p <= 0 {
		return math.Inf(-1)
	}
	if p >= 1 {
		return math.Inf(1)
	}
	if p == 0.5 {
		return 0
	}
	// Initial bracket using normal approximation
	lo, hi := -20.0, 20.0
	for i := 0; i < 80; i++ {
		mid := (lo + hi) / 2
		if tCDF(mid, df) < p {
			lo = mid
		} else {
			hi = mid
		}
	}
	return (lo + hi) / 2
}

// sampleT draws one sample from t(df) using the ratio-of-normals method.
func sampleT(df float64, rng func() float64) float64 {
	// For df → ∞, use normal
	if df > 1000 {
		return sampleNormal(rng)
	}
	// t(df) = Z / √(χ²(df)/df) where Z ~ N(0,1), χ²(df) = sum of df N(0,1)²
	// Faster: use the gamma-inverse relationship
	z := sampleNormal(rng)
	g := sampleGamma(df/2, rng)
	if g == 0 {
		return 0
	}
	return z / math.Sqrt(2*g/df)
}

func sampleNormal(rng func() float64) float64 {
	for {
		u1 := rng()
		if u1 == 0 {
			continue
		}
		u2 := rng()
		return math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
	}
}

func sampleGamma(shape float64, rng func() float64) float64 {
	if shape < 1 {
		return sampleGamma(1+shape, rng) * math.Pow(rng(), 1/shape)
	}
	d := shape - 1.0/3.0
	c := 1 / math.Sqrt(9*d)
	for {
		x := sampleNormal(rng)
		v := 1 + c*x
		if v <= 0 {
			continue
		}
		v = v * v * v
		u := rng()
		if u < 1-0.0331*(x*x)*(x*x) {
			return d * v
		}
		if math.Log(u) < 0.5*x*x+d*(1-v+math.Log(v)) {
			return d * v
		}
	}
}

// normalCDF for the t → ∞ limiting case.
func normalCDF(x float64) float64 {
	return 0.5 * (1 + erf(x/math.Sqrt2))
}

func erf(x float64) float64 {
	sign := 1.0
	if x < 0 {
		sign, x = -1, -x
	}
	t := 1 / (1 + 0.3275911*x)
	y := 1 - (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-
		0.284496736)*t+0.254829592)*t*math.Exp(-x*x)
	return sign * y
}

// regIncBeta and helpers — regularised incomplete beta I_x(a,b).
func regIncBeta(x, a, b float64) float64 {
	if x <= 0 {
		return 0
	}
	if x >= 1 {
		return 1
	}
	lbeta := logBeta(a, b)
	if x < (a+1)/(a+b+2) {
		return math.Exp(a*math.Log(x)+b*math.Log(1-x)-lbeta) *
			betaCF(x, a, b) / a
	}
	return 1 - math.Exp(b*math.Log(1-x)+a*math.Log(x)-lbeta)*
		betaCF(1-x, b, a)/b
}

func betaCF(x, a, b float64) float64 {
	const (
		maxIter = 100
		eps     = 3e-7
	)
	qab := a + b
	qap := a + 1
	qam := a - 1
	c, d := 1.0, 1-qab*x/qap
	if math.Abs(d) < 1e-30 {
		d = 1e-30
	}
	d = 1 / d
	h := d
	for m := 1; m <= maxIter; m++ {
		m2 := 2 * float64(m)
		aa := float64(m) * (b - float64(m)) * x /
			((qam + m2) * (a + m2))
		d = 1 + aa*d
		if math.Abs(d) < 1e-30 {
			d = 1e-30
		}
		c = 1 + aa/c
		if math.Abs(c) < 1e-30 {
			c = 1e-30
		}
		d = 1 / d
		h *= d * c
		aa = -(a + float64(m)) * (qab + float64(m)) * x /
			((a + m2) * (qap + m2))
		d = 1 + aa*d
		if math.Abs(d) < 1e-30 {
			d = 1e-30
		}
		c = 1 + aa/c
		if math.Abs(c) < 1e-30 {
			c = 1e-30
		}
		d = 1 / d
		delta := d * c
		h *= delta
		if math.Abs(delta-1) < eps {
			break
		}
	}
	return h
}

func logBeta(a, b float64) float64 { return logGamma(a) + logGamma(b) - logGamma(a+b) }

func logGamma(z float64) float64 {
	c := [6]float64{76.18009172947146, -86.50532032941677, 24.01409824083091,
		-1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5}
	y, x := z, z
	tmp := x + 5.5
	tmp -= (x + 0.5) * math.Log(tmp)
	ser := 1.000000000190015
	for _, ci := range c {
		y++
		ser += ci / y
	}
	return -tmp + math.Log(2.5066282746310005*ser/x)
}

// Package sgd implements online logistic regression with Adagrad adaptive
// learning rates and diagonal Laplace approximation for credible intervals.
package sgd

import (
	"encoding/json"
	"fmt"
	"math"
)

const (
	baseEta     = 0.1
	l2Lambda    = 1e-4
	adagradEps  = 1e-8
	fisherPrior = 1.0
)

// SGDModel is an online logistic regression model.
// Create with New; the zero value is not usable.
type SGDModel struct {
	bias    float64
	coeffs  []float64
	gBias   float64
	gCoeffs []float64
	fBias   float64
	fCoeffs []float64
	n       int
	nFeats  int
}

// New creates a new SGDModel for nFeatures features.
func New(nFeatures int) *SGDModel {
	return &SGDModel{
		coeffs:  make([]float64, nFeatures),
		gCoeffs: make([]float64, nFeatures),
		fCoeffs: make([]float64, nFeatures),
		nFeats:  nFeatures,
	}
}

// Update incorporates one observation and updates all parameters.
// x must have length equal to nFeatures. y must be 0 or 1.
func (m *SGDModel) Update(x []float64, y float64) {
	yhat := sigmoid(m.Logit(x))
	err  := yhat - y
	curv := yhat * (1 - yhat)

	gb := err
	m.gBias += gb * gb
	etaB := baseEta / math.Sqrt(m.gBias+adagradEps)
	m.bias -= etaB * gb
	m.bias *= (1 - etaB*l2Lambda)
	m.fBias += curv

	for j, xj := range x {
		g := err * xj
		m.gCoeffs[j] += g * g
		eta := baseEta / math.Sqrt(m.gCoeffs[j]+adagradEps)
		m.coeffs[j] -= eta * g
		m.coeffs[j] *= (1 - eta*l2Lambda)
		m.fCoeffs[j] += curv * xj * xj
	}
	m.n++
}

// Predict returns P(y=1|x). Returns 0.5 before any observations.
func (m *SGDModel) Predict(x []float64) float64 {
	if m.n == 0 {
		return 0.5
	}
	return sigmoid(m.Logit(x))
}

// CredibleInterval returns the [lo,hi] credible interval at confidence level.
func (m *SGDModel) CredibleInterval(x []float64, confidence float64) (lo, hi float64) {
	if m.n == 0 {
		alpha := (1 - confidence) / 2
		return alpha, 1 - alpha
	}
	z := normalQuantile((1 + confidence) / 2)
	l := m.Logit(x)
	s := math.Sqrt(m.VarLogit(x))
	return sigmoid(l - z*s), sigmoid(l + z*s)
}

// Logit returns the raw log-odds β₀ + Σ βⱼxⱼ.
func (m *SGDModel) Logit(x []float64) float64 {
	z := m.bias
	for j, xj := range x {
		z += m.coeffs[j] * xj
	}
	return z
}

// VarLogit returns the posterior variance of the logit for x.
func (m *SGDModel) VarLogit(x []float64) float64 {
	v := 1 / (m.fBias + fisherPrior)
	for j, xj := range x {
		v += (1 / (m.fCoeffs[j] + fisherPrior)) * xj * xj
	}
	return v
}

// Bias returns β₀.
func (m *SGDModel) Bias() float64 { return m.bias }

// Coeffs returns a copy of the learned feature coefficients.
func (m *SGDModel) Coeffs() []float64 {
	c := make([]float64, len(m.coeffs))
	copy(c, m.coeffs)
	return c
}

// AccumulatedGrad returns the Adagrad accumulated gradient² per feature.
func (m *SGDModel) AccumulatedGrad() []float64 {
	g := make([]float64, len(m.gCoeffs))
	copy(g, m.gCoeffs)
	return g
}

// N returns the number of observations seen.
func (m *SGDModel) N() int { return m.n }

// ── Serialisation ─────────────────────────────────────────────────────────────

type sgdWire struct {
	Bias    float64   `json:"bias"`
	Coeffs  []float64 `json:"coeffs"`
	GBias   float64   `json:"g_bias"`
	GCoeffs []float64 `json:"g_coeffs"`
	FBias   float64   `json:"f_bias"`
	FCoeffs []float64 `json:"f_coeffs"`
	N       int       `json:"n"`
	NFeats  int       `json:"n_feats"`
}

// Marshal encodes the model state as JSON bytes.
func (m *SGDModel) Marshal() []byte {
	b, _ := json.Marshal(sgdWire{
		m.bias, m.coeffs, m.gBias, m.gCoeffs,
		m.fBias, m.fCoeffs, m.n, m.nFeats,
	})
	return b
}

// Unmarshal restores an SGDModel from JSON produced by Marshal.
func Unmarshal(data []byte) (*SGDModel, error) {
	var w sgdWire
	if err := json.Unmarshal(data, &w); err != nil {
		return nil, fmt.Errorf("sgd: Unmarshal: %w", err)
	}
	return &SGDModel{
		w.Bias, w.Coeffs, w.GBias, w.GCoeffs,
		w.FBias, w.FCoeffs, w.N, w.NFeats,
	}, nil
}

// ── Math helpers ──────────────────────────────────────────────────────────────

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func normalQuantile(p float64) float64 {
	const (
		a0=2.50662823884; a1=-18.61500062529; a2=41.39119773534; a3=-25.44106049637
		b0=-8.47351093090; b1=23.08336743743; b2=-21.06224101826; b3=3.13082909833
		c0=0.3374754822726147; c1=0.9761690190917186; c2=0.1607979714918209
		c3=0.0276438810333863; c4=0.0038405729373609; c5=0.0003951896511349
		c6=0.0000321767881768; c7=0.0000002888167364; c8=0.0000003960315187
	)
	y := p - 0.5
	if math.Abs(y) < 0.42 {
		r := y * y
		return y*(((a3*r+a2)*r+a1)*r+a0)/((((b3*r+b2)*r+b1)*r+b0)*r+1)
	}
	r := p
	if y > 0 { r = 1 - p }
	r = math.Sqrt(-math.Log(r))
	q := ((((((((c8*r+c7)*r+c6)*r+c5)*r+c4)*r+c3)*r+c2)*r+c1)*r+c0)
	if y < 0 { return -q }
	return q
}

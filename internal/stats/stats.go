// Package stats provides Beta distribution utilities and logistic math
// used by the bayex public API.
package stats

import "math"

// BetaMean returns the mean of Beta(a, b).
func BetaMean(a, b float64) float64 { return a / (a + b) }

// Logit returns log(p / (1-p)), clamped to avoid -Inf/+Inf.
func Logit(p float64) float64 {
	p = math.Max(1e-15, math.Min(1-1e-15, p))
	return math.Log(p / (1 - p))
}

// Sigmoid returns 1 / (1 + exp(-x)).
func Sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// BetaQuantile returns the p-th quantile of Beta(a, b) via bisection
// on the regularised incomplete beta function.
func BetaQuantile(p, a, b float64) float64 {
	if p <= 0 {
		return 0
	}
	if p >= 1 {
		return 1
	}
	lo, hi := 0.0, 1.0
	for i := 0; i < 100; i++ {
		mid := (lo + hi) / 2
		if regIncBeta(mid, a, b) < p {
			lo = mid
		} else {
			hi = mid
		}
	}
	return (lo + hi) / 2
}

// SampleBeta draws one sample from Beta(a, b) using Gamma sampling:
// X ~ Gamma(a), Y ~ Gamma(b), return X/(X+Y).
func SampleBeta(a, b float64, rng func() float64) float64 {
	x := sampleGamma(a, rng)
	y := sampleGamma(b, rng)
	if x+y == 0 {
		return 0.5
	}
	return x / (x + y)
}

// ── Math helpers ──────────────────────────────────────────────────────────────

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

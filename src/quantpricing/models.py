"""Risk-neutral pricing under constant rates and continuous dividend yield."""
from dataclasses import dataclass
from math import exp, log, sqrt, pi
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.integrate import quad

@dataclass(frozen=True)
class Market:
    spot: float = 100.
    rate: float = .03
    dividend: float = 0.
    def __post_init__(self):
        if not np.isfinite([self.spot, self.rate, self.dividend]).all() or self.spot <= 0:
            raise ValueError("Invalid market parameters")

@dataclass(frozen=True)
class Heston:
    v0: float = .04
    kappa: float = 2.
    theta: float = .04
    xi: float = .30
    rho: float = -.70
    def __post_init__(self):
        if not np.isfinite([self.v0,self.kappa,self.theta,self.xi,self.rho]).all() or min(self.v0,self.kappa,self.theta,self.xi)<=0 or abs(self.rho)>=1:
            raise ValueError("Positive variance parameters, |rho| < 1 required")
    @property
    def feller_satisfied(self):
        return 2*self.kappa*self.theta >= self.xi**2

@dataclass(frozen=True)
class Estimate:
    price: float
    stderr: float
    paths: int
    @property
    def ci95(self):
        return self.price-1.96*self.stderr, self.price+1.96*self.stderr

def _check(k,t,kind):
    if not np.isfinite([k,t]).all() or k<=0 or t<0 or kind not in ("call","put"):
        raise ValueError("Positive strike, nonnegative maturity and call/put required")

def bounds(m,k,t,kind="call"):
    _check(k,t,kind)
    a,b=m.spot*exp(-m.dividend*t),k*exp(-m.rate*t)
    return (max(a-b,0.),a) if kind=="call" else (max(b-a,0.),b)

def black_scholes(m,k,t,sigma,kind="call"):
    lo,_=bounds(m,k,t,kind)
    if not np.isfinite(sigma) or sigma<0:
        raise ValueError("Nonnegative finite volatility required")
    if t==0 or sigma==0:
        return lo
    a,b=m.spot*exp(-m.dividend*t),k*exp(-m.rate*t)
    d1=(log(m.spot/k)+(m.rate-m.dividend+.5*sigma**2)*t)/(sigma*sqrt(t))
    d2=d1-sigma*sqrt(t)
    if kind=="call":
        return float(a*norm.cdf(d1)-b*norm.cdf(d2))
    return float(b*norm.cdf(-d2)-a*norm.cdf(-d1))

def greeks(m,k,t,sigma,kind="call"):
    _check(k,t,kind)
    if t<=0 or not np.isfinite(sigma) or sigma<=0:
        raise ValueError("Greeks require positive maturity and volatility")
    s,r,q=m.spot,m.rate,m.dividend
    d1=(log(s/k)+(r-q+.5*sigma**2)*t)/(sigma*sqrt(t))
    d2=d1-sigma*sqrt(t)
    a,b=s*exp(-q*t),k*exp(-r*t)
    phi=norm.pdf(d1)
    sign=1 if kind=="call" else -1
    return dict(delta=sign*exp(-q*t)*norm.cdf(sign*d1),
                gamma=exp(-q*t)*phi/(s*sigma*sqrt(t)),
                vega=a*phi*sqrt(t), # per unit volatility
                theta=-a*phi*sigma/(2*sqrt(t))+sign*(q*a*norm.cdf(sign*d1)-r*b*norm.cdf(sign*d2)),
                rho=sign*t*b*norm.cdf(sign*d2)) # per unit rate

def implied_volatility(m,k,t,price,kind="call"):
    lo,hi=bounds(m,k,t,kind)
    if t<=0 or not np.isfinite(price) or price<lo or price>=hi:
        raise ValueError("Price must be inside finite-volatility no-arbitrage bounds, maturity > 0")
    if price==lo:
        return 0.
    upper=1.
    while black_scholes(m,k,t,upper,kind)<price and upper<32:
        upper*=2
    if black_scholes(m,k,t,upper,kind)<price:
        raise ValueError("Cannot bracket implied volatility")
    return float(brentq(lambda s:black_scholes(m,k,t,s,kind)-price,0.,upper,xtol=1e-12))

def _payoff(s,k,kind):
    return np.maximum(s-k,0.) if kind=="call" else np.maximum(k-s,0.)

def _estimate(samples,paths):
    return Estimate(float(np.mean(samples)),float(np.std(samples,ddof=1)/sqrt(len(samples))),paths)

def _paths(n):
    if not isinstance(n,(int,np.integer)) or n<4 or n%2:
        raise ValueError("Even path count >= 4 required")

def gbm_mc(m,k,t,sigma,kind="call",paths=100_000,seed=42):
    """Exact terminal GBM sampling; antithetic pair averages for standard error."""
    _check(k,t,kind); _paths(paths)
    if not np.isfinite(sigma) or sigma<0: raise ValueError("Invalid volatility")
    z=np.random.default_rng(seed).standard_normal(paths//2)
    drift=(m.rate-m.dividend-.5*sigma**2)*t
    a=m.spot*np.exp(drift+sigma*sqrt(t)*z)
    b=m.spot*np.exp(drift-sigma*sqrt(t)*z)
    return _estimate(exp(-m.rate*t)*(_payoff(a,k,kind)+_payoff(b,k,kind))/2,paths)

def heston_terminal(m,p,t,paths=100_000,steps=252,seed=42):
    """Log-Euler spot with full-truncation Euler variance; O(paths) memory."""
    _paths(paths)
    if not isinstance(steps,(int,np.integer)) or steps<1 or t<0 or not np.isfinite(t):
        raise ValueError("Invalid time grid")
    rng=np.random.default_rng(seed)
    x=np.full(paths,log(m.spot)); v=np.full(paths,p.v0,dtype=float)
    dt=t/steps
    for _ in range(steps):
        z=rng.standard_normal(paths//2)
        w=rng.standard_normal(paths//2)
        z=np.r_[z,-z]; w=np.r_[w,-w]
        zp=p.rho*z+sqrt(1-p.rho**2)*w
        vp=np.maximum(v,0.)
        diffusion=np.sqrt(vp*dt)
        x+=(m.rate-m.dividend-.5*vp)*dt+diffusion*zp
        v+=p.kappa*(p.theta-vp)*dt+p.xi*diffusion*z
    return np.exp(x)

def heston_mc(m,p,k,t,kind="call",paths=100_000,steps=252,seed=42):
    _check(k,t,kind)
    s=heston_terminal(m,p,t,paths,steps,seed)
    y=exp(-m.rate*t)*_payoff(s,k,kind)
    return _estimate((y[:paths//2]+y[paths//2:])/2,paths)

def heston_cf(u,m,p,t):
    """Characteristic function of log(S_T), stable decaying exponential form."""
    iu=1j*u
    b=p.kappa-p.rho*p.xi*iu
    d=np.sqrt(b*b+p.xi**2*(u*u+iu)+0j)
    g=(b-d)/(b+d)
    e=np.exp(-d*t)
    c=iu*(log(m.spot)+(m.rate-m.dividend)*t)+(p.kappa*p.theta/p.xi**2)*((b-d)*t-2*np.log((1-g*e)/(1-g)))
    D=(b-d)/p.xi**2*(1-e)/(1-g*e)
    return np.exp(c+D*p.v0)

def heston_fourier(m,p,k,t,kind="call",cutoff=150.,tol=1e-8):
    """Heston P1/P2 Fourier inversion, finite upper integration bound.

    Intended for moderate parameter ranges; check cutoff convergence.
    """
    _check(k,t,kind)
    if t==0: return bounds(m,k,t,kind)[0]
    if cutoff<=0 or tol<=0 or not np.isfinite([cutoff,tol]).all():
        raise ValueError("Positive cutoff and tolerance required")
    # The CF strip at -i is well behaved here; avoid singular branch cases.
    if p.kappa-p.rho*p.xi<=0:
        raise ValueError("Fourier implementation requires kappa > rho*xi")
    forward=m.spot*exp((m.rate-m.dividend)*t)
    def f(u,j):
        cf=heston_cf(u-1j,m,p,t)/forward if j==1 else heston_cf(u,m,p,t)
        return float(np.real(np.exp(-1j*u*log(k))*cf/(1j*u)))
    probs=[.5+quad(f,0.,cutoff,args=(j,),epsabs=tol,epsrel=tol,limit=300)[0]/pi for j in (1,2)]
    a=m.spot*exp(-m.dividend*t); b=k*exp(-m.rate*t)
    call=a*probs[0]-b*probs[1]
    return float(call if kind=="call" else call-a+b)

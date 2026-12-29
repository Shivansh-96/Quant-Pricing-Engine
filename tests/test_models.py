import unittest
import numpy as np
from quantpricing import *
from quantpricing.models import bounds, heston_cf, heston_terminal

class PricingTests(unittest.TestCase):
    def setUp(self):
        self.m=Market(100,.05,0)
    def test_reference(self):
        self.assertAlmostEqual(black_scholes(self.m,100,1,.2),10.450583572,places=8)
        self.assertAlmostEqual(black_scholes(self.m,100,1,.2,"put"),5.573526022,places=8)
    def test_parity_bounds(self):
        m=Market(100,.03,.015)
        for k in [80,100,120]:
            for t in [.25,1,2]:
                c=black_scholes(m,k,t,.25); p=black_scholes(m,k,t,.25,"put")
                self.assertAlmostEqual(c-p,m.spot*np.exp(-m.dividend*t)-k*np.exp(-m.rate*t),places=10)
                lo,hi=bounds(m,k,t)
                self.assertTrue(lo<=c<=hi)
    def test_edges(self):
        self.assertEqual(black_scholes(self.m,90,0,.2),10)
        self.assertAlmostEqual(black_scholes(self.m,100,1,0),100-100*np.exp(-.05))
        with self.assertRaises(ValueError): black_scholes(self.m,0,1,.2)
    def test_iv(self):
        for kind in ["call","put"]:
            for k in [85,100,115]:
                price=black_scholes(self.m,k,.75,.32,kind)
                self.assertAlmostEqual(implied_volatility(self.m,k,.75,price,kind),.32,places=9)
        with self.assertRaises(ValueError): implied_volatility(self.m,100,1,101)
    def test_greeks(self):
        m=self.m; h=.01; sigma=.2
        g=greeks(m,100,1,sigma)
        f=lambda s: black_scholes(Market(s,m.rate),100,1,sigma)
        self.assertAlmostEqual(g["delta"],(f(100+h)-f(100-h))/(2*h),places=6)
        self.assertAlmostEqual(g["gamma"],(f(100+h)-2*f(100)+f(100-h))/h**2,places=6)
        self.assertAlmostEqual(g["vega"],(black_scholes(m,100,1,sigma+.00001)-black_scholes(m,100,1,sigma-.00001))/.00002,places=5)
    def test_gbm_mc(self):
        e=gbm_mc(self.m,100,1,.2,paths=100_000)
        self.assertLess(abs(e.price-black_scholes(self.m,100,1,.2)),4*e.stderr)
    def test_cf(self):
        p=Heston()
        self.assertAlmostEqual(abs(heston_cf(0,self.m,p,1)-1),0,places=12)
        self.assertAlmostEqual(abs(heston_cf(-1j,self.m,p,1)-100*np.exp(.05)),0,places=10)
    def test_fourier(self):
        p=Heston()
        c=heston_fourier(self.m,p,100,1)
        self.assertAlmostEqual(c,heston_fourier(self.m,p,100,1,cutoff=250),places=6)
        put=heston_fourier(self.m,p,100,1,"put")
        self.assertAlmostEqual(c-put,100-100*np.exp(-.05),places=10)
        self.assertTrue(0<c<100)
    def test_constant_variance_limit(self):
        p=Heston(xi=.0005)
        self.assertAlmostEqual(heston_fourier(self.m,p,100,1),black_scholes(self.m,100,1,.2),places=3)
    def test_integer_initial_variance(self):
        a=heston_terminal(self.m,Heston(v0=1),1,paths=64,steps=5)
        b=heston_terminal(self.m,Heston(v0=1.),1,paths=64,steps=5)
        np.testing.assert_array_equal(a,b)

    def test_heston_mc(self):
        p=Heston()
        e=heston_mc(self.m,p,100,1,paths=80_000,steps=252)
        self.assertLess(abs(e.price-heston_fourier(self.m,p,100,1)),4*e.stderr+.04)
        s=heston_terminal(self.m,p,1,paths=40_000,steps=126)
        self.assertLess(abs(s.mean()-100*np.exp(.05)),.5)

if __name__=="__main__": unittest.main()

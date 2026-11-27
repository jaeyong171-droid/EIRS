"""Flat-DOS normalized MHC and electron-transfer-limited CIET starter.
Units: T [K], eta [V] (oxidation positive), lam [eV], I_scale [A].
Rct is single-electrode differential resistance [ohm].
Run: python mhc_ciet_starter.py [--csv data.csv --model mhc|ciet]
CSV: T_C,eta_mV,Rct_ohm[,theta,c_rel]
CIET uses dimensionless relative electrolyte concentration, not measured activity.
"""
import argparse
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit
from scipy.optimize import least_squares

KB = 8.617333262e-5  # eV/K


def rate(q, T, lam, derivative=False):
    """Normalized Fermi-Gaussian integral k(q) or dk/dq [1/V]."""
    t = KB*T
    if T <= 0 or lam <= 0:
        raise ValueError('T and lambda must be positive')
    def integrand(z):
        x = (lam-q + np.sqrt(4*lam*t)*z)/t
        f = expit(-x)
        val = f*expit(x)/t if derivative else f
        return np.exp(-z*z)*val/np.sqrt(np.pi)
    return quad(integrand, -12, 12, epsabs=1e-14, epsrel=1e-9)[0]


def current_and_g(T, eta, lam, scale, model='mhc', theta=.5, c_rel=1.):
    """Return current [A], differential conductance [S] at frozen state."""
    if model == 'mhc':
        q, a, b, vacancy = eta, 1., 1., 1.
    elif model == 'ciet':
        if not (0 < theta < 1 and c_rel > 0):
            raise ValueError('Require 0 < theta < 1 and c_rel > 0')
        q = eta + KB*T*np.log(c_rel/theta)
        a, b, vacancy = theta, c_rel, 1-theta
    else:
        raise ValueError('Unknown model')
    I = scale*vacancy*(a*rate(q,T,lam)-b*rate(-q,T,lam))
    G = scale*vacancy*(a*rate(q,T,lam,True)+b*rate(-q,T,lam,True))
    return I, G


def rct(T, eta, lam, scale, model='mhc', theta=.5, c_rel=1.):
    return 1/current_and_g(T,eta,lam,scale,model,theta,c_rel)[1]


def fit(data, model):
    T = data.T_C.to_numpy(float)+273.15
    eta = data.eta_mV.to_numpy(float)/1000
    R = data.Rct_ohm.to_numpy(float)
    if not np.all(np.isfinite(np.r_[T,eta,R])) or np.any(T<=0) or np.any(R<=0):
        raise ValueError('Invalid T, eta or Rct')
    if len(R)<3:
        raise ValueError('At least three observations required')
    if model=='ciet':
        theta=data.theta.to_numpy(float); c=data.c_rel.to_numpy(float)
    else:
        theta=np.full(len(R),.5); c=np.ones(len(R))
    def prediction(p):
        return np.array([rct(t,e,p[0],np.exp(p[1]),model,s,ce)
                         for t,e,s,ce in zip(T,eta,theta,c)])
    def residual(p):
        return np.log(prediction(p))-np.log(R)
    results=[least_squares(residual,[l,0.],bounds=([.05,-60],[2.,60]),x_scale='jac')
             for l in (.2,.6,1.2)]
    result=min(results,key=lambda p:p.cost)
    p=result.x
    out=data.copy(); out['Rct_fit_ohm']=prediction(p)
    print(f'{model}: lambda_eff={p[0]:.6g} eV, I_scale={np.exp(p[1]):.6g} A')
    print(f'success={result.success}, log-R RMSE={np.sqrt(np.mean(result.fun**2)):.4g}')
    print('Jacobian singular values:',np.linalg.svd(result.jac,compute_uv=False))
    if np.any(result.active_mask): print('WARNING: parameter reached a fit bound')
    print(out.to_string(index=False))
    return out


def demo():
    for m in ['mhc','ciet']:
        rows=[]
        for t in [25,0,-20]:
            for eta in [-50,0,50,100]:
                for theta in ([.3,.7] if m=='ciet' else [.5]):
                    I,G=current_and_g(t+273.15,eta/1000,.6,.02,m,theta,1.)
                    if eta==0: assert abs(I)<1e-10
                    h=1e-5
                    fd=(current_and_g(t+273.15,eta/1000+h,.6,.02,m,theta)[0]-current_and_g(t+273.15,eta/1000-h,.6,.02,m,theta)[0])/(2*h)
                    assert np.isclose(G,fd,rtol=1e-6,atol=1e-12)
                    rows.append(dict(T_C=t,eta_mV=eta,theta=theta,c_rel=1.,Rct_ohm=1/G))
        print('\nSYNTHETIC DATA ONLY: true lambda=0.6 eV, scale=0.02 A')
        fit(pd.DataFrame(rows),m)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--csv'); parser.add_argument('--model',choices=['mhc','ciet'],default='mhc')
    args=parser.parse_args()
    if args.csv:
        fit(pd.read_csv(args.csv),args.model).to_csv('fit_result.csv',index=False)
    else:
        demo()

"""Rebuild the same observation-only event fit used for weak pretraining."""
import numpy as np

from classic import fit_dual
from data import COORD

def weak_time_derivative(params,coefficients,coordinates):
    p,center,bend,width=np.asarray(params)
    a,b,ax,bx=np.asarray(coefficients)
    x=coordinates[:,0]-.5
    z=(coordinates[:,1]-(center+p*x+bend*x*x))/width
    derivative_even=(4*z**3-6*z)*np.exp(-z*z)
    derivative_odd=np.sqrt(2*np.e)*(1-2*z*z)*np.exp(-z*z)
    return ((a+ax*x)*derivative_even+(b+bx*x)*derivative_odd)/width


def fields_from_observed(observed):
    components,receipt=fit_dual(observed)
    x=COORD[:,0]-.5
    q_s,wrong_or_right=[],[]
    for y,note in zip(observed,receipt["records"],strict=True):
        curve=np.asarray(note["curves"])
        coeff=np.asarray(note["coefficients"])
        strong=curve[0,0]+2*curve[0,2]*x
        q_s.append(strong)
        work=np.zeros(len(COORD))
        if len(curve)==2:
            weak=curve[1,0]+2*curve[1,2]*x
            work=(weak-strong)*weak_time_derivative(curve[1],coeff[1],COORD)/np.abs(y).max()
        wrong_or_right.append(work)
    return np.stack(q_s),np.stack(wrong_or_right),components,receipt


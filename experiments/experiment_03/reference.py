import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from numpy.polynomial.legendre import leggauss,Legendre
from numpy.polynomial import Polynomial
L,W,E,nu,h0=300.,180.,70000.,.3,12.
patches=[(250,280,20,50),(250,280,130,160),(140,180,95,145)]
weights=np.array([.5,.3,.2]); force=20.
def knots(n):return np.r_[np.zeros(4),np.arange(1,n-3)/(n-3),np.ones(4)]
def quad(breaks,k=8):
 q,w=leggauss(k); return (np.concatenate([(lo+hi)/2+(hi-lo)/2*q for lo,hi in zip(breaks[:-1],breaks[1:])]),np.concatenate([(hi-lo)/2*w for lo,hi in zip(breaks[:-1],breaks[1:])]))
def basis(x,m,clamp):
 pol=[Legendre.basis(i,domain=[0,1]).convert(kind=Polynomial)*(Polynomial([0,0,1]) if clamp else 1) for i in range(m)]
 return [np.column_stack([p.deriv(d)(x) for p in pol]) for d in range(3)]
def tensor(a,b):return np.einsum('qi,rj->qrij',a,b).reshape(len(a)*len(b),a.shape[1]*b.shape[1])
for n,m in [(6,6),(6,8),(8,8)]:
 t=knots(n); a=(t[4:n+4]-t[:n])/4; a=np.outer(a,a).ravel(); x,wx=quad(np.unique(t)); y,wy=quad(np.unique(t)); w=np.outer(wx,wy).ravel()*L*W
 B=tensor(BSpline.design_matrix(x,t,3).toarray(),BSpline.design_matrix(y,t,3).toarray()); X=basis(x,m,True); Y=basis(y,m,False)
 A=tensor(X[2]/L**2,Y[0]); D=tensor(X[0],Y[2]/W**2); C=tensor(X[1]/L,Y[1]/W)
 # transformed curvature vectors, energy positive
 T=[np.sqrt((1+nu)/2)*(A+D),np.sqrt((1-nu)/2)*(A-D),np.sqrt(2*(1-nu))*C]; coef=E/(12*(1-nu**2))*w
 F=[]
 for x0,x1,y0,y1 in patches:
  xp,wp=quad([x0/L,x1/L]);yp,vp=quad([y0/W,y1/W]); P=tensor(basis(xp,m,True)[0],basis(yp,m,False)[0]); F.append(-force*(np.outer(wp,vp).ravel()@P)/((x1-x0)*(y1-y0)/(L*W)))
 F=np.array(F).T
 def raw(r):
  h=h0*(B@r); kh=coef*h**3; K=sum(v.T@(kh[:,None]*v) for v in T); u=cho_solve(cho_factor(K),F); js=np.sum(F*u,axis=0); energy=sum((v@u)**2 for v in T)@weights; g=-3*h0*B.T@(coef*h**2*energy); return js@weights,g,js
 j0=raw(np.ones(n*n))[0]
 def fun(r): j,g,_=raw(r);return j/j0,g/j0
 sol=minimize(fun,np.ones(n*n),jac=True,method='SLSQP',bounds=[(5/12,24/12)]*(n*n),constraints=[{'type':'eq','fun':lambda r:a@r-1,'jac':lambda r:a}],options={'ftol':1e-11,'maxiter':600})
 print(n,m,'baseline',raw(np.ones(n*n))[::2],'final',raw(sol.x)[::2],'improvement',1-sol.fun,'success',sol.success,'iters',sol.nit, 'minmax', min(sol.x)*12,max(sol.x)*12, 'volume',a@sol.x,flush=True)
 print(np.round(sol.x.reshape(n,n)*12,2),flush=True)


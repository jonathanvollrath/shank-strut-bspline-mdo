import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss
L=300.; E=70000.; b=2.; h0=20.
for n in [12,24,48]:
 t=np.r_[np.zeros(4),np.arange(1,n-3)/(n-3),np.ones(4)]
 a=(t[4:n+4]-t[:n])/4
 breaks=np.unique(np.r_[t,.9]); q,w=leggauss(16); x=np.concatenate([(lo+hi)/2+(hi-lo)/2*q for lo,hi in zip(breaks[:-1],breaks[1:])]); W=np.concatenate([(hi-lo)/2*w for lo,hi in zip(breaks[:-1],breaks[1:])]); B=BSpline.design_matrix(x,t,3).toarray();
 M1=5*L*(1-x); M2=30*L*(np.maximum(1-x,0)-np.maximum(.9-x,0)); c=W*L*12/(E*b)*(.5*M1**2+.5*M2**2)
 def fun(r):
  h=20*(B@r); return np.sum(c/h**3), -60*B.T@(c/h**4)
 J0=fun(np.ones(n))[0]
 def f(r):
  j,g=fun(r); return j/J0,g/J0
 sol=minimize(f,np.ones(n),jac=True,method='SLSQP',bounds=[(.4,1.6)]*n,constraints=[{'type':'eq','fun':lambda r:a@r-1,'jac':lambda r:a}],options={'ftol':1e-13,'maxiter':2000})
 r=sol.x; h=20*(B@r); H=B.T@((12*400*c/h**5)[:,None]*B)/J0
 from scipy.linalg import null_space
 U=null_space(a[None,:]); eig=np.linalg.eigvalsh(U.T@H@U)
 H0=B.T@((12*400*c/(20**5))[:,None]*B)/J0; eig0=np.linalg.eigvalsh(U.T@H0@U)
 # KKT mapping
 def proj(z):
  lo=np.min((z-1.6)/a); hi=np.max((z-.4)/a)
  for _ in range(70):
   mid=(lo+hi)/2
   if a@np.clip(z-mid*a,.4,1.6)>1:lo=mid
   else:hi=mid
  return np.clip(z-(lo+hi)/2*a,.4,1.6)
 print(n, 'J0',J0,'J',fun(r)[0], 'reduction',1-sol.fun,'success',sol.success,'niter',sol.nit,'KKT',np.linalg.norm(r-proj(r-f(r)[1]),np.inf),'cond0',eig0[-1]/eig0[0],'condfinal',eig[-1]/eig[0], 'coeff',np.round(r*20,4))
 # compare scalar PGD vs 1.5*exact Hessian (state-response-only curvature), QP active-set
 def solveqp(H,g,r):
  l=.4-r; u=1.6-r; d=np.zeros(n); W=np.where(np.abs(l)<1e-10,-1,np.where(np.abs(u)<1e-10,1,0));
  for it in range(20*n):
   F=np.flatnonzero(W==0); A=np.flatnonzero(W!=0); q=g+H@d; v=np.zeros(n)
   if len(F)<1: raise RuntimeError('no free')
   hf=H[np.ix_(F,F)]; af=a[F]; z=np.linalg.solve(hf,np.column_stack([-q[F],af])); lam=(af@z[:,0])/(af@z[:,1]); v[F]=z[:,0]-lam*z[:,1]
   if np.linalg.norm(v,np.inf)<1e-10:
    qbar=q+lam*a; viol=W*qbar; viol[F]=-np.inf
    if len(A)==0 or np.max(viol)<1e-11: return d
    W[np.argmax(viol)]=0; continue
   al=np.full(n,np.inf); pos=v>1e-12; neg=v<-1e-12; al[pos]=(u[pos]-d[pos])/v[pos]; al[neg]=(l[neg]-d[neg])/v[neg]; j=np.argmin(al); step=max(0,min(1,al[j])); d+=step*v
   if step<1-1e-12: W[j]=1 if v[j]>0 else -1
  raise RuntimeError('QP loop')
 for method in ['PGD','BB-PGD','Newton']:
  r=np.ones(n); oldr=oldg=None; ev=0
  for k in range(20000):
   j,g=f(r); ev+=1; res=np.linalg.norm(r-proj(r-g),np.inf)
   if res<1e-7:break
   if method=='Newton':
    h=20*(B@r); H=1.5*B.T@((12*400*c/h**5)[:,None]*B)/J0; H+=1e-4*np.trace(H)/n*np.eye(n); d=solveqp(H,g,r)
   else:
    s=1.
    if method=='BB-PGD' and oldr is not None:
     dr=r-oldr; dg=g-oldg; s=np.clip(dr@dr/max(dr@dg,1e-30),1e-4,1e4)
    d=proj(r-s*g)-r
   alpha=1.; oldr=r.copy(); oldg=g.copy()
   while alpha>1e-12:
    new=r+alpha*d; j2=f(new)[0]; ev+=1
    if j2<=j+1e-4*alpha*(g@d)+1e-15: break
    alpha*=.5
   r=new
  print(method,k,ev,res,f(r)[0])


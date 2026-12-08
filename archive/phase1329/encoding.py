"""Fixed coordinate maps, observed dip estimation and the same-map sparse control."""
import numpy as np

from data import KNOWN, T, X


def direction_dictionary():
    p = np.r_[-np.linspace(.72,.08,25),np.linspace(.08,.72,25)]
    t0 = np.linspace(.20,.80,25)
    P, T0 = np.meshgrid(p,t0,indexing="ij")
    tau = T0.ravel()[:,None]+P.ravel()[:,None]*(X[KNOWN]-.5)
    z = (T-tau[...,None])/.053
    return P.ravel(), ((1.-2*z*z)*np.exp(-z*z)).reshape(len(z),-1)


def infer_directions(observations):
    """Fit a strong Ricker arrival and search the opposite sign in its residual."""
    p, bank = direction_dictionary()
    result = []
    y = observations.reshape(len(observations), -1).astype(float)
    for center in (.24,.76):
        w = np.repeat(np.exp(-.25*((X[KNOWN]-center)/.32)**2),len(T))
        atoms = bank*w
        atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
        yw = y*w
        coeff = yw @ atoms.T
        first = np.argmax(np.abs(coeff),axis=1)
        residual = yw-atoms[first]*coeff[np.arange(len(y)),first,None]
        second_score = np.abs(residual @ atoms.T)
        second_score[np.sign(p)[None,:]==np.sign(p[first])[:,None]] = -1.
        second = np.argmax(second_score,axis=1)
        result.append(np.stack([p[first],p[second]],axis=1))
    return np.stack(result,axis=1)


def axis_frequencies(modes):
    return np.pi*np.array(modes)/2.


def enc(value, w):
    phase = value*w
    c,s = np.cos(phase),np.sin(phase)
    return np.concatenate((c,s),axis=-1), np.concatenate((-s*w,c*w),axis=-1)


def features(points, directions, mode):
    """Explicit derivatives in the source PINNslope normalized x and t."""
    points = np.asarray(points, dtype=np.float64)
    xx, tt = points[None,:,:1],points[None,:,1:]
    n = len(directions)
    keep_t = (0,2,4,6,8,11,14,18,21,24,28,31)
    f_x, d_x = enc(xx,axis_frequencies(np.arange(8)))
    f_t, d_t = enc(tt,axis_frequencies(np.arange(32) if mode=="original" else keep_t))
    constant = np.concatenate((f_x,f_t),axis=-1)
    dx = np.concatenate((d_x,np.zeros_like(d_t)),axis=-1)
    dt = np.concatenate((np.zeros_like(d_x),d_t),axis=-1)
    if mode=="original":
        return tuple(np.broadcast_to(v,(n,*v.shape[1:])).copy() for v in (constant,dx,dt))
    vx, vt, band = np.meshgrid((.24,.76),(.22,.36,.50,.64,.78),(0,1),indexing="ij")
    if mode=="isotropic":
        directions = np.zeros_like(directions)
    dip = directions[:,np.repeat(np.arange(2),10),band.ravel()][:,None,:]
    qx = xx-vx.ravel()
    q = tt-vt.ravel()-dip*qx
    st = np.array([.083,.113])[band.ravel()]
    sx = .29
    w = 2*np.pi*6
    e = np.exp(-.5*((qx/sx)**2+(q/st)**2))
    cos,sin = np.cos(w*q),np.sin(w*q)
    f = np.concatenate((e*cos,e*sin),axis=-1)
    f_q = np.concatenate((e*(-q/st**2*cos-w*sin),e*(-q/st**2*sin+w*cos)),axis=-1)
    f_x = np.concatenate(
        (-qx/sx**2*e*cos-dip*f_q[...,:20],-qx/sx**2*e*sin-dip*f_q[...,20:]),axis=-1)
    return tuple(np.concatenate((np.broadcast_to(g,(n,*g.shape[1:])),l),axis=-1)
                 for g,l in ((constant,f),(dx,f_x),(dt,f_q)))


def sparse_wave(full, observed_index, observations, iterations):
    """Same feature columns, normalization on observed rows and L1 FISTA."""
    y = observations.reshape(len(observations),-1).astype(float)
    source = full[:,observed_index]
    norms = np.maximum(np.linalg.norm(source,axis=1),1e-10)
    A = source/norms[:,None,:]
    gram = np.swapaxes(A,1,2) @ A
    score = np.einsum("bni,bn->bi",A,y)
    cut = .02*np.max(np.abs(score),axis=1,keepdims=True)
    lip = np.linalg.eigvalsh(gram)[:,-1,None]
    coeff, aux = np.zeros_like(score),np.zeros_like(score)
    momentum = 1.
    for _ in range(iterations):
        grad = np.einsum("bij,bj->bi",gram,aux)-score
        step = aux-grad/lip
        update = np.sign(step)*np.maximum(np.abs(step)-cut/lip,0.)
        following = (1.+np.sqrt(1.+4.*momentum**2))/2.
        aux = update+(momentum-1.)/following*(update-coeff)
        coeff, momentum = update, following
    z = np.einsum("bni,bi->bn",full/norms[:,None,:],coeff)
    grad = np.einsum("bij,bj->bi",gram,coeff)-score
    kkt = np.where(coeff!=0,np.abs(grad+cut*np.sign(coeff)),np.maximum(np.abs(grad)-cut,0.))
    return z, float(np.max(kkt/np.maximum(np.max(np.abs(score),axis=1,keepdims=True),1e-12)))


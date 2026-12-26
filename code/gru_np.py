"""A recurrent control written directly in NumPy: one GRU layer, 24-hour input window.

No deep-learning framework is installed here, so the cell, the backpropagation through time and the
Adam update are written out. The point of the exercise is a fair test of the paper's claim that
features matter more than model class: a sequence model that sees the same 24 hours of inputs.
"""
import numpy as np

def sig(x): return 1.0/(1.0+np.exp(-np.clip(x,-30,30)))

class GRU:
    def __init__(self, d, H, rng, out=1):
        s = 1/np.sqrt(H)
        self.p = {"Wz": rng.normal(0,1/np.sqrt(d),(d,H)), "Uz": rng.normal(0,s,(H,H)), "bz": np.zeros(H),
                  "Wr": rng.normal(0,1/np.sqrt(d),(d,H)), "Ur": rng.normal(0,s,(H,H)), "br": np.zeros(H),
                  "Wh": rng.normal(0,1/np.sqrt(d),(d,H)), "Uh": rng.normal(0,s,(H,H)), "bh": np.zeros(H),
                  "Wo": rng.normal(0,s,(H,out)), "bo": np.zeros(out)}
        self.m = {k: np.zeros_like(v) for k,v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k,v in self.p.items()}
        self.t = 0

    def forward(self, X):                      # X: (B,T,d)
        p = self.p; B,T,_ = X.shape; H = p["Uz"].shape[0]
        h = np.zeros((B,H)); cache = []
        for t in range(T):
            x = X[:,t,:]
            z = sig(x@p["Wz"] + h@p["Uz"] + p["bz"])
            r = sig(x@p["Wr"] + h@p["Ur"] + p["br"])
            n = np.tanh(x@p["Wh"] + (r*h)@p["Uh"] + p["bh"])
            hn = (1-z)*n + z*h
            cache.append((x,h,z,r,n,hn)); h = hn
        y = h@p["Wo"] + p["bo"]
        return y, (cache, h)

    def backward(self, X, dy, cache):
        p = self.p; cacheT, hT = cache; B,T,d = X.shape; H = p["Uz"].shape[0]
        g = {k: np.zeros_like(v) for k,v in p.items()}
        g["Wo"] = hT.T@dy; g["bo"] = dy.sum(0)
        dh = dy@p["Wo"].T
        for t in range(T-1,-1,-1):
            x,h,z,r,n,hn = cacheT[t]
            dh += 0.0
            dn = dh*(1-z); dz = dh*(h-n); dh_prev = dh*z
            dan = dn*(1-n*n)
            g["Wh"] += x.T@dan; g["bh"] += dan.sum(0)
            rh = r*h
            g["Uh"] += rh.T@dan; drh = dan@p["Uh"].T
            dr = drh*h; dh_prev += drh*r
            dar = dr*r*(1-r)
            g["Wr"] += x.T@dar; g["Ur"] += h.T@dar; g["br"] += dar.sum(0); dh_prev += dar@p["Ur"].T
            daz = dz*z*(1-z)
            g["Wz"] += x.T@daz; g["Uz"] += h.T@daz; g["bz"] += daz.sum(0); dh_prev += daz@p["Uz"].T
            dh = dh_prev
        return g

    def step(self, g, lr=3e-3, clip=5.0):
        self.t += 1
        for k in self.p:
            gk = np.clip(g[k], -clip, clip)
            self.m[k] = 0.9*self.m[k] + 0.1*gk
            self.v[k] = 0.999*self.v[k] + 0.001*gk*gk
            self.p[k] -= lr*(self.m[k]/(1-0.9**self.t))/(np.sqrt(self.v[k]/(1-0.999**self.t))+1e-8)


def grad_check(seed=0):
    rng = np.random.default_rng(seed)
    B,T,d,H = 4,3,3,2
    net = GRU(d,H,rng)
    X = rng.normal(0,1,(B,T,d)); Y = rng.normal(0,1,(B,1))
    y,_ = net.forward(X); cache = net.forward(X)[1]
    dy = 2*(y-Y)/B
    g = net.backward(X, dy, cache)
    err = 0.0
    for k in net.p:
        flat = net.p[k].reshape(-1)
        for i in range(min(flat.size, 6)):
            old = flat[i]; eps = 1e-5
            flat[i] = old+eps; yp = net.forward(X)[0]; lp = np.mean((yp-Y)**2)
            flat[i] = old-eps; ym = net.forward(X)[0]; lm = np.mean((ym-Y)**2)
            flat[i] = old
            num = (lp-lm)/(2*eps); ana = g[k].reshape(-1)[i]
            err = max(err, abs(num-ana)/max(1e-8,abs(num)+abs(ana)))
    return err

if __name__ == "__main__":
    print("max relative gradient error: %.3e" % grad_check())

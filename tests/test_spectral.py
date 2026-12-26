import numpy as np
from src.spectral import design, audit, witness, banks, joint, nominal_width


def test_real_design():
    for m in range(1,7):
        q=design(m)
        for i,x in enumerate(q):
            for j,y in enumerate(q):
                np.testing.assert_array_equal(x.T@y+y.T@x, 2*(i==j)*q[0])


def test_all_matched_but_width():
    result=audit()
    assert result['no_anchor']==[72,88]
    assert result['timeline'][-1]['disjoint']==96
    assert result['timeline'][-1]['aligned']==72
    for m in (2,3,4,5):
        w,a,b=banks(m,32)
        z=np.linspace(-.75,1.25,m+1)
        k=np.vstack([c*np.eye(32) for c in z])
        x,y=[joint(w,h)@k for h in (a,b)]
        np.testing.assert_allclose(x.T@x,y.T@y,atol=1e-12)
        assert nominal_width(joint(w,b))-32==m*(nominal_width(joint(w,a))-32)


def test_witness():
    rng=np.random.default_rng(437)
    for n,d,k in [(17,3,9),(60,12,25),(21,4,9)]:
        x=rng.normal(size=(n,k))
        e=rng.normal(size=(n,d))
        p,q=witness(x,e)
        np.testing.assert_allclose(p@e,q@e,atol=1e-12)
        assert (p>=0).all() and (q>=0).all() and np.isclose(p.sum(),1) and np.isclose(q.sum(),1)
        assert np.linalg.norm((p-q)@x)>=2*np.linalg.svd(x-x.mean(0),compute_uv=False)[d]/np.sqrt(n)

"""Deferred runtime acceptance fixtures. Not executed at Stage47 coding gate."""
import argparse
import numpy as np
from fractions import Fraction
from certified_intervals import PeriodicFFTDEV, Interval


def main():
    p=argparse.ArgumentParser(); p.add_argument('--mpi',action='store_true'); p.add_argument('--gpu',action='store_true'); args=p.parse_args()
    comm=None
    if args.mpi:
        from mpi4py import MPI
        comm=MPI.COMM_WORLD
    backend='gpu' if args.gpu else 'cpu'
    opts=dict(comm=comm,backend=backend)
    for shape in ((9,7),(8,5,3)):
        for shift in (0,2):
            s=PeriodicFFTDEV(shape,weights=(1,)*len(shape),shift=shift,**opts)
            grid=np.arange(np.prod(shape),dtype=np.float64).reshape(shape)
            x=(grid%7)-3
            if shift==0: x-=x.mean()
            # Use integer unprojected grid for exact Poisson RHS.
            t=(grid%7)-3 if shift==0 else x
            b=shift*t.copy()
            for j in range(len(shape)): b+=2*t-np.roll(t,1,j)-np.roll(t,-1,j)
            l,h=s.rows[s.rank]; b=b[l:h]; x=x[l:h]
            result=s.solve(b); assert result.converged
            assert np.max(abs(result.candidate-x))<1e-9
            proof=s.verify(b,result.candidate,bits=128)
            assert not proof.verification_certified
            orig=(grid%7)-3
            mean=Fraction(sum(map(int,orig.flat)),orig.size) if shift==0 else Fraction(0)
            for val,iv in zip(orig[l:h].flat,proof.enclosure()):
                assert iv.lower<=Fraction(int(val))-mean<=iv.upper
            if shift:
                reaction=1+(grid%3); b2=b.copy()+(reaction[l:h]-shift)*x
                cg=s.solve_reaction(b2,reaction[l:h]); assert cg.converged
                assert np.max(abs(cg.candidate-x))<1e-8
                intervals=np.empty(b.shape,dtype=object)
                for i in np.ndindex(b.shape): intervals[i]=Interval.bounds(int(b[i])-1,int(b[i])+1,128)
                q=s.verify(intervals,result.candidate); assert q.radius_raw>0
            else:
                try: s.verify(b+1,result.candidate)
                except ValueError: pass
                else: raise AssertionError('incompatible mean accepted')
    if comm is None or comm.Get_size()==1:
        s=PeriodicFFTDEV((2,),shift=1,**opts); result=s.solve([5,-5]); assert result.converged
        assert np.max(abs(result.candidate-[1,-1]))<1e-10
    print('Stage47 deferred fixture PASS',backend)

if __name__=='__main__': main()

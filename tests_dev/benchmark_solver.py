import random, time
from certified_intervals import Matrix, solve_linear_verified

random.seed(3801)
for n in (4,8,16,32):
    bits=128
    rows=[]
    for i in range(n):
        row=[]
        off=0
        for j in range(n):
            if i==j:
                row.append(0)
            else:
                v=random.randint(-2,2)
                row.append(v); off+=abs(v)
        row[i]=off+5
        rows.append(row)
    A=Matrix(rows,bits=bits)
    x=[(i%5)-2 for i in range(n)]
    b=A@x
    t=time.perf_counter(); c=solve_linear_verified(A,b,backend='auto',use_mpi=False); dt=time.perf_counter()-t
    assert all(z.contains(v) for z,v in zip(c.enclosure,x))
    print(n, c.backend.candidate_backend, float(c.gamma), dt)

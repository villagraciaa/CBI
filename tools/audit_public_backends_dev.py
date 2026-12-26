#!/usr/bin/env python3
"""Inventory every public export; signature flags do not certify implementations."""
import csv, hashlib, inspect, sys
from pathlib import Path
import certified_intervals as c
root=Path(c.__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('PUBLIC_BACKEND_INVENTORY.csv')
with out.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['export','declared_module','kind','source_path','sha256','signature','backend_parameter','comm_parameter','proof_backend_parameter','workspace_parameter','method_flags','evidence_status'])
    for name in sorted(c.__all__):
        obj=getattr(c,name);module=getattr(obj,'__module__',type(obj).__module__)
        try:sig=inspect.signature(obj);params=set(sig.parameters);sig=str(sig)
        except (TypeError,ValueError):params=set();sig=''
        try:
            p=Path(inspect.getsourcefile(obj) or '').resolve();rel=p.relative_to(root);digest=hashlib.sha256(p.read_bytes()).hexdigest()
        except (TypeError,ValueError,OSError):rel='';digest=''
        methods=[]
        if inspect.isclass(obj):
            for k,v in inspect.getmembers(obj):
                if k.startswith('_') or not callable(v):continue
                try:a=set(inspect.signature(v).parameters)
                except (TypeError,ValueError):continue
                flags=sorted(a&{'backend','comm','proof_backend','gpu_device','max_workspace_bytes','max_memory_bytes'})
                if flags:methods.append(k+':'+','.join(flags))
        w.writerow([name,module,'class' if inspect.isclass(obj) else 'callable' if callable(obj) else 'value',rel,digest,sig,'backend' in params,'comm' in params,'proof_backend' in params,any('bytes' in x for x in params),';'.join(methods),'STATIC_ONLY_NOT_BACKEND_CERTIFICATION'])
print('static inventory',len(c.__all__))

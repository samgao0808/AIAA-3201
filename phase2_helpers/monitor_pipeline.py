"""Read-only monitor for the one authorized GPU job; exits when job finishes."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time

# Configurable HPC home root (AIAA3201_HPC_ROOT); defaults to the original cluster path.
_HPC_ROOT = os.environ.get('AIAA3201_HPC_ROOT', '/hpc/home/aiaa3201_001')
root = Path(_HPC_ROOT + '/aiaa3201_phase2')
last = None
heartbeat = 0
while True:
    result = subprocess.run(['jjobs','26980'],capture_output=True,text=True,encoding='utf-8',errors='replace')
    status = result.stdout.strip()
    if status != last or time.monotonic()-heartbeat > 110:
        print(datetime.now().isoformat(),status,flush=True)
        last,heartbeat = status,time.monotonic()
    for label in ['smoke64','full','sparse']:
        run = root/'runs'/f'{label}_26980'
        marker = root/'logs'/f'monitor_{label}_26980.reported'
        if (run/'smoke_summary.json').is_file() and not marker.exists():
            print(label,(run/'smoke_summary.json').read_text(),flush=True)
            marker.touch()
    lines = result.stdout.splitlines()
    state = lines[-1].split()[2] if len(lines)>1 and len(lines[-1].split())>2 else ''
    if state in ['DONE','EXIT']:
        print('JOB_TERMINAL',state,flush=True)
        for label in ['smoke64','full','sparse']:
            run = root/'runs'/f'{label}_26980'
            for name in ['run.log','evaluation.log']:
                p = run/name
                if p.is_file():
                    print(str(p),p.read_text(errors='replace').replace('\r','\n')[-2500:],flush=True)
        break
    time.sleep(30)

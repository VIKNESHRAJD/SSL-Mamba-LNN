import importlib.metadata
import platform
import shutil
import sys

print('Python:',sys.version)
print('Platform:',platform.platform(),platform.machine())
print('Free disk GiB:',round(shutil.disk_usage('.').free/2**30,2))
for package in ('polars','duckdb','pytest','torch'):
    try: print(package,importlib.metadata.version(package))
    except importlib.metadata.PackageNotFoundError: print(package,'not installed')
try:
    import torch
    print('CUDA:',torch.cuda.is_available(),'MPS:',torch.backends.mps.is_available())
except ImportError:
    print('Torch optional in Phase 1; install before modelling.')

"""
Copyright © 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu.
"""

import sys
from platform import python_version

try:
    import torch
    _torch_version = torch.__version__
except ImportError:
    _torch_version = "not installed"

version = "0.1.0"

version_str = f"""
Micro-copilot version: \t{version} 
platform:       \t{sys.platform} 
python version: \t{python_version()} 
torch version:  \t{_torch_version}"""

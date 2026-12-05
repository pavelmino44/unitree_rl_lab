"""Download/validate the pinned Go1 TorchScript before launching Isaac Sim."""
import argparse
import importlib.util
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cache-dir', default=None)
parser.add_argument('--offline', action='store_true', help='Validate bundled/local model only; never use HTTP')
args = parser.parse_args()
# Do not import unitree_rl_lab.tasks: this command needs no Isaac/Kit startup.
path = Path(__file__).resolve().parents[2] / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go1/real/network_file.py'
spec = importlib.util.spec_from_file_location('go1_network_file', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
local_file = module.ensure_go1_network(args.cache_dir, allow_download=not args.offline)
print(f'GO1 ACTUATOR VERIFIED: {local_file}')
print(f'SHA256: {module.EXPECTED_SHA256}')

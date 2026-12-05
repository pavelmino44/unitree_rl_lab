"""Capture the code actually used by training, including uncommitted sources."""
import hashlib
from pathlib import Path
import subprocess


def source_provenance():
    current = Path(__file__).resolve()
    root = next((p for p in current.parents if (p / '.git').exists()), None)
    files = sorted(current.parent.glob('*.py'))
    if root is None:
        return {'git_head': None, 'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    files += [root / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go1/actions.py',
              root / 'source/unitree_rl_lab/unitree_rl_lab/utils/export_deploy_cfg.py']
    def git(*args):
        try:
            return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        except (OSError, subprocess.SubprocessError):
            return None
    result = {'git_head': git('rev-parse', 'HEAD'), 'git_branch': git('branch', '--show-current'),
              'working_tree_status': git('status', '--short'),
              'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    if (root.parent / '.git').exists():
        try:
            result['parent_git_head'] = subprocess.check_output(['git', '-C', str(root.parent), 'rev-parse', 'HEAD'], timeout=5).decode().strip()
        except (OSError, subprocess.SubprocessError):
            result['parent_git_head'] = None
    return result

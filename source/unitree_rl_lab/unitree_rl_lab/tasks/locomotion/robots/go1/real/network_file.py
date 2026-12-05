"""Verified local Go1 actuator model, independent of Isaac/omni.client.

The network's known digest is checked BEFORE deserializing any TorchScript.
"""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile

EXPECTED_SHA256 = 'd7ae096eb4cbee2ff40e394bbee07c6d95fef340007531ca0eb97ea3367b1027'
SOURCES = (
    'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/ActuatorNets/Unitree/unitree_go1.pt',
    'https://raw.githubusercontent.com/Improbable-AI/walk-these-ways/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/resources/actuator_nets/unitree_go1.pt',
)
MAX_BYTES = 1024 * 1024
BUNDLED_FILE = Path(__file__).with_name('assets') / 'unitree_go1.pt'


def validate_network_bytes(payload):
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f'Go1 actuator SHA-256 mismatch (bytes={len(payload)}, sha256={digest}); expected {EXPECTED_SHA256}')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt Go1 TorchScript ZIP')
    import torch
    network = torch.jit.load(io.BytesIO(payload), map_location='cpu').eval()
    with torch.inference_mode():
        result = network(torch.zeros(2, 6))
    if result.shape != (2, 1) or not torch.isfinite(result).all():
        raise ValueError('Go1 actuator returned an invalid shape or nonfinite torque')
    return digest


def validate_network_file(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f'Invalid local Go1 actuator file: {path}')
    validate_network_bytes(path.read_bytes())
    return str(path)


def _download(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'unitree-rl-lab-go1/7.1'})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError('Go1 actuator download exceeds the expected size limit')
    return payload


def ensure_go1_network(cache_dir=None, *, allow_download=True):
    """Return a validated local path; an explicit override is never overwritten."""
    override = os.environ.get('GO1_ACTUATOR_NET_FILE')
    if override:
        return validate_network_file(override)
    if cache_dir is None and BUNDLED_FILE.exists():
        return validate_network_file(BUNDLED_FILE)
    cache = Path(cache_dir).expanduser() if cache_dir is not None else Path.home() / '.cache/unitree_rl_lab/actuator_nets'
    target = cache / f'unitree_go1_{EXPECTED_SHA256[:12]}.pt'
    if target.exists():
        try:
            return validate_network_file(target)
        except (ValueError, RuntimeError, zipfile.BadZipFile, OSError):
            if not allow_download:
                raise
    elif not allow_download:
        raise FileNotFoundError(f'No verified Go1 actuator in {target}; prepare it before offline training')
    errors = []
    for url in SOURCES:
        try:
            payload = _download(url)
            validate_network_bytes(payload)
        except Exception as error:
            errors.append(f'{url}: {type(error).__name__}: {error}')
            continue
        cache.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='go1_actuator_', suffix='.pt', dir=cache)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(payload)
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return str(target.resolve())
    raise RuntimeError('Could not obtain a verified Go1 actuator. No invalid file was installed.\n' + '\n'.join(errors))

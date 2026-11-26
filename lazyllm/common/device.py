# -*- coding: utf-8 -*-
"""Unified accelerator probing for NVIDIA GPU, Ascend NPU and Hygon DCU(HCU).

The three backends share this module, but each image only needs the SMI tool of
its own platform.  This keeps the NPU and DCU code paths common without trying
to make a single image run everywhere.
"""
import os
import re
import shutil
import subprocess
import importlib.util
from collections import defaultdict

import lazyllm
from .logger import LOG

BACKEND_NVIDIA = 'nvidia'
BACKEND_ASCEND = 'ascend'
BACKEND_HYGON = 'hygon'
BACKEND_CPU = 'cpu'

VISIBLE_ENV = {
    BACKEND_NVIDIA: 'CUDA_VISIBLE_DEVICES',
    BACKEND_ASCEND: 'ASCEND_RT_VISIBLE_DEVICES',
    BACKEND_HYGON: 'HIP_VISIBLE_DEVICES',
}

DEVICE_LABEL = {
    BACKEND_NVIDIA: 'GPU',
    BACKEND_ASCEND: 'NPU',
    BACKEND_HYGON: 'HCU',
}

VISIBLE_CONFIG_KEY = {
    BACKEND_NVIDIA: 'cuda_visible',
    BACKEND_ASCEND: 'npu_visible',
    BACKEND_HYGON: 'hygon_visible',
}

_SMI_TIMEOUT = 10


# ---------------------------------------------------------------------------
# backend detection / visible-device helpers
# ---------------------------------------------------------------------------
def is_nvidia_available():
    return shutil.which('nvidia-smi') is not None


def is_ascend_available():
    if importlib.util.find_spec('torch_npu') is not None:
        return True
    return shutil.which('npu-smi') is not None


def is_hygon_available():
    return shutil.which('hy-smi') is not None


def detect_backend():
    """Return the accelerator backend available in this container."""
    if is_nvidia_available():
        return BACKEND_NVIDIA
    if is_hygon_available():
        return BACKEND_HYGON
    if is_ascend_available():
        return BACKEND_ASCEND
    return BACKEND_CPU


def get_visible_env(backend=None):
    return VISIBLE_ENV.get(backend or detect_backend())


def _config_enabled(key, default=False):
    try:
        return bool(lazyllm.config[key])
    except (KeyError, AttributeError, TypeError):
        return default


def visible_devices_enabled(backend=None):
    backend = backend or detect_backend()
    return _config_enabled(VISIBLE_CONFIG_KEY.get(backend), False)


def parse_visible_devices(backend=None):
    """Parse the visible-device env var into a set of ints, or None if unset."""
    env_name = get_visible_env(backend)
    raw = (os.getenv(env_name) or '').strip() if env_name else ''
    if not raw:
        return None
    result = set()
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        try:
            result.add(int(item))
        except ValueError:
            LOG.warning(f'Ignore invalid device id {item!r} in {env_name}')
    return result or None


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def _to_int(value):
    if value is None:
        return None
    match = re.search(r'-?\d[\d,]*', str(value))
    return int(match.group(0).replace(',', '')) if match else None


def _to_float(value):
    if value is None:
        return None
    match = re.search(r'-?\d+(?:\.\d+)?', str(value))
    return float(match.group(0)) if match else None


def _to_number(value):
    token = str(value).strip()
    if token.upper() in ('TRUE', 'FALSE'):
        return token.upper() == 'TRUE'
    if re.fullmatch(r'-?\d+', token):
        return int(token)
    if re.fullmatch(r'-?\d+\.\d+', token):
        return float(token)
    return token


def _run_smi(command, timeout=_SMI_TIMEOUT):
    """Run an SMI command; return stdout, or '' when unavailable/failed."""
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout, errors='ignore')
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as e:
        LOG.warning(f'SMI command failed: {" ".join(command)}: {e}')
        return ''
    if result.returncode != 0:
        LOG.warning(f'SMI command returned {result.returncode}: {" ".join(command)} '
                    f'{result.stderr.strip()}')
        return ''
    return result.stdout


# ---------------------------------------------------------------------------
# Ascend NPU (kept here so every backend shares one parser location)
# ---------------------------------------------------------------------------
def parse_npu_smi_info(output):
    # npu-smi prints two rows per NPU. The first row carries the NPU index and name;
    # the second row carries the Bus-Id and a combined cell holding AICore(%), then
    # Memory-Usage(MB) and HBM-Usage(MB). We take the LAST "used / total" pair of that
    # row, which is HBM-Usage regardless of whether the columns are pipe-separated.
    results, current_index = [], None
    pair_re = re.compile(r'(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)')
    for line in (output or '').splitlines():
        line = line.strip()
        if not line.startswith('|'):
            current_index = None
            continue
        cells = [c.strip() for c in line.strip('|').split('|')]
        first = cells[0].split()[0] if cells and cells[0] else ''
        if not first.isdigit():
            continue
        if len(cells) > 1 and ':' in cells[1]:  # second row of an NPU (Bus-Id present)
            index = current_index if current_index is not None else int(first)
            pairs = pair_re.findall(' '.join(cells[2:]))
            if pairs:
                used, total = float(pairs[-1][0]), float(pairs[-1][1])
                if total > 0:
                    results.append({'index': index, 'hbm_total_mib': int(total),
                                    'hbm_used_mib': int(used), 'hbm_free_mib': int(total - used)})
            current_index = None
        else:  # first row of an NPU: cell[0] is "<index> <name>"
            current_index = int(first)
    return results


def _ascend_physical_to_logical():
    """Map /dev/davinciX to the logical ids used by ASCEND_RT_VISIBLE_DEVICES."""
    try:
        phys_ids = sorted({int(name[7:]) for name in os.listdir('/dev')
                           if name.startswith('davinci') and name[7:].isdigit()})
    except OSError:
        return {}
    return {phys: idx for idx, phys in enumerate(phys_ids)}


# ---------------------------------------------------------------------------
# Hygon DCU / hy-smi parsers
# ---------------------------------------------------------------------------
_HCU_KV_RE = re.compile(r'HCU\[(\d+)\]\s*:\s*(.*?)\s*:\s*(.*)$')


def _parse_hcu_key_values(output):
    """Parse `HCU[i] : Some Key: value` lines into {i: {'some key': 'value'}}."""
    result = defaultdict(dict)
    for raw in (output or '').splitlines():
        match = _HCU_KV_RE.search(raw.strip())
        if not match:
            continue
        result[int(match.group(1))][match.group(2).strip().lower()] = match.group(3).strip()
    return dict(result)


def parse_hy_smi_meminfo(output):
    result = {}
    for idx, items in _parse_hcu_key_values(output).items():
        total = _to_int(items.get('vram total memory (mib)'))
        used = _to_int(items.get('vram total used memory (mib)'))
        if total is not None or used is not None:
            result[idx] = {'total_mib': total, 'used_mib': used}
    return result


def parse_hy_smi_memavailable(output):
    result = {}
    for idx, items in _parse_hcu_key_values(output).items():
        free = _to_int(items.get('available memory size (mib)'))
        if free is not None:
            result[idx] = free
    return result


def parse_hy_smi_memuse(output):
    result = {}
    for idx, items in _parse_hcu_key_values(output).items():
        percent = _to_float(items.get('hcu memory use (%)'))
        if percent is not None:
            result[idx] = percent
    return result


def parse_hy_smi_util(output):
    """Prefer 'util in last second' over the instantaneous 'HCU use' value."""
    result = {}
    for idx, items in _parse_hcu_key_values(output).items():
        percent = _to_float(items.get('hcu util in last second'))
        if percent is None:
            percent = _to_float(items.get('hcu use (%)'))
        if percent is not None:
            result[idx] = percent
    return result


_TEMP_KEYS = (
    'temperature (sensor junction) (c)',
    'temperature (sensor edge) (c)',
    'temperature (sensor core) (c)',
    'temperature (sensor mem) (c)',
)


def parse_hy_smi_temp(output):
    result = {}
    for idx, items in _parse_hcu_key_values(output).items():
        for key in _TEMP_KEYS:
            temp = _to_float(items.get(key))
            if temp is not None:
                result[idx] = temp
                break
    return result


def parse_hy_smi_productname(output):
    result = {}
    for idx, items in _parse_hcu_key_values(output).items():
        series = items.get('card series')
        if series:
            result[idx] = {'series': series, 'vendor': items.get('card vendor')}
    return result


def parse_hy_smi_deviceid(output):
    result = {}
    for idx, items in _parse_hcu_key_values(output).items():
        device_id = items.get('device id')
        if device_id:
            result[idx] = device_id
    return result


def parse_hy_smi_driver_version(output):
    match = re.search(r'Driver Version\s*:\s*(\S+)', output or '', re.I)
    return match.group(1) if match else None


def parse_hy_smi_topo_numa(output):
    result = {}
    pattern = re.compile(r'HCU\[(\d+)\]\s*:\s*\(Topology\)\s*Numa Node\s+(\d+)', re.I)
    for match in pattern.finditer(output or ''):
        result[int(match.group(1))] = int(match.group(2))
    return result


def parse_hy_smi_pids(output):
    result = []
    for block in re.split(r'(?m)^\s*PID:\s*', output or '')[1:]:
        lines = block.splitlines()
        if not lines:
            continue
        pid = _to_int(lines[0])
        if pid is None:
            continue
        fields = {}
        for line in lines[1:]:
            if ':' in line:
                key, value = line.split(':', 1)
                fields[key.strip().lower()] = value.strip()
        indices = [_to_int(x) for x in re.findall(r'\d+', fields.get('hcu index', ''))]
        result.append({
            'pid': pid,
            'hcu_indices': [x for x in indices if x is not None],
            'vram_used_mib': _to_int(fields.get('vram used(mib)')),
            'pci_bus': fields.get('pci bus'),
        })
    return result


def parse_hy_smi_topo(output):
    """Parse the four matrix sections of `hy-smi --showtopo`."""
    result = {}
    section = None
    for raw in (output or '').splitlines():
        line = raw.strip()
        lower = line.lower()
        if 'between hcus' in lower:
            if 'accessible' in lower:
                section = 'access'
            elif 'weight' in lower:
                section = 'weight'
            elif 'hops' in lower:
                section = 'hops'
            elif 'type' in lower:
                section = 'link_type'
            else:
                section = None
            continue
        if 'numa node' in lower or 'end of smi' in lower:
            section = None
            continue
        match = re.match(r'^HCU\[(\d+)\]\s+(.+)$', line)
        if not match or not section:
            continue
        cells = match.group(2).split()
        if all(re.fullmatch(r'HCU\[\d+\]', cell) for cell in cells):
            continue
        result.setdefault(section, {})[int(match.group(1))] = [_to_number(c) for c in cells]
    return result


def _hy_smi_commands(timeout):
    commands = {
        'meminfo': ['--showmeminfo', 'vram'],
        'memavailable': ['--showmemavailable'],
        'util': ['-u', '--showhcuutil'],
        'memuse': ['--showmemuse'],
        'temp': ['-t'],
        'product': ['--showproductname'],
        'deviceid': ['-i'],
        'driver': ['--showdriverversion'],
        'topo': ['--showtopo'],
        'numa': ['--showtoponuma'],
        'pids': ['--showpids'],
    }
    return {name: _run_smi(['hy-smi'] + args, timeout) for name, args in commands.items()}


def collect_hygon_status(timeout=_SMI_TIMEOUT):
    """Collect Hygon DCU/HCU information in the unified GPU-status schema."""
    out = _hy_smi_commands(timeout)
    meminfo = parse_hy_smi_meminfo(out['meminfo'])
    memavailable = parse_hy_smi_memavailable(out['memavailable'])
    memuse = parse_hy_smi_memuse(out['memuse'])
    util = parse_hy_smi_util(out['util'])
    temps = parse_hy_smi_temp(out['temp'])
    products = parse_hy_smi_productname(out['product'])
    device_ids = parse_hy_smi_deviceid(out['deviceid'])
    numa = parse_hy_smi_topo_numa(out['numa'])
    pids = parse_hy_smi_pids(out['pids'])

    used_by_hcu = defaultdict(int)
    for proc in pids:
        for idx in proc['hcu_indices']:
            used_by_hcu[idx] += proc['vram_used_mib'] or 0

    indices = sorted(set(meminfo) | set(memavailable) | set(memuse) | set(util)
                     | set(temps) | set(products))
    gpus = []
    for idx in indices:
        info = meminfo.get(idx, {})
        total = info.get('total_mib')
        used = info.get('used_mib')
        free = memavailable.get(idx)
        if free is None and total is not None and used is not None:
            free = total - used
        if used is None and total is not None and free is not None:
            used = total - free
        if total is None and used is not None and free is not None:
            total = used + free
        if total is None and used_by_hcu[idx] and memuse.get(idx):
            total = int(round(used_by_hcu[idx] * 100 / memuse[idx]))

        percent = util.get(idx)
        temperature = temps.get(idx)
        series = (products.get(idx) or {}).get('series')
        gpus.append({
            'index': idx,
            'name': series or 'Hygon DCU',
            'utilization_gpu': f'{percent}%' if percent is not None else 'N/A',
            'memory_total_mb': str(total) if total is not None else 'N/A',
            'memory_used_mb': str(used) if used is not None else 'N/A',
            'memory_free_mb': str(free) if free is not None else 'N/A',
            'temperature_gpu': f'{temperature}°C' if temperature is not None else 'N/A',
            'backend': BACKEND_HYGON,
            'device_vendor': (products.get(idx) or {}).get('vendor'),
            'device_id': device_ids.get(idx),
            'driver_version': parse_hy_smi_driver_version(out['driver']),
            'numa_node': numa.get(idx),
            'hcu_use_percent': f'{percent}%' if percent is not None else 'N/A',
            'memory_use_percent': f'{memuse[idx]}%' if idx in memuse else 'N/A',
            'processes': [p for p in pids if idx in p['hcu_indices']],
        })

    return {
        'backend': BACKEND_HYGON,
        'gpu_count': len(gpus),
        'gpus': gpus,
        'driver_version': parse_hy_smi_driver_version(out['driver']),
        'topology': parse_hy_smi_topo(out['topo']),
    }


# ---------------------------------------------------------------------------
# NVIDIA / Ascend status collection (same schema as the original API)
# ---------------------------------------------------------------------------
_NVIDIA_QUERY = ('index,name,utilization.gpu,memory.total,memory.used,memory.free,'
                 'temperature.gpu')


def parse_nvidia_smi_output(stdout):
    visible = parse_visible_devices(BACKEND_NVIDIA)
    gpus = []
    for line in (stdout or '').strip().split('\n'):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 7:
            continue
        idx = _to_int(parts[0])
        if idx is None or (visible is not None and idx not in visible):
            continue
        gpus.append({
            'index': idx,
            'name': parts[1],
            'utilization_gpu': f'{parts[2]}%',
            'memory_total_mb': parts[3],
            'memory_used_mb': parts[4],
            'memory_free_mb': parts[5],
            'temperature_gpu': f'{parts[6]}°C',
        })
    return gpus


def collect_nvidia_status(timeout=_SMI_TIMEOUT):
    command = ['nvidia-smi', f'--query-gpu={_NVIDIA_QUERY}',
               '--format=csv,noheader,nounits']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                errors='ignore')
    except FileNotFoundError:
        return {'backend': BACKEND_NVIDIA, 'gpu_count': 0, 'gpus': [],
                'error': 'nvidia-smi not found (no NVIDIA GPU?)'}
    except subprocess.TimeoutExpired:
        return {'backend': BACKEND_NVIDIA, 'gpu_count': 0, 'gpus': [],
                'error': 'nvidia-smi timed out'}
    if result.returncode != 0:
        return {'backend': BACKEND_NVIDIA, 'gpu_count': 0, 'gpus': [],
                'error': result.stderr.strip() or 'nvidia-smi failed'}
    gpus = parse_nvidia_smi_output(result.stdout)
    return {'backend': BACKEND_NVIDIA, 'gpu_count': len(gpus), 'gpus': gpus}


def collect_ascend_status(timeout=_SMI_TIMEOUT):
    try:
        result = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True,
                                timeout=timeout, errors='ignore')
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {'backend': BACKEND_ASCEND, 'gpu_count': 0, 'gpus': [],
                'error': 'npu-smi unavailable'}
    if result.returncode != 0:
        return {'backend': BACKEND_ASCEND, 'gpu_count': 0, 'gpus': [],
                'error': result.stderr.strip() or 'npu-smi failed'}

    gpus = []
    for item in parse_npu_smi_info(result.stdout):
        gpus.append({
            'index': item['index'],
            'name': 'Ascend NPU',
            'utilization_gpu': 'N/A',
            'memory_total_mb': item['hbm_total_mib'],
            'memory_used_mb': item['hbm_used_mib'],
            'memory_free_mb': item['hbm_free_mib'],
            'temperature_gpu': 'N/A',
        })
    return {'backend': BACKEND_ASCEND, 'gpu_count': len(gpus), 'gpus': gpus}


def get_accelerator_status(backend=None, timeout=_SMI_TIMEOUT):
    backend = backend or detect_backend()
    if backend == BACKEND_NVIDIA:
        return collect_nvidia_status(timeout)
    if backend == BACKEND_HYGON:
        return collect_hygon_status(timeout)
    if backend == BACKEND_ASCEND:
        return collect_ascend_status(timeout)
    return {'backend': BACKEND_CPU, 'gpu_count': 0, 'gpus': [],
            'error': 'no supported accelerator SMI tool found (nvidia-smi/hy-smi/npu-smi)'}


# ---------------------------------------------------------------------------
# idle-device selection shared by launcher and Infinity
# ---------------------------------------------------------------------------
def get_idle_accelerators(backend=None, timeout=_SMI_TIMEOUT, with_memory=False):
    """Return device ids sorted by free memory, optionally as (id, free_mib)."""
    backend = backend or detect_backend()
    items = []
    visible = None

    if backend == BACKEND_NVIDIA:
        command = ['nvidia-smi', '--query-gpu=index,memory.free',
                   '--format=csv,noheader,nounits']
        output = _run_smi(command, timeout)
        for line in output.strip().split('\n'):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                idx, free = _to_int(parts[0]), _to_int(parts[1])
                if idx is not None and free is not None:
                    items.append((idx, free))
        visible = parse_visible_devices(BACKEND_NVIDIA)

    elif backend == BACKEND_ASCEND:
        output = _run_smi(['npu-smi', 'info'], timeout)
        mapping = _ascend_physical_to_logical()
        for item in parse_npu_smi_info(output):
            items.append((mapping.get(item['index'], item['index']), item['hbm_free_mib']))
        visible = parse_visible_devices(BACKEND_ASCEND)
        if visible:
            visible = {mapping.get(x, x) for x in visible}

    elif backend == BACKEND_HYGON:
        free_map = parse_hy_smi_memavailable(_run_smi(['hy-smi', '--showmemavailable'], timeout))
        if not free_map:
            for idx, info in parse_hy_smi_meminfo(
                    _run_smi(['hy-smi', '--showmeminfo', 'vram'], timeout)).items():
                if info.get('total_mib') is not None and info.get('used_mib') is not None:
                    free_map[idx] = info['total_mib'] - info['used_mib']
        items = list(free_map.items())
        visible = parse_visible_devices(BACKEND_HYGON)
    else:
        visible = None

    # Keep the highest free-memory value if a physical->logical mapping collapsed ids.
    dedup = {}
    for idx, free in items:
        dedup[idx] = max(dedup.get(idx, -1), free)
    items = list(dedup.items())
    items.sort(key=lambda x: x[1], reverse=True)

    if visible:
        items = [item for item in items if item[0] in visible]

    return items if with_memory else [idx for idx, _ in items]

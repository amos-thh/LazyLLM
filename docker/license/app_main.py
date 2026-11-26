# -*- coding: utf-8 -*-
"""Runtime payload for _launcher.boot().

Environment is baked into the Docker image; this payload only runs the
license watchdog and the hidden service bootstrap. It is embedded into
_launcher.so at build time (XOR -> app_payload.h) and never ships as
plaintext.  ASCII-only: stored inside the C extension.  Identifiers are
kept deliberately terse so in-process traces reveal nothing meaningful.
"""
import os
import threading
import time


def _probe():
    try:
        from lazyllm.common.device import detect_backend, get_accelerator_status, get_visible_env
        backend = detect_backend()
        if backend == 'cpu':
            print('WARN: no accelerator backend detected in container', flush=True)
            return
        env_name = get_visible_env(backend)
        vis = (os.getenv(env_name) or '').strip() if env_name else ''
        print('%s = %s' % (env_name or 'VISIBLE_DEVICES', vis or '(auto pick idlest)'), flush=True)
        status = get_accelerator_status(backend=backend)
        for dev in status.get('gpus', []):
            total = dev.get('memory_total_mb', 'N/A')
            free = dev.get('memory_free_mb', 'N/A')
            util = dev.get('utilization_gpu', 'N/A')
            name = dev.get('name', backend.upper())
            print('  * %s %s: free %s / %s MiB, util %s' % (
                name, dev.get('index', '?'), free, total, util), flush=True)
        if status.get('error'):
            print('accelerator preflight warning:', status['error'], flush=True)
    except Exception as exc:
        print('accelerator preflight skipped:', repr(exc), flush=True)


def _w():
    check_interval = 30
    try:
        import _launcher
        check_interval = int(getattr(_launcher, 'CHECK_INTERVAL_SECONDS', 30))
    except Exception:
        pass
    while True:
        time.sleep(check_interval)
        try:
            import _launcher
            _launcher.check()
        except Exception:
            pass


def _svc():
    # burned-in bootstrap; source exists only inside _launcher.so
    import lazyllm
    from lazyllm.tools.infer_service.serve import InferServer
    from lazyllm.tools.train_service.serve import TrainServer

    infer = lazyllm.ServerModule(
        InferServer(), port='31340',
        launcher=lazyllm.launcher.EmptyLauncher(sync=False, ngpus=2))
    train = lazyllm.ServerModule(
        TrainServer(), port='31341',
        launcher=lazyllm.launcher.EmptyLauncher(sync=False, ngpus=2))
    infer.start()()
    train.start()()
    print('llm-service ready: AMS=0.0.0.0:31340  FT=0.0.0.0:31341', flush=True)
    infer.wait()
    train.wait()


def _go():
    import _launcher
    print('[license] expiry=%s interval=%ds tolerance=%ds' % (
        time.strftime('%Y-%m-%d %H:%M:%S',
                      time.localtime(int(_launcher.EXPIRY_TIMESTAMP))),
        _launcher.CHECK_INTERVAL_SECONDS, _launcher.CHECK_TOLERANCE_SECONDS),
        flush=True)
    _probe()
    threading.Thread(target=_w, daemon=True).start()
    _svc()


if __name__ == '__main__':
    _go()
# Formal reference preflight — BLOCKED (no training)

2026-11-20 22:33–22:35 Asia/Shanghai. Target native Ubuntu cui-System-Product-Name only.

Both4090s are visible, idle0%, P8,28/26°C,~21/23W,450W unchanged. Only desktop GPU processes. Current-boot kernel since21:34 has no new NVRM/Xid/fallen/AER; historical incidents were not used as a reason to block this authorized attempt. RAM available~50GiB,swap494MiB/8GiB,data disk~1.1T free.

Exact dependency blocker (CPU import only): lusnar has mmsegmentation1.2.2,mmengine0.10.7,mmcv-lite2.1.0,torch2.7.1+cu128; full mmcv distribution absent. `from mmseg.utils import register_all_modules` fails through mask_classification -> mmcv.ops -> ext_loader with `ModuleNotFoundError: No module named 'mmcv._ext'`. See cpu_stock_import_check.log. This blocks stock train entry before any real train iteration. No training process launched; no launcher/child PIDs, no iteration/loss. No GPU CUDA/model test was run.

Per explicit instructions, did NOT install/upgrade environment, add an ops stub/monkeypatch, edit source, switch to portable trainer, or try alternate entry to route around missing extension. No auto-restart, no single-GPU fallback. No contest files touched.

Local pretrain exists and SHA256 recorded; actual checkpoint loading has NOT been validated. Planned reference declaration is NOT an executable completed mmseg config, and must not be passed to training. It records intended choices and unfinished CPU checks without claiming strict official89.96 reproduction.

Smallest next step: parent obtains authorization to provide a stock-compatible compiled MMCV environment (must match torch/CUDA; no blind package changes), or an already-installed known-compatible stock environment. After that, finish label/data/pretrain CPU checks and declarative config, refresh current kernel and GPU preflight, then one authorized DDP launch. No source changes are necessary merely to mask this dependency error; masking it is disallowed.

AGENTS.md was absent. `git ls-files` under cheerhin failed with dubious ownership; no safe.directory/global Git setting changed. Training not attempted as root.

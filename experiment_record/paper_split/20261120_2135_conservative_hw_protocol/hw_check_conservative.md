# 保守硬件检查（只读，无压测）— NO-GO

记录时间：2026-11-20，时区 Asia/Shanghai（CST, UTC+8）。
机器：cui-System-Product-Name，machineId 725ac815-e329-431c-bae6-9d9997802b3b。
采集账号：cheerhin（sudo -n 只读 journal/lspci/dmesg）；未改家目录权限、环境、驱动、功率或系统设置。
本次未启动训练、GPU 推理、CUDA 测试或压测，未改比赛产物。

## 结论

**硬件门控：NO-GO。禁止开训，禁止自动单卡回退，禁止故障带载诊断。**

理由不是“现在空闲不正常”，而是：持久化日志已确认 GPU1（PCI 0000:41:00.0）在 Ubuntu 迁移后仍有两次 Xid 79 掉卡，且两次都伴随 Xid 154（Node Reboot Required），GPU0 也被标了同样的 recovery action；同时没有线下硬件检查/修复确认。空闲温度/功耗正常，以及当前启动以来没有新的 kernel Xid，都**不能**清除这段历史，也不能证明可以安全双卡长训。不对旧故障猜测原因。

要改为考虑放行，至少还缺：现场/线下硬件检查与修复确认（含是否已处理 41:00.0 的重复掉卡），以及检查结论书面记录。即使以后再出现“看起来很闲”，单独这一条也不够。

## 当前空闲快照（只读，无 CUDA）

采集约 2026-11-20 21:35:16 与 21:37 及 21:45 复查，驱动 595.99.02，内核 7.0.0-43-generic，Ubuntu 26.04.1 LTS。当前启动始于 2026-11-19 16:30:07 Asia/Shanghai，uptime 约 1 day 5:05。

| GPU | UUID | PCI | 显存 | 温度 | 功耗 / 上限 | util | pstate |
|---|---|---|---:|---:|---|---:|---|
| 0 | GPU-5e494b23-dd55-b013-f404-cac95a825604 | 00000000:01:00.0 | 1236–1238 / 49140 MiB | 28°C | 21.43–21.63 W / 450.00 W | 0% | P8 |
| 1 | GPU-14da88af-ffad-d96b-c33b-0172ccebbcf6 | 00000000:41:00.0 | 18 / 49140 MiB | 26–27°C | 22.10–22.90 W / 450.00 W | 0% | P8 |

nvidia-smi compute apps：仅 GPU0 桌面进程（xdg-desktop-portal-gnome、x-terminal-emulator、nautilus，各约 9–10 MiB）。无训练/推理计算进程。另有 cui 的 CPU 进程 `python download_occufly.py --scene 1`（约 1.3% CPU），不在 GPU compute apps 中。

内存：61 GiB，已用约 11 GiB，available 约 50 GiB。交换：/swap.img 8.0 GiB，已用约 494–495 MiB。根盘 /dev/sdb3 ext4 15T HDD，已用 103G，可用约 14T（1%）。数据盘 /mnt/data 为 /dev/nvme0n1p3 ntfs3 1.8T，已用 771G，可用 1.1T（43%）。

只读 lspci（sudo）：两张卡均为 NVIDIA AD102 RTX 4090。采集时两卡 LnkCap 均为 16GT/s x16，LnkSta 均为 Speed 2.5GT/s（downgraded）、Width x16；当前 DevSta/UESta/CESta 未见置位。这是闲时链路观察，不作为掉卡原因推断。

## 日志覆盖范围与缺失

`journalctl --list-boots` 持久化启动共 10 个，全部内核均为 7.0.0-43-generic。最早一条 journal：2026-11-13 21:33:58.264 Asia/Shanghai。Journal 占用约 208M。无更早的 persistent journal，也没有 kern.log/syslog 的 .gz 轮转包（仅有 kern.log、kern.log.1、syslog、syslog.1 及若干 dmesg.*）。

| IDX | BOOT ID | FIRST（Asia/Shanghai） | LAST | 时长 | 与上一启动间隔 | 该启动内 kernel 条数 | 真实 GPU Xid/fallen |
|---:|---|---|---|---:|---:|---:|---|
| -9 | 5aacc000591143f6b117b9c004fcf6b4 | 2026-11-13 21:33:58 | 2026-11-14 13:42:15 | 968.3 min | （日志起点） | 2355 | 无 |
| -8 | 3e7e8cc6bd874fcfa7f23cf948c5a5e0 | 2026-11-14 13:43:12 | 2026-11-14 16:00:07 | 136.9 min | 0.9 min | 2327 | 无 |
| -7 | 12a7e4afc7434c67ba39db7abc7a35ac | 2026-11-14 16:08:55 | 2026-11-14 16:22:33 | 13.6 min | 8.8 min | 2242 | 无 |
| -6 | 11106bbe260848bf8ca76dc22bf6459e | 2026-11-14 16:24:45 | 2026-11-15 13:32:37 | 1267.9 min | 2.2 min | 9669 | **有（见下）** |
| -5 | 83e8469488e446a896fd60a31f5f7b35 | 2026-11-15 13:45:02 | 2026-11-16 09:47:20 | 1202.3 min | 12.4 min | 8356 | **有（见下）** |
| -4 | a942eab53f9e463296c3325bc14bbe6f | 2026-11-16 10:04:39 | 2026-11-16 14:34:48 | 270.1 min | 17.3 min | 2261 | 无 |
| -3 | 8c942070bff840348eb346bc2b503c80 | 2026-11-16 15:01:29 | 2026-11-16 15:03:58 | 2.5 min | 26.7 min | 2233 | 无 |
| -2 | 4066eba19be64918a0757aa8bb2d2ce9 | 2026-11-16 15:14:39 | 2026-11-17 14:10:32 | 1375.9 min | 10.7 min | 2409 | 无 |
| -1 | 51c98b48366146b3ac47d348bf295f7a | 2026-11-17 14:21:34 | 2026-11-19 12:43:28 | 2781.9 min | 11.0 min | 2414 | 无 |
| 0 | c660b14455a84d16a79966f90f8dbf0a | 2026-11-19 16:30:09 | 采集时仍在进行 | — | **226.7 min** | 10426 | **当前启动 kernel 无 Xid/fallen** |

缺失/缺口：

1. 2026-11-13 00:00:00 至 2026-11-13 21:33:58 Asia/Shanghai：无持久化 journal（若只需“自 11 月 13 日 0 点起”，这段是空白）。
2. 最大启动间隔：2026-11-19 12:43:28 至 16:30:09（226.7 分钟）。此间隙内无 journal。
3. 其余重启间隔约 0.9–26.7 分钟。存在两次很短的启动（-7 约 13.6 分钟，-3 约 2.5 分钟）；其中未检出 Xid/fallen，这里只记录时长，不推断原因。
4. 方法学：仅用 `journalctl -k --since '2026-11-13'` 第一次漏掉了历史 Xid（几乎只看到当前启动的 NVRM 加载与 pcieport PME）。完整结论来自 `--list-boots` 逐启动检索、全设施 journal、以及 /var/log/kern.log* 与 syslog*。以后不得只用当前启动的 `dmesg`/`journalctl -k` 宣称“无历史故障”。
5. 无日志 ≠ 安全；当前启动无 Xid ≠ 历史已修复。

未发现 PCIe AER / `PCIe Bus Error` / DPC 报错行。首次宽检索中的 pcieport 命中均为 2026-11-19 16:30:09 当前启动时的 `PME: Signaling with IRQ …`，不是 AER 错误。

## 已确认的 GPU 事件（原文级）

两起独立事件，源一致（journal 全设施 + kern.log / kern.log.1）。时间均为 Asia/Shanghai。

### 事件 A — 2026-11-14 23:30:17，启动 -6，GPU1

- `NVRM: Xid (PCI:0000:41:00): 79, GPU has fallen off the bus.`
- `NVRM: GPU 0000:41:00.0: GPU has fallen off the bus.`
- `NVRM: Xid (PCI:0000:41:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)`
- `NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)`

同启动末尾还有 userspace：2026-11-15 13:32:12 与 13:32:15，`nvidia-settings.desktop`：`ERROR: The GPU has fallen off the bus or has otherwise become inaccessible`。该启动最后 journal 为 13:32:37，随后间隔 12.4 分钟进入启动 -5。

### 事件 B — 2026-11-15 19:20:38，启动 -5，GPU1

- `NVRM: Xid (PCI:0000:41:00): 79, GPU has fallen off the bus.`
- `NVRM: GPU 0000:41:00.0: GPU has fallen off the bus.`
- `NVRM: Xid (PCI:0000:41:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)`
- `NVRM: Xid (PCI:0000:01:00): 154, GPU recovery action changed from 0x0 (None) to 0x2 (Node Reboot Required)`

在已保留的 11 月 13 日 21:33 之后日志中，未再发现其他 Xid 79 / fallen-off 事件。启动 0 的 kernel 无此类记录。启动 0 全设施检索中出现的匹配，是本次审计自己的 `sudo grep` 命令行（以及无关的 userspace 字符串），不是新的 GPU 事件。

原始摘录见同目录 `raw/`。

## 明确不做的事

不压测、不 burn、不改功率上限、不改驱动、不做加载式内存测试、不设 PYTORCH_CUDA_ALLOC_CONF、不在掉卡后自动改单卡续训。

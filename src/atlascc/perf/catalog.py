"""The metric catalog: every utilization, unit and memory metric, defined once as data.

Each entry is a dict:

    name     metric name
    family   compute | mxu | vpu | xlu | dma | vmem | mreg | lsu | core | intensity
    scope    what it describes (system, device, mxu0, mxu1, mxu, vpu, dma, vmem ...)
    unit     ratio | cycles | B | B/cycle | B/s | FLOP/cycle | FLOP/s | s | count | MAC/B | FLOP/B ...
    formula  human-readable definition, in the symbols of docs/perf/METHODOLOGY.md
    inputs   symbols the value needs; when one is unavailable the metric is reported `unavailable`
             with the missing symbol, never estimated
    fn       callable(ctx) -> value, using ctx[symbol]
    describe one sentence
    none     (optional) why the metric is unavailable when fn returns None
    scopes   (optional) the window scopes the metric is defined for (metrics.SCOPES); unavailable in the others
    bounded  (optional, default True for unit `ratio`) a value above 1 is impossible: it marks the run
             `inconsistent` (work and window do not belong together)

The window a metric divides by is read from its inputs (`window_of`): `C` (the host rdcycle span around
`merlin_deployment_run()`), `C_a` (the Atlas-active window, `pmu.core.run_cycles`) or `C_k` (one kernel's window).

Symbols (see `metrics.context`):

    C            window cycles (measured)                  f      core clock (Hz, platform)
    C_a          Atlas-active cycles, pmu.core.run_cycles  C_k    kernel window, pmu.core.run_cycles of a single call
    W            model MACs of the window (FX count)       W_pad  MACs padded to the MXU tile (FX count)
    W_issued     MACs issued on the MXUs (census)          W_host model MACs executed on the host CPU (census)
    W.mxu{i}     useful MACs executed on MXU i (census)    W_issued.mxu{i}  issued MACs on MXU i (census)
    W_device     model MACs placed on the MXUs (census)    W_pad_device     W_device padded to the tile (census)
    P            both-MXU peak MAC/cycle                   P_each one-MXU peak MAC/cycle
    V_1, V_2, V_r  VPU element ops of the graph: one-slot, binary, reductions (FX count, wherever they run)
    V_device.{1,2,r}  model element ops the device executed (census placement; 0 when the device issued no VPU command)
    V_issued.{1,2,r}  element ops the VPU issued (compiled program, compiled.py)
    V_host       model element ops the host ran (V_1 + V_2 + V_r - V_device)
    P_vpu, P_vpu2, P_vpu_red  VPU peaks for those three classes
    Q.ideal, Q.unfused, Q.vmem   traffic models (bytes)    B_raw, B_read, B_write, B_sus, B_vmem  roofs
    Q.issued     DMA bytes the compiled program moves (compiled.py)
    Q.device     DMA traffic the placement implies         Q.device_padded  the same with operands padded to the tile
    T_lsu        LSU issue-to-issue cycles per command
    T_xlu        cycles of one transpose                   N_inflight  DMA in-flight limit (beats); beat  DMA beat bytes
    link.ratio, link.msg, link.hdr  core cycles per link cycle; link cycles of a 32 B data message and of a header
    launches     tile launches of the window (census)      N_banks.vmem  VMEM banks
    resident     no DMA command, no DMA beat and no IMEM load in the window (PMU)
    inputs_resident  no DMA read in the window (PMU); writes allowed
    pmu.<name>   any PMU counter of the window
"""


def _ratio(a, b):
    return a / b if b else None


def vpu_cycles(c, prefix='V_', sep=''):
    """Peak-equivalent VPU cycles of element ops: one-slot at P_vpu, binary at P_vpu2, reductions at P_vpu_red."""
    return (c[f'{prefix}{sep}1'] / c['P_vpu'] + c[f'{prefix}{sep}2'] / c['P_vpu2']
            + c[f'{prefix}{sep}r'] / c['P_vpu_red'])


def _device_vpu(c):
    return vpu_cycles(c, 'V_device', '.')


def _issued_vpu(c):
    return vpu_cycles(c, 'V_issued', '.')


def _dma_bytes(c):
    return c['pmu.dma.read.bytes_completed'] + c['pmu.dma.write.bytes_completed']


def _link(c, direction):
    """Core cycles the serial link needs in one physical direction for the window's Atlas DMA transactions: a read
    costs a header-only request outbound and a 32 B data message inbound, a write the reverse (TLChannelCompactor,
    Serdes). in = ratio x (msg x n_read + hdr x n_write); out = ratio x (msg x n_write + hdr x n_read)."""
    n_r, n_w = c['pmu.dma.read.transactions_completed'], c['pmu.dma.write.transactions_completed']
    first, second = (n_r, n_w) if direction == 'in' else (n_w, n_r)
    return c['link.ratio'] * (c['link.msg'] * first + c['link.hdr'] * second)


def _one_mxu(c):
    """(W.mxuN, mxuN) of the one MXU the window used, or None when both or neither did."""
    used = [u for u in ('mxu0', 'mxu1') if c[f'W_issued.{u}']]
    return (c[f'W.{used[0]}'], used[0]) if len(used) == 1 else None


def _one_mxu_kernel(c, resident):
    found = _one_mxu(c)
    if found is None or bool(c['resident']) != resident:
        return None
    return _ratio(found[0], c['P_each'] * c['C_k'])


VPU_PEAKS = ['P_vpu', 'P_vpu2', 'P_vpu_red']
V_GRAPH = ['V_1', 'V_2', 'V_r']
V_DEVICE = ['V_device.1', 'V_device.2', 'V_device.r']
V_ISSUED = ['V_issued.1', 'V_issued.2', 'V_issued.r']
DMA_BYTES = ['pmu.dma.read.bytes_completed', 'pmu.dma.write.bytes_completed']
DMA_TRANSACTIONS = ['pmu.dma.read.transactions_completed', 'pmu.dma.write.transactions_completed']
LINK = ['link.ratio', 'link.msg', 'link.hdr']
ONE_MXU = ['W.mxu0', 'W.mxu1', 'W_issued.mxu0', 'W_issued.mxu1', 'P_each']


def _family_mxu():
    out = []
    for i in ('0', '1'):
        u = f'mxu{i}'
        out += [
            dict(name=f'{u}.useful_utilization', family='mxu', scope=u, unit='ratio',
                 formula=f'W.{u} / (P_each * C)', inputs=[f'W.{u}', 'P_each', 'C'],
                 fn=lambda c, u=u: _ratio(c[f'W.{u}'], c['P_each'] * c['C']),
                 describe=f'Useful (model) MACs executed on {u} over its own peak and the window'),
            dict(name=f'{u}.issued_utilization', family='mxu', scope=u, unit='ratio',
                 formula=f'W_issued.{u} / (P_each * C)', inputs=[f'W_issued.{u}', 'P_each', 'C'],
                 fn=lambda c, u=u: _ratio(c[f'W_issued.{u}'], c['P_each'] * c['C']),
                 describe=f'Issued MACs (tile-padded) on {u} over its own peak and the window'),
            dict(name=f'{u}.padding_efficiency', family='mxu', scope=u, unit='ratio',
                 formula=f'W.{u} / W_issued.{u}', inputs=[f'W.{u}', f'W_issued.{u}'],
                 fn=lambda c, u=u: _ratio(c[f'W.{u}'], c[f'W_issued.{u}']),
                 describe='Fraction of issued MACs that are model MACs'),
            dict(name=f'{u}.compute_busy', family='mxu', scope=u, unit='ratio',
                 formula=f'pmu.{u}.compute_cycles / C', inputs=[f'pmu.{u}.compute_cycles', 'C'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.compute_cycles'], c['C']),
                 describe=f'Fraction of the window {u} computes (RTL computeBusy: matmul in flight, fill and drain included)'),
            dict(name=f'{u}.compute_busy_active', family='mxu', scope=u, unit='ratio',
                 formula=f'pmu.{u}.compute_cycles / C_a', inputs=[f'pmu.{u}.compute_cycles', 'C_a'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.compute_cycles'], c['C_a']),
                 describe=f'Fraction of the Atlas-active window {u} computes'),
            dict(name=f'{u}.data_busy', family='mxu', scope=u, unit='ratio',
                 formula=f'pmu.{u}.data_cycles / C', inputs=[f'pmu.{u}.data_cycles', 'C'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.data_cycles'], c['C']),
                 describe=f'Fraction of the window {u} pushes weights or accumulators or pops results (RTL dataBusy)'),
            dict(name=f'{u}.push_pop_pressure', family='mxu', scope=u, unit='ratio', bounded=False,
                 formula=f'pmu.{u}.data_cycles / pmu.{u}.compute_cycles',
                 inputs=[f'pmu.{u}.data_cycles', f'pmu.{u}.compute_cycles'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.data_cycles'], c[f'pmu.{u}.compute_cycles']),
                 none=f'{u} never computed in the window',
                 describe='Push and pop cycles per compute cycle. At 1 or more the data path (a 32-cycle push of fresh '
                          'weights per matmul), not the array, paces the MXU; double-buffered weight slots exist to '
                          'hide it'),
            dict(name=f'{u}.issued_per_busy', family='mxu', scope=u, unit='ratio',
                 formula=f'W_issued.{u} / (P_each * pmu.{u}.compute_cycles)',
                 inputs=[f'W_issued.{u}', 'P_each', f'pmu.{u}.compute_cycles'],
                 fn=lambda c, u=u: _ratio(c[f'W_issued.{u}'], c['P_each'] * c[f'pmu.{u}.compute_cycles']),
                 none=f'{u} never computed in the window',
                 describe=f'{u}.issued_utilization / {u}.compute_busy: issued MACs per busy cycle over peak; 1 means no '
                          'fill or drain loss (formerly busy_efficiency)'),
            dict(name=f'{u}.useful_per_busy', family='mxu', scope=u, unit='ratio',
                 formula=f'W.{u} / (P_each * pmu.{u}.compute_cycles)',
                 inputs=[f'W.{u}', 'P_each', f'pmu.{u}.compute_cycles'],
                 fn=lambda c, u=u: _ratio(c[f'W.{u}'], c['P_each'] * c[f'pmu.{u}.compute_cycles']),
                 none=f'{u} never computed in the window',
                 describe=f'{u}.useful_utilization / {u}.compute_busy: useful MACs per busy cycle over peak; padding '
                          'and fill or drain both lower it (formerly efficiency_while_busy)'),
            dict(name=f'{u}.commands', family='mxu', scope=u, unit='count', formula=f'pmu.{u}.commands',
                 inputs=[f'pmu.{u}.commands'], fn=lambda c, u=u: c[f'pmu.{u}.commands'],
                 describe=f'Commands the scalar core issued to {u} (push, matmul and pop); issued, not executed: the '
                          'sequencer drops a command that breaks its contract silently'),
            dict(name=f'{u}.issued_macs_per_command', family='mxu', scope=u, unit='MAC',
                 formula=f'W_issued.{u} / pmu.{u}.commands', inputs=[f'W_issued.{u}', f'pmu.{u}.commands'],
                 fn=lambda c, u=u: _ratio(c[f'W_issued.{u}'], c[f'pmu.{u}.commands']),
                 describe='Issued MACs per MXU command'),
        ]
    out += [
        dict(name='mxu.useful_utilization', family='mxu', scope='mxu', unit='ratio',
             formula='(W - W_host) / (P * C)', inputs=['W', 'W_host', 'P', 'C'],
             fn=lambda c: _ratio(c['W'] - c['W_host'], c['P'] * c['C']),
             describe='Model MACs executed on the MXUs over the both-MXU peak (MFU without host-executed MACs)'),
        dict(name='mxu.useful_per_busy', family='mxu', scope='mxu', unit='ratio',
             formula='(W - W_host) / (P_each * (pmu.mxu0.compute_cycles + pmu.mxu1.compute_cycles))',
             inputs=['W', 'W_host', 'P_each', 'pmu.mxu0.compute_cycles', 'pmu.mxu1.compute_cycles'],
             fn=lambda c: _ratio(c['W'] - c['W_host'], c['P_each'] * (c['pmu.mxu0.compute_cycles'] + c['pmu.mxu1.compute_cycles'])),
             none='no MXU computed in the window',
             describe='mxu.useful_utilization / mxu.compute_busy: model MACs on the MXUs per MXU busy cycle over one '
                      'MXU\'s peak (formerly mxu.efficiency_while_busy)'),
        dict(name='mxu.issued_per_busy', family='mxu', scope='mxu', unit='ratio',
             formula='W_issued / (P_each * (pmu.mxu0.compute_cycles + pmu.mxu1.compute_cycles))',
             inputs=['W_issued', 'P_each', 'pmu.mxu0.compute_cycles', 'pmu.mxu1.compute_cycles'],
             fn=lambda c: _ratio(c['W_issued'], c['P_each'] * (c['pmu.mxu0.compute_cycles'] + c['pmu.mxu1.compute_cycles'])),
             none='no MXU computed in the window',
             describe='hfu / mxu.compute_busy: issued MACs per MXU busy cycle over one MXU\'s peak'),
        dict(name='mxu.compute_busy', family='mxu', scope='mxu', unit='ratio',
             formula='(pmu.mxu0.compute_cycles + pmu.mxu1.compute_cycles) / (2 * C)',
             inputs=['pmu.mxu0.compute_cycles', 'pmu.mxu1.compute_cycles', 'C'],
             fn=lambda c: _ratio(c['pmu.mxu0.compute_cycles'] + c['pmu.mxu1.compute_cycles'], 2 * c['C']),
             describe='Mean compute-busy fraction of the two MXUs'),
        dict(name='mxu.data_busy', family='mxu', scope='mxu', unit='ratio',
             formula='(pmu.mxu0.data_cycles + pmu.mxu1.data_cycles) / (2 * C)',
             inputs=['pmu.mxu0.data_cycles', 'pmu.mxu1.data_cycles', 'C'],
             fn=lambda c: _ratio(c['pmu.mxu0.data_cycles'] + c['pmu.mxu1.data_cycles'], 2 * c['C']),
             describe='Mean data-path-busy fraction of the two MXUs'),
        dict(name='mxu.issued_balance', family='mxu', scope='mxu', unit='ratio',
             formula='W_issued.mxu0 / (W_issued.mxu0 + W_issued.mxu1)', inputs=['W_issued.mxu0', 'W_issued.mxu1'],
             fn=lambda c: _ratio(c['W_issued.mxu0'], c['W_issued.mxu0'] + c['W_issued.mxu1']),
             describe='Share of issued MACs placed on MXU0 (0.5 = balanced). Replaces mxu.compute_balance, which '
                      'compared busy cycles and so the drain of each array (MXU0 94, MXU1 34 cycles per matmul)'),
    ]
    return out


def _family_compute():
    return [
        dict(name='mfu', family='compute', scope='system', unit='ratio', formula='W / (P * C)',
             inputs=['W', 'P', 'C'], fn=lambda c: _ratio(c['W'], c['P'] * c['C']),
             describe='Model FLOPs utilization: model MACs of the workload over the both-MXU peak and the end-to-end window'),
        dict(name='hfu', family='compute', scope='system', unit='ratio', formula='W_issued / (P * C)',
             inputs=['W_issued', 'P', 'C'], fn=lambda c: _ratio(c['W_issued'], c['P'] * c['C']),
             describe='Hardware FLOPs utilization: MACs actually issued (tile padding included) over peak and window'),
        dict(name='padding_waste', family='compute', scope='system', unit='ratio', formula='(W_issued - W + W_host) / (P * C)',
             inputs=['W_issued', 'W', 'W_host', 'P', 'C'],
             fn=lambda c: _ratio(c['W_issued'] - (c['W'] - c['W_host']), c['P'] * c['C']),
             describe='Share of peak spent on issued MACs that are not model MACs'),
        dict(name='atlas_active_mfu', family='compute', scope='device', unit='ratio', formula='W_device / (P * C_a)',
             inputs=['W_device', 'P', 'C_a'], fn=lambda c: _ratio(c['W_device'], c['P'] * c['C_a']),
             describe='Device MACs over the both-MXU peak and the Atlas-active window (pmu.core.run_cycles): what '
                      'the MXUs reached while Atlas ran, host time excluded'),
        dict(name='atlas_active_hfu', family='compute', scope='device', unit='ratio', formula='W_issued / (P * C_a)',
             inputs=['W_issued', 'P', 'C_a'], fn=lambda c: _ratio(c['W_issued'], c['P'] * c['C_a']),
             describe='Issued MACs over the both-MXU peak and the Atlas-active window'),
        dict(name='compute_utilization', family='compute', scope='kernel', unit='ratio', scopes=('kernel',),
             formula='W / (P * C_k), only when resident (no DMA command, beat or IMEM load in the window)',
             inputs=['W', 'P', 'C_k', 'resident'],
             fn=lambda c: _ratio(c['W'], c['P'] * c['C_k']) if c['resident'] else None,
             none='the window has DMA commands, DMA beats or IMEM loads: operands were not resident in VMEM (see '
                  'streamed_kernel_utilization)',
             describe='Data-resident compute utilization of one kernel window: operands preloaded in VMEM, checked '
                      'by the PMU (no DMA command, beat or IMEM load). Kernel scope only'),
        dict(name='compute_utilization.one_mxu', family='compute', scope='kernel', unit='ratio', scopes=('kernel',),
             formula='W.mxuN / (P_each * C_k), resident and exactly one MXU used', inputs=ONE_MXU + ['C_k', 'resident'],
             fn=lambda c: _one_mxu_kernel(c, True),
             none='needs a resident window that uses exactly one MXU',
             describe='compute_utilization of the one MXU the kernel uses, against that MXU\'s peak'),
        dict(name='streamed_kernel_utilization', family='compute', scope='kernel', unit='ratio', scopes=('kernel',),
             formula='W / (P * C_k), only when not resident', inputs=['W', 'P', 'C_k', 'resident'],
             fn=lambda c: _ratio(c['W'], c['P'] * c['C_k']) if not c['resident'] else None,
             none='the window has no DMA and no IMEM load: operands were resident (see compute_utilization)',
             describe='A kernel whose operands stream from DRAM inside its own window: its MACs over peak and its '
                      'window (C_k = pmu.core.run_cycles of its one device call), DMA included. Kernel scope only'),
        dict(name='streamed_kernel_utilization.one_mxu', family='compute', scope='kernel', unit='ratio', scopes=('kernel',),
             formula='W.mxuN / (P_each * C_k), not resident and exactly one MXU used', inputs=ONE_MXU + ['C_k', 'resident'],
             fn=lambda c: _one_mxu_kernel(c, False),
             none='needs a streamed window that uses exactly one MXU',
             describe='streamed_kernel_utilization of the one MXU the kernel uses, against that MXU\'s peak'),
        dict(name='achieved_flops_per_cycle', family='compute', scope='system', unit='FLOP/cycle', formula='2 * W / C',
             inputs=['W', 'C'], fn=lambda c: _ratio(2 * c['W'], c['C']), describe='Model FLOPs per cycle'),
        dict(name='achieved_flops_per_s', family='compute', scope='system', unit='FLOP/s', formula='2 * W * f / C',
             inputs=['W', 'C', 'f'], fn=lambda c: _ratio(2 * c['W'] * c['f'], c['C']), describe='Model FLOPs per second'),
        dict(name='runtime_s', family='compute', scope='system', unit='s', formula='C / f', inputs=['C', 'f'],
             fn=lambda c: _ratio(c['C'], c['f']), describe='Window length in seconds'),
        dict(name='host_mac_share', family='compute', scope='system', unit='ratio', formula='W_host / W',
             inputs=['W_host', 'W'], fn=lambda c: _ratio(c['W_host'], c['W']),
             describe='Share of model MACs executed on the host CPU instead of the MXUs'),
        dict(name='atlas_enabled', family='compute', scope='system', unit='ratio', formula='C_a / C = pmu.core.run_cycles / C',
             inputs=['C_a', 'C'], fn=lambda c: _ratio(c['C_a'], c['C']),
             describe='Fraction of the window Atlas execution is enabled (execRun); the rest is host-only time. Not '
                      'busy: see core.dma_fence_stall (formerly atlas_active_fraction)'),
        dict(name='attainable_utilization', family='compute', scope='system', unit='ratio',
             formula='W / (P * T_sol), T_sol = max(W_pad / P, T_vpu, T_lsu, Q.ideal / B_sus)',
             inputs=['W', 'P', 'T_sol'], fn=lambda c: _ratio(c['W'], c['P'] * c['T_sol']),
             describe='Highest utilization any schedule can reach given tile padding, VPU work, the LSU and the '
                      'sustained DRAM bandwidth with compulsory traffic (an upper bound)'),
        dict(name='estimated_schedule_utilization', family='compute', scope='system', unit='ratio',
             formula='W / (P * T_sol.vmem), T_sol.vmem = max(W_pad / P, T_vpu, T_lsu, Q.vmem / B_sus)',
             inputs=['W', 'P', 'T_sol.vmem'], fn=lambda c: _ratio(c['W'], c['P'] * c['T_sol.vmem']),
             describe='The same with the VMEM schedule estimate as traffic: what the modelled layer-fused schedule '
                      'would reach. Not a bound (a tiled schedule can beat Q.vmem); formerly the headline attainable'),
        dict(name='roofline_efficiency', family='compute', scope='system', unit='ratio',
             formula='mfu / attainable_utilization = T_sol / C', inputs=['W', 'P', 'C', 'T_sol'],
             fn=lambda c: _ratio(c['T_sol'], c['C']),
             describe='Fraction of the attainable utilization reached'),
    ]


def _family_vpu():
    return [
        dict(name='vpu.useful_utilization', family='vpu', scope='vpu', unit='ratio',
             formula='(V_device.1 / P_vpu + V_device.2 / P_vpu2 + V_device.r / P_vpu_red) / C',
             inputs=V_DEVICE + VPU_PEAKS + ['C'], fn=lambda c: _ratio(_device_vpu(c), c['C']),
             describe='Model element ops the device executed, at the VPU peak of their class, over the window. '
                      'Ops the host ran do not count (see vpu.host_op_share)'),
        dict(name='vpu.issued_utilization', family='vpu', scope='vpu', unit='ratio',
             formula='(V_issued.1 / P_vpu + V_issued.2 / P_vpu2 + V_issued.r / P_vpu_red) / C',
             inputs=V_ISSUED + VPU_PEAKS + ['C'], fn=lambda c: _ratio(_issued_vpu(c), c['C']),
             describe='Element ops the compiled program issued to the VPU (1024 per instruction, padding included), at '
                      'peak, over the window'),
        dict(name='vpu.model_ops_at_peak', family='vpu', scope='workload', unit='ratio',
             formula='(V_1 / P_vpu + V_2 / P_vpu2 + V_r / P_vpu_red) / C', inputs=V_GRAPH + VPU_PEAKS + ['C'],
             fn=lambda c: _ratio(vpu_cycles(c), c['C']),
             describe='Time all the graph\'s element ops would take on the VPU at peak, wherever they ran, over the '
                      'window (the VPU term of T_sol). Not device utilization'),
        dict(name='vpu.host_op_share', family='vpu', scope='workload', unit='ratio', formula='V_host / (V_1 + V_2 + V_r)',
             inputs=['V_host'] + V_GRAPH, fn=lambda c: _ratio(c['V_host'], c['V_1'] + c['V_2'] + c['V_r']),
             describe='Share of the graph\'s element ops the host ran instead of the VPU'),
        dict(name='vpu.active', family='vpu', scope='vpu', unit='ratio', formula='pmu.vpu.active_cycles / C',
             inputs=['pmu.vpu.active_cycles', 'C'], fn=lambda c: _ratio(c['pmu.vpu.active_cycles'], c['C']),
             describe='Fraction of the window the VPU is busy (either issue slot holds an op)'),
        dict(name='vpu.useful_per_busy', family='vpu', scope='vpu', unit='ratio',
             formula='(V_device.1 / P_vpu + V_device.2 / P_vpu2 + V_device.r / P_vpu_red) / pmu.vpu.active_cycles',
             inputs=V_DEVICE + VPU_PEAKS + ['pmu.vpu.active_cycles'],
             fn=lambda c: _ratio(_device_vpu(c), c['pmu.vpu.active_cycles']),
             none='the VPU was never busy in the window',
             describe='vpu.useful_utilization / vpu.active. vpu.active is the OR of the two slots, so a stream of '
                      'one-slot ops that never pairs reads at most 50 % (formerly vpu.efficiency_while_active)'),
        dict(name='vpu.issued_per_busy', family='vpu', scope='vpu', unit='ratio',
             formula='(V_issued.1 / P_vpu + V_issued.2 / P_vpu2 + V_issued.r / P_vpu_red) / pmu.vpu.active_cycles',
             inputs=V_ISSUED + VPU_PEAKS + ['pmu.vpu.active_cycles'],
             fn=lambda c: _ratio(_issued_vpu(c), c['pmu.vpu.active_cycles']),
             none='the VPU was never busy in the window',
             describe='vpu.issued_utilization / vpu.active (one-slot streams cap it at 50 %)'),
        dict(name='vpu.commands', family='vpu', scope='vpu', unit='count', formula='pmu.vpu.commands',
             inputs=['pmu.vpu.commands'], fn=lambda c: c['pmu.vpu.commands'], describe='VPU commands issued'),
        dict(name='vpu.ops_per_command', family='vpu', scope='vpu', unit='op',
             formula='(V_device.1 + V_device.2 + V_device.r) / pmu.vpu.commands', inputs=V_DEVICE + ['pmu.vpu.commands'],
             fn=lambda c: _ratio(c['V_device.1'] + c['V_device.2'] + c['V_device.r'], c['pmu.vpu.commands']),
             none='no VPU command in the window',
             describe='Device model element ops per VPU command (1024 per command at full tile occupancy)'),
        dict(name='xlu.active', family='xlu', scope='xlu', unit='ratio', formula='pmu.xlu.active_cycles / C',
             inputs=['pmu.xlu.active_cycles', 'C'], fn=lambda c: _ratio(c['pmu.xlu.active_cycles'], c['C']),
             describe='Fraction of the window the transpose unit is busy'),
        dict(name='xlu.utilization', family='xlu', scope='xlu', unit='ratio', formula='pmu.xlu.commands * T_xlu / C',
             inputs=['pmu.xlu.commands', 'T_xlu', 'C'], fn=lambda c: _ratio(c['pmu.xlu.commands'] * c['T_xlu'], c['C']),
             describe='Transposes issued at the XLU\'s rate (one per T_xlu cycles) over the window'),
        dict(name='xlu.commands', family='xlu', scope='xlu', unit='count', formula='pmu.xlu.commands',
             inputs=['pmu.xlu.commands'], fn=lambda c: c['pmu.xlu.commands'], describe='Transposes issued'),
        dict(name='xlu.rows_per_command', family='xlu', scope='xlu', unit='row', none='no transpose in the window',
             formula='pmu.xlu.mreg_write_rows / pmu.xlu.commands', inputs=['pmu.xlu.mreg_write_rows', 'pmu.xlu.commands'],
             fn=lambda c: _ratio(c['pmu.xlu.mreg_write_rows'], c['pmu.xlu.commands']),
             describe='MREG rows written per transpose'),
    ]


def _family_dma():
    out = [
        dict(name='dma.bytes', family='dma', scope='dma', unit='B', formula='pmu.dma.read.bytes_completed + '
             'pmu.dma.write.bytes_completed', inputs=DMA_BYTES, fn=_dma_bytes,
             describe='Measured Atlas DMA traffic of the window (Q_measured); host traffic on the same link is not '
                      'in it'),
        dict(name='dma.bandwidth', family='dma', scope='dma', unit='B/cycle', formula='dma.bytes / C',
             inputs=DMA_BYTES + ['C'], fn=lambda c: _ratio(_dma_bytes(c), c['C']),
             describe='Achieved Atlas DMA bandwidth over the whole window'),
        dict(name='dma.bandwidth_active', family='dma', scope='dma', unit='B/cycle', formula='dma.bytes / pmu.dma.active_cycles',
             inputs=DMA_BYTES + ['pmu.dma.active_cycles'], fn=lambda c: _ratio(_dma_bytes(c), c['pmu.dma.active_cycles']),
             describe='Achieved Atlas DMA bandwidth while at least one DMA command is live'),
        dict(name='dma.bandwidth_s', family='dma', scope='dma', unit='B/s', formula='dma.bytes * f / C',
             inputs=DMA_BYTES + ['C', 'f'], fn=lambda c: _ratio(_dma_bytes(c) * c['f'], c['C']),
             describe='Achieved Atlas DMA bandwidth in bytes per second'),
        dict(name='dma.bytes_per_command', family='dma', scope='dma', unit='B', formula='dma.bytes / pmu.dma.commands',
             inputs=DMA_BYTES + ['pmu.dma.commands'], fn=lambda c: _ratio(_dma_bytes(c), c['pmu.dma.commands']),
             describe='Mean DMA transfer size'),
        dict(name='dma.mean_inflight_beats', family='dma', scope='dma', unit='beat',
             formula='pmu.dma.response_wait_beat_cycles / pmu.dma.outstanding_cycles',
             inputs=['pmu.dma.response_wait_beat_cycles', 'pmu.dma.outstanding_cycles'],
             fn=lambda c: _ratio(c['pmu.dma.response_wait_beat_cycles'], c['pmu.dma.outstanding_cycles']),
             describe='Mean beats awaiting a response while any is outstanding. It counts requests queued in the '
                      'fabric too, so do not compare it with the 4 broadcast-hub trackers (RTL limit: N_inflight)'),
        dict(name='dma.bandwidth_outstanding', family='dma', scope='dma', unit='B/cycle',
             formula='dma.bytes / pmu.dma.outstanding_cycles', inputs=DMA_BYTES + ['pmu.dma.outstanding_cycles'],
             fn=lambda c: _ratio(_dma_bytes(c), c['pmu.dma.outstanding_cycles']),
             describe='Achieved Atlas DMA bandwidth while at least one beat is outstanding. Little\'s law gives the '
                      'same number from the PMU (an identity, checked by pmu.check_counters), so it is not a second '
                      'metric'),
        dict(name='dma.latency_bound_ceiling', family='dma', scope='dma', unit='B/cycle',
             formula='N_inflight * beat / mean latency, mean latency = (pmu.dma.read.latency_cycles_sum + '
                     'pmu.dma.write.latency_cycles_sum) / (pmu.dma.read.transactions_completed + '
                     'pmu.dma.write.transactions_completed)',
             inputs=['N_inflight', 'beat', 'pmu.dma.read.latency_cycles_sum', 'pmu.dma.write.latency_cycles_sum'] + DMA_TRANSACTIONS,
             fn=lambda c: _ratio(c['N_inflight'] * c['beat'] * sum(c[k] for k in DMA_TRANSACTIONS),
                                 c['pmu.dma.read.latency_cycles_sum'] + c['pmu.dma.write.latency_cycles_sum']),
             describe='The bandwidth the RTL in-flight limit allows at the measured mean latency (a latency-bound '
                      'ceiling; the broadcast hub and the link sit below it)'),
        dict(name='dma.request_backpressure_share', family='dma', scope='dma', unit='ratio',
             formula='pmu.dma.request_backpressure_cycles / pmu.dma.active_cycles',
             inputs=['pmu.dma.request_backpressure_cycles', 'pmu.dma.active_cycles'],
             fn=lambda c: _ratio(c['pmu.dma.request_backpressure_cycles'], c['pmu.dma.active_cycles']),
             none='no DMA command was live in the window',
             describe='Share of DMA-active cycles the memory path refuses a ready request (TileLink A valid, not '
                      'ready): how much of the DMA time is spent waiting to issue'),
        dict(name='dma.write.inflight_share', family='dma', scope='dma.write', unit='ratio',
             formula='pmu.dma.write.latency_cycles_sum / (pmu.dma.read.latency_cycles_sum + pmu.dma.write.latency_cycles_sum)',
             inputs=['pmu.dma.read.latency_cycles_sum', 'pmu.dma.write.latency_cycles_sum'],
             fn=lambda c: _ratio(c['pmu.dma.write.latency_cycles_sum'],
                                 c['pmu.dma.read.latency_cycles_sum'] + c['pmu.dma.write.latency_cycles_sum']),
             describe='Writes\' share of the in-flight beat-cycles (equal to the response-wait integral, an identity). '
                      'The RTL has no per-direction busy counter; this is the closest per-direction occupancy'),
        dict(name='dma.link_in.atlas_occupancy', family='dma', scope='dma', unit='ratio',
             formula='link.ratio * (link.msg * pmu.dma.read.transactions_completed + link.hdr * '
                     'pmu.dma.write.transactions_completed) / C',
             inputs=DMA_TRANSACTIONS + LINK + ['C'], fn=lambda c: _ratio(_link(c, 'in'), c['C']),
             describe='Fraction of the window the inbound serial-link direction carries Atlas DMA: read data (30 link '
                      'cycles per 32 B) and write acknowledgements (6). Host traffic on the link is unmeasured'),
        dict(name='dma.link_out.atlas_occupancy', family='dma', scope='dma', unit='ratio',
             formula='link.ratio * (link.msg * pmu.dma.write.transactions_completed + link.hdr * '
                     'pmu.dma.read.transactions_completed) / C',
             inputs=DMA_TRANSACTIONS + LINK + ['C'], fn=lambda c: _ratio(_link(c, 'out'), c['C']),
             describe='Fraction of the window the outbound direction carries Atlas DMA: write data and read requests'),
        dict(name='dma.link_occupancy', family='dma', scope='dma', unit='ratio',
             formula='max(link in, link out) / C', inputs=DMA_TRANSACTIONS + LINK + ['C'],
             fn=lambda c: _ratio(max(_link(c, 'in'), _link(c, 'out')), c['C']),
             describe='Atlas DMA\'s occupancy of the busier serial-link direction: the DMA engine\'s utilization '
                      'of the link (both directions as one engine; the RTL has no per-direction busy counter)'),
        dict(name='dma.link_occupancy_per_busy', family='dma', scope='dma', unit='ratio',
             formula='max(link in, link out) / pmu.dma.active_cycles', inputs=DMA_TRANSACTIONS + LINK + ['pmu.dma.active_cycles'],
             fn=lambda c: _ratio(max(_link(c, 'in'), _link(c, 'out')), c['pmu.dma.active_cycles']),
             none='no DMA command was live in the window',
             describe='dma.link_occupancy / dma.active: link occupancy per DMA-active cycle, the one combined DMA '
                      'efficiency (replaces dma.read and dma.write efficiency_while_active, which divided each '
                      'direction by the combined busy counter)'),
    ]
    for name, desc in (('active_cycles', 'at least one DMA command live (any channel)'),
                       ('outstanding_cycles', 'at least one beat outstanding'),
                       ('saturated_cycles', 'DMA at its in-flight limit'),
                       ('limit_blocked_cycles', 'a ready request blocked by the in-flight limit'),
                       ('vmem_stall_cycles', 'DMA stalled by VMEM'),
                       ('request_backpressure_cycles', 'TileLink A valid but not ready (the memory path refuses requests)'),
                       ('fence_wait_cycles', 'the scalar core waits on a DMA fence')):
        key = name.removesuffix('_cycles')
        out.append(dict(name=f'dma.{key}', family='dma', scope='dma', unit='ratio', formula=f'pmu.dma.{name} / C',
                        inputs=[f'pmu.dma.{name}', 'C'], fn=lambda c, n=name: _ratio(c[f'pmu.dma.{n}'], c['C']),
                        describe=f'Fraction of the window with {desc}'))
    for d in ('read', 'write'):
        out += [
            dict(name=f'dma.{d}.bytes', family='dma', scope=f'dma.{d}', unit='B', formula=f'pmu.dma.{d}.bytes_completed',
                 inputs=[f'pmu.dma.{d}.bytes_completed'], fn=lambda c, d=d: c[f'pmu.dma.{d}.bytes_completed'],
                 describe=f'Atlas DMA {d} bytes'),
            dict(name=f'dma.{d}.bandwidth', family='dma', scope=f'dma.{d}', unit='B/cycle',
                 formula=f'pmu.dma.{d}.bytes_completed / C', inputs=[f'pmu.dma.{d}.bytes_completed', 'C'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.bytes_completed'], c['C']),
                 describe=f'Atlas DMA {d} bandwidth over the window'),
            dict(name=f'dma.{d}.atlas_link_share', family='dma', scope=f'dma.{d}', unit='ratio',
                 formula=f'pmu.dma.{d}.bytes_completed / (C * B_raw)', inputs=[f'pmu.dma.{d}.bytes_completed', 'C', 'B_raw'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.bytes_completed'], c['C'] * c['B_raw']),
                 describe=f'Atlas {d} payload over the raw serial-TL bit rate of its direction; host traffic is '
                          f'unmeasured (formerly dma.{d}.link_utilization_raw)'),
            dict(name=f'dma.{d}.payload_vs_stream_ceiling', family='dma', scope=f'dma.{d}', unit='ratio',
                 formula=f'pmu.dma.{d}.bytes_completed / (C * B_{d})', inputs=[f'pmu.dma.{d}.bytes_completed', 'C', f'B_{d}'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.bytes_completed'], c['C'] * c[f'B_{d}']),
                 describe=f'Atlas {d} payload over the protocol ceiling of a pure {d} stream; not a link utilization '
                          f'(requests and acknowledgements cross the other direction, host traffic is unmeasured; '
                          f'formerly dma.{d}.link_utilization)'),
            dict(name=f'dma.{d}.mean_latency', family='dma', scope=f'dma.{d}', unit='cycles',
                 formula=f'pmu.dma.{d}.latency_cycles_sum / pmu.dma.{d}.transactions_completed',
                 inputs=[f'pmu.dma.{d}.latency_cycles_sum', f'pmu.dma.{d}.transactions_completed'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.latency_cycles_sum'], c[f'pmu.dma.{d}.transactions_completed']),
                 describe=f'Mean TileLink A-fire to D-fire latency of a 32 B {d}'),
            dict(name=f'dma.{d}.mean_response_latency', family='dma', scope=f'dma.{d}', unit='cycles',
                 formula=f'pmu.dma.{d}.response_latency_cycles_sum / pmu.dma.{d}.transactions_completed',
                 inputs=[f'pmu.dma.{d}.response_latency_cycles_sum', f'pmu.dma.{d}.transactions_completed'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.response_latency_cycles_sum'], c[f'pmu.dma.{d}.transactions_completed']),
                 describe=f'Mean A-fire to first D-valid latency of a {d}'),
            dict(name=f'dma.{d}.latency_histogram', family='dma', scope=f'dma.{d}', unit='count',
                 formula=f'pmu.dma.{d}.latency_<bucket>', inputs=[f'pmu.dma.{d}.latency_0_15'],
                 fn=lambda c, d=d: c['histogram'](d), describe=f'Completed {d}s per latency bucket (cycles)'),
            dict(name=f'dma.{d}.latency_share_1024_plus', family='dma', scope=f'dma.{d}', unit='ratio',
                 formula=f'pmu.dma.{d}.latency_1024_plus / pmu.dma.{d}.transactions_completed',
                 inputs=[f'pmu.dma.{d}.latency_1024_plus', f'pmu.dma.{d}.transactions_completed'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.latency_1024_plus'], c[f'pmu.dma.{d}.transactions_completed']),
                 none=f'no {d} completed in the window',
                 describe=f'Share of {d}s in the open top bucket (1024 cycles or more): the histogram says nothing '
                          'finer about them'),
            dict(name=f'dma.{d}.latency_p50', family='dma', scope=f'dma.{d}', unit='cycles',
                 formula='bucket holding the 50th percentile', inputs=[f'pmu.dma.{d}.latency_0_15'],
                 fn=lambda c, d=d: c['percentile'](d, 0.5),
                 none='saturated: the percentile falls in the open 1024+ bucket (see the mean latency), or no '
                      'transaction completed',
                 describe=f'Median {d} latency bucket'),
            dict(name=f'dma.{d}.latency_p99', family='dma', scope=f'dma.{d}', unit='cycles',
                 formula='bucket holding the 99th percentile', inputs=[f'pmu.dma.{d}.latency_0_15'],
                 fn=lambda c, d=d: c['percentile'](d, 0.99),
                 none='saturated: the percentile falls in the open 1024+ bucket (see the mean latency), or no '
                      'transaction completed',
                 describe=f'99th percentile {d} latency bucket'),
        ]
    return out


def _family_memory():
    out = [
        dict(name='vmem.lsu_bytes', family='vmem', scope='vmem', unit='B',
             formula='32 * (pmu.lsu.vload_lines_issued + pmu.lsu.vstore_lines_written)',
             inputs=['pmu.lsu.vload_lines_issued', 'pmu.lsu.vstore_lines_written'],
             fn=lambda c: 32 * (c['pmu.lsu.vload_lines_issued'] + c['pmu.lsu.vstore_lines_written']),
             describe='VMEM bytes moved by VLOAD and VSTORE (compute-side on-chip traffic)'),
        dict(name='vmem.lsu_utilization', family='vmem', scope='vmem', unit='ratio',
             formula='vmem.lsu_bytes / (C * B_vmem)', inputs=['pmu.lsu.vload_lines_issued', 'pmu.lsu.vstore_lines_written', 'C', 'B_vmem'],
             fn=lambda c: _ratio(32 * (c['pmu.lsu.vload_lines_issued'] + c['pmu.lsu.vstore_lines_written']), c['C'] * c['B_vmem']),
             describe='On-chip VMEM traffic over the LSU roof (both paths)'),
        dict(name='vmem.port_utilization', family='vmem', scope='vmem', unit='ratio',
             formula='sum_b (read_b + write_b) / (N_banks.vmem * C)',
             inputs=['pmu.vmem.bank_00.read_cycles', 'N_banks.vmem', 'C'],
             fn=lambda c: _ratio(c['bank_sum']('vmem', 'read_cycles') + c['bank_sum']('vmem', 'write_cycles'),
                                 c['N_banks.vmem'] * c['C']),
             describe='VMEM SRAM port use: line accesses over one 1RW port per bank per cycle (192 B/cycle). Bank '
                      'counters are gated by execRun'),
        dict(name='vmem.banks_used', family='vmem', scope='vmem', unit='count',
             formula='banks with any read or write', inputs=['pmu.vmem.bank_00.read_cycles', 'N_banks.vmem'],
             fn=lambda c: c['banks_used']('vmem', c['N_banks.vmem']),
             describe='VMEM banks the window touched (6 exist); with no contention, using few banks costs nothing'),
        dict(name='vmem.max_bank_share', family='vmem', scope='vmem', unit='ratio',
             formula='max_b(read_b + write_b) / sum_b(read_b + write_b), only with contention',
             inputs=['pmu.vmem.bank_00.read_cycles', 'pmu.vmem.bank_00.contended_cycles', 'N_banks.vmem'],
             fn=lambda c: c['max_share']('vmem', c['N_banks.vmem'], ('contended_cycles',)),
             none='no VMEM bank contention in the window: how accesses spread over banks costs nothing',
             describe='Busiest VMEM bank\'s share of accesses, shown only when banks contend (formerly '
                      'vmem.bank_imbalance)'),
        dict(name='vmem.contended', family='vmem', scope='vmem', unit='ratio',
             formula='sum_b contended_b / sum_b (read_b + write_b)', inputs=['pmu.vmem.bank_00.contended_cycles'],
             fn=lambda c: c['conflicts']('vmem', 6, ('contended_cycles',)),
             describe='VMEM bank conflict rate; it mixes legal DMA and host waits with illegal LSU-LSU conflicts '
                      '(see vmem.unexplained_contention)'),
        dict(name='vmem.unexplained_contention', family='vmem', scope='vmem', unit='cycles', bounded=False,
             formula='sum_b contended_b - pmu.dma.vmem_stall_cycles',
             inputs=['pmu.vmem.bank_00.contended_cycles', 'pmu.dma.vmem_stall_cycles'],
             fn=lambda c: c['bank_sum']('vmem', 'contended_cycles') - c['pmu.dma.vmem_stall_cycles'],
             describe='Error flag, 0 on a correct run: VMEM contention the DMA stalls do not explain (an LSU-LSU '
                      'conflict, illegal, or a host access)'),
        dict(name='mreg.banks_used', family='mreg', scope='mreg', unit='count',
             formula='banks with any read or write', inputs=['pmu.mreg.bank_00.read_cycles'],
             fn=lambda c: c['banks_used']('mreg', 32),
             describe='MREG banks the window touched (32 exist)'),
        dict(name='mreg.max_bank_share', family='mreg', scope='mreg', unit='ratio',
             formula='max_b(read_b + write_b) / sum_b(read_b + write_b), only with contention',
             inputs=['pmu.mreg.bank_00.read_cycles', 'pmu.mreg.bank_00.read_contended_cycles'],
             fn=lambda c: c['max_share']('mreg', 32, ('read_contended_cycles', 'write_contended_cycles')),
             none='no MREG bank contention in the window', describe='Busiest MREG bank\'s share of accesses, shown only '
             'when banks contend (formerly mreg.bank_imbalance)'),
        dict(name='mreg.conflict_cycles', family='mreg', scope='mreg', unit='cycles', bounded=False,
             formula='sum_b (read_contended_b + write_contended_b)', inputs=['pmu.mreg.bank_00.read_contended_cycles'],
             fn=lambda c: c['bank_sum']('mreg', 'read_contended_cycles') + c['bank_sum']('mreg', 'write_contended_cycles'),
             describe='Error flag, 0 on a correct run: an MREG bank conflict is asserted illegal and the losing '
                      'port\'s access is lost (replaces mreg.conflict_rate)'),
        dict(name='lsu.vload_active', family='lsu', scope='lsu.vload', unit='ratio', formula='pmu.lsu.vload_active_cycles / C',
             inputs=['pmu.lsu.vload_active_cycles', 'C'], fn=lambda c: _ratio(c['pmu.lsu.vload_active_cycles'], c['C']),
             describe='Fraction of the window the VLOAD path is busy (occupancy: T_lsu_busy = 34 cycles per command)'),
        dict(name='lsu.vstore_active', family='lsu', scope='lsu.vstore', unit='ratio', formula='pmu.lsu.vstore_active_cycles / C',
             inputs=['pmu.lsu.vstore_active_cycles', 'C'], fn=lambda c: _ratio(c['pmu.lsu.vstore_active_cycles'], c['C']),
             describe='Fraction of the window the VSTORE path is busy (34 cycles per command)'),
        dict(name='lsu.vload_utilization', family='lsu', scope='lsu.vload', unit='ratio',
             formula='pmu.lsu.vload_commands * T_lsu / C', inputs=['pmu.lsu.vload_commands', 'T_lsu', 'C'],
             fn=lambda c: _ratio(c['pmu.lsu.vload_commands'] * c['T_lsu'], c['C']),
             describe='VLOADs at the path\'s throughput (one 1 KiB command per T_lsu = 35 cycles, issue to issue) '
                      'over the window'),
        dict(name='lsu.vstore_utilization', family='lsu', scope='lsu.vstore', unit='ratio',
             formula='pmu.lsu.vstore_commands * T_lsu / C', inputs=['pmu.lsu.vstore_commands', 'T_lsu', 'C'],
             fn=lambda c: _ratio(c['pmu.lsu.vstore_commands'] * c['T_lsu'], c['C']),
             describe='VSTOREs at the path\'s throughput (one per 35 cycles) over the window'),
        dict(name='lsu.vload_bandwidth_active', family='lsu', scope='lsu.vload', unit='B/cycle',
             formula='32 * pmu.lsu.vload_lines_issued / pmu.lsu.vload_active_cycles',
             inputs=['pmu.lsu.vload_lines_issued', 'pmu.lsu.vload_active_cycles'],
             fn=lambda c: _ratio(32 * c['pmu.lsu.vload_lines_issued'], c['pmu.lsu.vload_active_cycles']),
             describe='VLOAD bytes per busy cycle (1 KiB / 34 = 30.1 B/cycle at most). Busy is 34 cycles and the '
                      'throughput roof 1 KiB per 35, so compare lsu.vload_utilization with 1, not this with the roof'),
        dict(name='lsu.vstore_bandwidth_active', family='lsu', scope='lsu.vstore', unit='B/cycle',
             formula='32 * pmu.lsu.vstore_lines_written / pmu.lsu.vstore_active_cycles',
             inputs=['pmu.lsu.vstore_lines_written', 'pmu.lsu.vstore_active_cycles'],
             fn=lambda c: _ratio(32 * c['pmu.lsu.vstore_lines_written'], c['pmu.lsu.vstore_active_cycles']),
             describe='VSTORE bytes per busy cycle (at most 1 KiB / 34)'),
        dict(name='lsu.scalar_busy', family='lsu', scope='lsu.scalar', unit='ratio', formula='pmu.lsu.scalar_busy_cycles / C',
             inputs=['pmu.lsu.scalar_busy_cycles', 'C'], fn=lambda c: _ratio(c['pmu.lsu.scalar_busy_cycles'], c['C']),
             describe='Fraction of the window a scalar load is in flight'),
        dict(name='core.issue_utilization', family='core', scope='core', unit='ratio',
             formula='pmu.core.instructions_retired / C', inputs=['pmu.core.instructions_retired', 'C'],
             fn=lambda c: _ratio(c['pmu.core.instructions_retired'], c['C']),
             describe='Atlas scalar-core instructions per window cycle; the core retires at most one per cycle '
                      '(ScalarCore inst_retire = s1_fire)'),
        dict(name='core.ipc', family='core', scope='core', unit='instr/cycle',
             formula='pmu.core.instructions_retired / C_a', inputs=['pmu.core.instructions_retired', 'C_a'],
             fn=lambda c: _ratio(c['pmu.core.instructions_retired'], c['C_a']),
             describe='Atlas scalar-core instructions per enabled cycle'),
        dict(name='core.dma_fence_stall', family='core', scope='core', unit='ratio',
             formula='pmu.dma.fence_wait_cycles / C_a', inputs=['pmu.dma.fence_wait_cycles', 'C_a'],
             fn=lambda c: _ratio(c['pmu.dma.fence_wait_cycles'], c['C_a']),
             none='Atlas never ran in the window',
             describe='Share of Atlas-enabled cycles the scalar core waits on a DMA fence (DMA_WAIT with a live '
                      'command): the core\'s first stall cause'),
        dict(name='core.executing', family='core', scope='core', unit='ratio',
             formula='(C_a - pmu.dma.fence_wait_cycles) / C', inputs=['C_a', 'pmu.dma.fence_wait_cycles', 'C'],
             fn=lambda c: _ratio(c['C_a'] - c['pmu.dma.fence_wait_cycles'], c['C']),
             describe='Fraction of the window Atlas is enabled and not waiting on a DMA fence'),
        dict(name='core.other_stall', family='core', scope='core', unit='ratio',
             formula='(C_a - pmu.dma.fence_wait_cycles - pmu.core.instructions_retired) / C_a',
             inputs=['C_a', 'pmu.dma.fence_wait_cycles', 'pmu.core.instructions_retired'],
             fn=lambda c: _ratio(c['C_a'] - c['pmu.dma.fence_wait_cycles'] - c['pmu.core.instructions_retired'], c['C_a']),
             none='Atlas never ran in the window',
             describe='Share of Atlas-enabled cycles neither retiring nor fenced: DELAY, scoreboard and unit-busy '
                      'stalls (not separated by the PMU)'),
        dict(name='imem.not_halted_fraction', family='core', scope='imem', unit='ratio',
             formula='pmu.imem.fetch_cycles / pmu.imem.observation_cycles',
             inputs=['pmu.imem.fetch_cycles', 'pmu.imem.observation_cycles'],
             fn=lambda c: _ratio(c['pmu.imem.fetch_cycles'], c['pmu.imem.observation_cycles']),
             describe='Fraction of the PMU span the scalar core is not halted (fetch enable = !halted, DELAY and '
                      'DMA_WAIT included); not fetch demand (formerly imem.fetch_fraction)'),
        dict(name='imem.host_write_words', family='core', scope='imem', unit='count', formula='pmu.imem.host_write_words',
             inputs=['pmu.imem.host_write_words'], fn=lambda c: c['pmu.imem.host_write_words'],
             describe='Instruction words the host wrote into IMEM inside the window (program loads, one per launch '
                      'with the deployment harness). imem.load_overlap_cycles duplicates '
                      'imem.host_write_words_while_running'),
        dict(name='imem.host_busy', family='core', scope='imem', unit='ratio', formula='pmu.imem.host_busy_cycles / C',
             inputs=['pmu.imem.host_busy_cycles', 'C'], fn=lambda c: _ratio(c['pmu.imem.host_busy_cycles'], c['C']),
             describe='Fraction of the window IMEM serves host program loads: the IMEM load cost'),
        dict(name='imem.words_per_launch', family='core', scope='imem', unit='word',
             formula='pmu.imem.host_write_words / launches', inputs=['pmu.imem.host_write_words', 'launches'],
             fn=lambda c: _ratio(c['pmu.imem.host_write_words'], c['launches']),
             describe='Program words loaded per tile launch'),
        dict(name='pmu.window_agreement', family='core', scope='core', unit='ratio', bounded=False,
             formula='pmu.imem.observation_cycles / C', inputs=['pmu.imem.observation_cycles', 'C'],
             fn=lambda c: _ratio(c['pmu.imem.observation_cycles'], c['C']),
             describe='PMU enable span over the host cycle window (just above 1; checked as 0 <= span - C < 1024)'),
    ]
    return out


def _family_intensity():
    out = []
    for model, kind in (('ideal', 'theoretical'), ('unfused', 'estimated'), ('vmem', 'estimated')):
        out.append(dict(name=f'intensity.{model}', family='intensity', scope='workload', unit='FLOP/B',
                        formula=f'2 * W / Q.{model}', inputs=['W', f'Q.{model}'],
                        fn=lambda c, m=model: _ratio(2 * c['W'], c[f'Q.{m}']),
                        describe=f'Operational intensity against {kind} {model} traffic'))
    out.append(dict(name='intensity.device', family='intensity', scope='device', unit='FLOP/B',
                    formula='2 * W_device / Q.device', inputs=['W_device', 'Q.device'],
                    fn=lambda c: _ratio(2 * c['W_device'], c['Q.device']),
                    describe='Operational intensity of the device (MXU) work against the DMA traffic its placement '
                             'implies: every device call reads its inputs and writes its output once'))
    out.append(dict(name='intensity.measured', family='intensity', scope='device', unit='FLOP/B',
                    formula='2 * W_device / Q_measured', inputs=['W_device'] + DMA_BYTES,
                    fn=lambda c: _ratio(2 * c['W_device'], _dma_bytes(c)),
                    describe='Operational intensity of the device work against the measured Atlas DMA traffic '
                             '(host-executed work and host memory traffic are outside both terms)'))
    out.append(dict(name='intensity.issued', family='intensity', scope='device', unit='FLOP/B',
                    formula='2 * W_issued / Q_measured', inputs=['W_issued'] + DMA_BYTES,
                    fn=lambda c: _ratio(2 * c['W_issued'], _dma_bytes(c)),
                    describe='Issued (padded) FLOP per measured DMA byte: the operand reuse of the compiled schedule, '
                             'independent of padding. A 32x32x32 FP8 tile matmul that loads both 1 KiB operands from '
                             'DRAM is 32 FLOP/B'))
    out.append(dict(name='intensity.compiled', family='intensity', scope='device', unit='FLOP/B',
                    formula='2 * W_issued / Q.issued', inputs=['W_issued', 'Q.issued'],
                    fn=lambda c: _ratio(2 * c['W_issued'], c['Q.issued']),
                    describe='Issued FLOP per DMA byte of the compiled program, both read from the program (no run '
                             'needed)'))
    out.append(dict(name='traffic.prediction', family='intensity', scope='device', unit='ratio', bounded=False,
                    formula='Q_measured / Q.issued', inputs=DMA_BYTES + ['Q.issued'],
                    fn=lambda c: _ratio(_dma_bytes(c), c['Q.issued']),
                    describe='First factor of traffic.amplification: measured DMA bytes over the bytes the compiled '
                             'program moves; 1 when the run executed that program and nothing else'))
    out.append(dict(name='traffic.rereads', family='intensity', scope='device', unit='ratio', bounded=False,
                    formula='Q.issued / Q.device_padded', inputs=['Q.issued', 'Q.device_padded'],
                    fn=lambda c: _ratio(c['Q.issued'], c['Q.device_padded']),
                    describe='Second factor: the program\'s bytes over the padded operands read once. Above 1: operands '
                             're-read (each 32-row A tile is reloaded for every output tile); below 1: reuse in VMEM'))
    out.append(dict(name='traffic.dma_padding', family='intensity', scope='device', unit='ratio', bounded=False,
                    formula='Q.device_padded / Q.device', inputs=['Q.device_padded', 'Q.device'],
                    fn=lambda c: _ratio(c['Q.device_padded'], c['Q.device']),
                    describe='Third factor: operands and outputs padded to the 32x32 tile over their graph bytes (an '
                             'M = 1 decode row is DMAed as a 32-row tile)'))
    out.append(dict(name='traffic.amplification', family='intensity', scope='device', unit='ratio', bounded=False,
                    formula='Q_measured / Q.device = traffic.prediction * traffic.rereads * traffic.dma_padding',
                    inputs=['Q.device'] + DMA_BYTES, fn=lambda c: _ratio(_dma_bytes(c), c['Q.device']),
                    describe='Measured Atlas DMA traffic over the traffic the placement implies. Read its three '
                             'factors, not this product, to tell re-reads from padding'))
    return out


CATALOG = _family_compute() + _family_mxu() + _family_vpu() + _family_dma() + _family_memory() + _family_intensity()
FAMILIES = ('compute', 'mxu', 'vpu', 'xlu', 'dma', 'vmem', 'mreg', 'lsu', 'core', 'intensity')
WINDOWS = {'C_k': 'C_k: kernel window, pmu.core.run_cycles of the one device call',
           'C_a': 'C_a: Atlas-active window, pmu.core.run_cycles',
           'C': 'C: host rdcycle span around merlin_deployment_run()'}
RENAMED = {
    'atlas_active_fraction': 'atlas_enabled', 'mxu0.busy_efficiency': 'mxu0.issued_per_busy',
    'mxu1.busy_efficiency': 'mxu1.issued_per_busy', 'mxu0.efficiency_while_busy': 'mxu0.useful_per_busy',
    'mxu1.efficiency_while_busy': 'mxu1.useful_per_busy', 'mxu.efficiency_while_busy': 'mxu.useful_per_busy',
    'mxu.compute_balance': 'mxu.issued_balance', 'vpu.efficiency_while_active': 'vpu.useful_per_busy',
    'dma.read.link_utilization_raw': 'dma.read.atlas_link_share',
    'dma.write.link_utilization_raw': 'dma.write.atlas_link_share',
    'dma.read.link_utilization': 'dma.read.payload_vs_stream_ceiling',
    'dma.write.link_utilization': 'dma.write.payload_vs_stream_ceiling',
    'dma.read.efficiency_while_active': 'dma.link_occupancy_per_busy',
    'dma.write.efficiency_while_active': 'dma.link_occupancy_per_busy',
    'dma.littles_law_bandwidth': 'dma.bandwidth_outstanding (identical by Little\'s law; the identity is checked)',
    'vmem.bank_imbalance': 'vmem.max_bank_share', 'mreg.bank_imbalance': 'mreg.max_bank_share',
    'mreg.conflict_rate': 'mreg.conflict_cycles', 'imem.fetch_fraction': 'imem.not_halted_fraction',
}
"""Old metric name -> its replacement (METHODOLOGY, "Changes")."""


def window_of(entry):
    """The window a metric divides by, read from its inputs: C, C_k or C_a (None when it uses no window); C wins
    when a metric relates C_a to C (atlas_enabled, core.executing)."""
    inputs = set(entry['inputs'])
    for symbol in ('C', 'C_k', 'C_a'):
        if symbol in inputs:
            return symbol
    return None


def is_bounded(entry):
    return entry.get('bounded', entry['unit'] == 'ratio')


def markdown():
    """docs/perf/METRICS.md, generated from the catalog."""
    lines = ['# Atlas metric catalog', '',
             'Generated by `atlascc perf platforms --metrics --markdown` from `src/atlascc/perf/catalog.py`. Do not edit by hand.',
             'Symbols are defined in [METHODOLOGY.md](METHODOLOGY.md#symbols). A metric whose inputs are missing is '
             'reported as `unavailable` with the missing symbol; it is never estimated. A ratio marked bounded above 1 '
             'marks the run `inconsistent`. The window column names what the metric divides by: `C` (host rdcycle '
             'span), `C_a` (Atlas-active, `pmu.core.run_cycles`) or `C_k` (one kernel call). '
             '[MEASURING.md](MEASURING.md#sources) says which source can supply each metric, and what the PMU cannot '
             'measure.', '']
    for family in FAMILIES:
        lines += [f'## {family}', '', '| Metric | Scope | Unit | Window | Formula | Meaning |',
                  '| --- | --- | --- | --- | --- | --- |']
        for e in CATALOG:
            if e['family'] == family:
                unit = e['unit'] + (' (bounded)' if is_bounded(e) and e['unit'] == 'ratio' else '')
                lines.append(f'| `{e["name"]}` | {e["scope"]} | {unit} | {window_of(e) or "-"} | `{e["formula"]}` | '
                             f'{e["describe"]} |')
        lines.append('')
    lines += ['## Renamed or replaced', '', '| Old name | Now |', '| --- | --- |']
    lines += [f'| `{old}` | `{new}` |' if ' ' not in new else f'| `{old}` | {new} |' for old, new in RENAMED.items()]
    lines.append('')
    return '\n'.join(lines)

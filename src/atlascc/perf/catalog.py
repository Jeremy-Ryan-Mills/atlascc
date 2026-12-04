"""The metric catalog: every utilization, unit and memory metric, defined once as data.

Each entry is a dict:

    name     metric name
    family   compute | mxu | vpu | xlu | dma | vmem | mreg | lsu | core | intensity
    scope    what it describes (system, atlas, mxu0, mxu1, mxu, vpu, dma, vmem ...)
    unit     ratio | cycles | B | B/cycle | B/s | FLOP/cycle | FLOP/s | s | count | MAC/B | FLOP/B ...
    formula  human-readable definition, in the symbols of docs/perf/METHODOLOGY.md
    inputs   symbols the value needs; when one is unavailable the metric is reported `unavailable`
             with the missing symbol, never estimated
    fn       callable(ctx) -> value, using ctx[symbol]
    describe one sentence
    none     (optional) why the metric is unavailable when fn returns None
    scopes   (optional) the window scopes the metric is defined for (metrics.SCOPES); unavailable in the others
    window_by_scope  (optional) divides by C_kernel instead of C_run in kernel scope
    bounded  (optional, default True for unit `ratio`) a value above 1 is impossible: it marks the run
             `inconsistent` (work and window do not belong together)

The window a metric divides by is read from its inputs (`window_of`): `C_run` (the host rdcycle span around
`merlin_deployment_run()`), `C_atlas` (the Atlas-active window, `pmu.core.run_cycles`) or `C_kernel` (one kernel's
window).

Symbols (see `metrics.context`; a name says what it counts and where it comes from):

    C_run          host rdcycle span of the window (measured)
    C_atlas        Atlas-active cycles, pmu.core.run_cycles      C_kernel   one kernel call's window
    W_model        model MACs of the window, unpadded, wherever they run (graph)
    W_model_atlas, W_model_host   the part Atlas runs, the part the host CPU runs (census)
    W_padded       W_model with every GEMM padded to the MXU tile (graph)   W_padded_atlas  W_model_atlas padded
    W_executed     MACs the MXUs execute, padding included (compiled program)
    W_executed.mxuN, W_model.mxuN   executed and model MACs on MXU N
    V_model_1, V_model_2, V_model_r  element ops of the graph: one-slot, binary, reductions, wherever they run
    V_model_atlas.{1,2,r}  the part Atlas runs (0 when it executes no VPU command)   V_model_host  the rest
    V_executed.{1,2,r}  element ops the VPU executes (compiled program)
    P_mxu2, P_mxu1  both-MXU and one-MXU peak MAC/cycle      P_vpu, P_vpu2, P_vpu_red  VPU peaks per class
    Q_compulsory, Q_unfused, Q_vmem_estimate  graph traffic models; Q_compulsory_per_phase  a multi-phase sum
    Q_per_dispatch, Q_per_dispatch_padded  each Atlas dispatch's inputs and output once (placement)
    Q_program      DMA bytes the compiled program issues     Q_partial_sums  its K-split partial sums
    Q_<model>_read, Q_<model>_write  the two directions      Q_pmu  PMU DMA read + write bytes
    B_link_raw, B_link_framed_read, B_link_framed_write, B_sustained, B_vmem  roofs   f  core clock (Hz)
    T_lsu, T_vstore, T_xlu  issue intervals (cycles); T_lsu_busy, T_xlu_busy  busy cycles per command
    line, beat     VMEM line and DMA beat bytes               N_banks.vmem, N_banks.mreg  banks
    N_hub          coherence-hub trackers (one operation per 64 B line)
    L_unloaded(_read, _write)  unloaded DMA round trip, A-fire to D-fire (DMA probe case D1)
    link.ratio, link.msg, link.hdr  core cycles per link cycle; link cycles of a data message and of a header
    launches       tile launches of the window (census)
    resident       no DMA command, no DMA beat and no IMEM load in the window (PMU)
    inputs_resident  no DMA read in the window (PMU); writes allowed
    pmu.<name>     any PMU counter of the window, named as the RTL names it
    sim.overlap.units_2plus, sim.overlap.units_3plus  cycles with at least 2 or 3 units busy (npu_model timeline)
"""


def _ratio(a, b):
    return a / b if b else None


def vpu_cycles(c, prefix='V_model_', sep=''):
    """Peak-equivalent VPU cycles of element ops: one-slot at P_vpu, binary at P_vpu2, reductions at P_vpu_red."""
    return (c[f'{prefix}{sep}1'] / c['P_vpu'] + c[f'{prefix}{sep}2'] / c['P_vpu2']
            + c[f'{prefix}{sep}r'] / c['P_vpu_red'])


def _atlas_vpu(c):
    return vpu_cycles(c, 'V_model_atlas', '.')


def _executed_vpu(c):
    return vpu_cycles(c, 'V_executed', '.')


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
    """(W_model.mxuN, mxuN) of the one MXU the window used, or None when both or neither did."""
    used = [u for u in ('mxu0', 'mxu1') if c[f'W_executed.{u}']]
    return (c[f'W_model.{used[0]}'], used[0]) if len(used) == 1 else None


def _one_mxu_kernel(c, resident):
    found = _one_mxu(c)
    if found is None or bool(c['resident']) != resident:
        return None
    return _ratio(found[0], c['P_mxu1'] * c['C_kernel'])


VPU_PEAKS = ['P_vpu', 'P_vpu2', 'P_vpu_red']
V_GRAPH = ['V_model_1', 'V_model_2', 'V_model_r']
V_ATLAS = ['V_model_atlas.1', 'V_model_atlas.2', 'V_model_atlas.r']
V_EXECUTED = ['V_executed.1', 'V_executed.2', 'V_executed.r']
DMA_BYTES = ['pmu.dma.read.bytes_completed', 'pmu.dma.write.bytes_completed']
DMA_TRANSACTIONS = ['pmu.dma.read.transactions_completed', 'pmu.dma.write.transactions_completed']
LINK = ['link.ratio', 'link.msg', 'link.hdr']
ONE_MXU = ['W_model.mxu0', 'W_model.mxu1', 'W_executed.mxu0', 'W_executed.mxu1', 'P_mxu1']


def _family_mxu():
    out = []
    for i in ('0', '1'):
        u = f'mxu{i}'
        out += [
            dict(name=f'{u}.utilization_model', family='mxu', scope=u, unit='ratio',
                 formula=f'W_model.{u} / (P_mxu1 * C_run)', inputs=[f'W_model.{u}', 'P_mxu1', 'C_run'],
                 fn=lambda c, u=u: _ratio(c[f'W_model.{u}'], c['P_mxu1'] * c['C_run']),
                 describe=f'Model MACs executed on {u} over its own peak and the window'),
            dict(name=f'{u}.utilization_executed', family='mxu', scope=u, unit='ratio',
                 formula=f'W_executed.{u} / (P_mxu1 * C_run)', inputs=[f'W_executed.{u}', 'P_mxu1', 'C_run'],
                 fn=lambda c, u=u: _ratio(c[f'W_executed.{u}'], c['P_mxu1'] * c['C_run']),
                 describe=f'Executed MACs (tile-padded) on {u} over its own peak and the window'),
            dict(name=f'{u}.padding_efficiency', family='mxu', scope=u, unit='ratio',
                 formula=f'W_model.{u} / W_executed.{u}', inputs=[f'W_model.{u}', f'W_executed.{u}'],
                 fn=lambda c, u=u: _ratio(c[f'W_model.{u}'], c[f'W_executed.{u}']),
                 describe='Fraction of executed MACs that are model MACs'),
            dict(name=f'{u}.busy', family='mxu', scope=u, unit='ratio',
                 formula=f'pmu.{u}.compute_cycles / C_run', inputs=[f'pmu.{u}.compute_cycles', 'C_run'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.compute_cycles'], c['C_run']),
                 describe=f'Fraction of the window {u} computes (RTL computeBusy: matmul in flight, fill and drain '
                          f'included)'),
            dict(name=f'{u}.busy_atlas', family='mxu', scope=u, unit='ratio',
                 formula=f'pmu.{u}.compute_cycles / C_atlas', inputs=[f'pmu.{u}.compute_cycles', 'C_atlas'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.compute_cycles'], c['C_atlas']),
                 describe=f'Fraction of the Atlas-active window {u} computes'),
            dict(name=f'{u}.data_busy', family='mxu', scope=u, unit='ratio',
                 formula=f'pmu.{u}.data_cycles / C_run', inputs=[f'pmu.{u}.data_cycles', 'C_run'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.data_cycles'], c['C_run']),
                 describe=f'Fraction of the window {u} pushes weights or accumulators or pops results (RTL dataBusy)'),
            dict(name=f'{u}.push_pop_pressure', family='mxu', scope=u, unit='ratio', bounded=False,
                 formula=f'pmu.{u}.data_cycles / pmu.{u}.compute_cycles',
                 inputs=[f'pmu.{u}.data_cycles', f'pmu.{u}.compute_cycles'],
                 fn=lambda c, u=u: _ratio(c[f'pmu.{u}.data_cycles'], c[f'pmu.{u}.compute_cycles']),
                 none=f'{u} never computed in the window',
                 describe='Push and pop cycles per compute cycle. At 1 or more the data path (a 32-cycle push of fresh '
                          'weights per matmul), not the array, paces the MXU; double-buffered weight slots exist to '
                          'hide it'),
            dict(name=f'{u}.executed_per_busy', family='mxu', scope=u, unit='ratio',
                 formula=f'W_executed.{u} / (P_mxu1 * pmu.{u}.compute_cycles)',
                 inputs=[f'W_executed.{u}', 'P_mxu1', f'pmu.{u}.compute_cycles'],
                 fn=lambda c, u=u: _ratio(c[f'W_executed.{u}'], c['P_mxu1'] * c[f'pmu.{u}.compute_cycles']),
                 none=f'{u} never computed in the window',
                 describe=f'{u}.utilization_executed / {u}.busy: executed MACs per busy cycle over peak; 1 means no '
                          'fill or drain loss'),
            dict(name=f'{u}.model_per_busy', family='mxu', scope=u, unit='ratio',
                 formula=f'W_model.{u} / (P_mxu1 * pmu.{u}.compute_cycles)',
                 inputs=[f'W_model.{u}', 'P_mxu1', f'pmu.{u}.compute_cycles'],
                 fn=lambda c, u=u: _ratio(c[f'W_model.{u}'], c['P_mxu1'] * c[f'pmu.{u}.compute_cycles']),
                 none=f'{u} never computed in the window',
                 describe=f'{u}.utilization_model / {u}.busy: model MACs per busy cycle over peak; padding '
                          'and fill or drain both lower it'),
            dict(name=f'{u}.commands', family='mxu', scope=u, unit='count', formula=f'pmu.{u}.commands',
                 inputs=[f'pmu.{u}.commands'], fn=lambda c, u=u: c[f'pmu.{u}.commands'],
                 describe=f'Commands the scalar core issued to {u} (push, matmul and pop); issued, not executed: the '
                          'sequencer drops a command that breaks its contract silently'),
            dict(name=f'{u}.executed_macs_per_command', family='mxu', scope=u, unit='MAC',
                 formula=f'W_executed.{u} / pmu.{u}.commands', inputs=[f'W_executed.{u}', f'pmu.{u}.commands'],
                 fn=lambda c, u=u: _ratio(c[f'W_executed.{u}'], c[f'pmu.{u}.commands']),
                 describe='Executed MACs per MXU command'),
        ]
    out += [
        dict(name='mxu.utilization_model', family='mxu', scope='mxu', unit='ratio',
             formula='W_model_atlas / (P_mxu2 * C_run)', inputs=['W_model_atlas', 'P_mxu2', 'C_run'],
             fn=lambda c: _ratio(c['W_model_atlas'], c['P_mxu2'] * c['C_run']),
             describe='Model MACs executed on the MXUs over the both-MXU peak (MFU without host-executed MACs)'),
        dict(name='mxu.utilization_executed', family='mxu', scope='mxu', unit='ratio',
             formula='W_executed / (P_mxu2 * C_run)', inputs=['W_executed', 'P_mxu2', 'C_run'],
             fn=lambda c: _ratio(c['W_executed'], c['P_mxu2'] * c['C_run']),
             describe='MACs the MXUs execute (tile padding included) over the both-MXU peak (hfu without host MACs)'),
        dict(name='mxu.model_per_busy', family='mxu', scope='mxu', unit='ratio',
             formula='W_model_atlas / (P_mxu1 * (pmu.mxu0.compute_cycles + pmu.mxu1.compute_cycles))',
             inputs=['W_model_atlas', 'P_mxu1', 'pmu.mxu0.compute_cycles', 'pmu.mxu1.compute_cycles'],
             fn=lambda c: _ratio(c['W_model_atlas'],
                                 c['P_mxu1'] * (c['pmu.mxu0.compute_cycles'] + c['pmu.mxu1.compute_cycles'])),
             none='no MXU computed in the window',
             describe='mxu.utilization_model / mxu.busy: model MACs on the MXUs per MXU busy cycle over one '
                      'MXU\'s peak'),
        dict(name='mxu.executed_per_busy', family='mxu', scope='mxu', unit='ratio',
             formula='W_executed / (P_mxu1 * (pmu.mxu0.compute_cycles + pmu.mxu1.compute_cycles))',
             inputs=['W_executed', 'P_mxu1', 'pmu.mxu0.compute_cycles', 'pmu.mxu1.compute_cycles'],
             fn=lambda c: _ratio(c['W_executed'],
                                 c['P_mxu1'] * (c['pmu.mxu0.compute_cycles'] + c['pmu.mxu1.compute_cycles'])),
             none='no MXU computed in the window',
             describe='mxu.utilization_executed / mxu.busy: executed MACs per MXU busy cycle over one MXU\'s peak'),
        dict(name='mxu.busy', family='mxu', scope='mxu', unit='ratio',
             formula='(pmu.mxu0.compute_cycles + pmu.mxu1.compute_cycles) / (2 * C_run)',
             inputs=['pmu.mxu0.compute_cycles', 'pmu.mxu1.compute_cycles', 'C_run'],
             fn=lambda c: _ratio(c['pmu.mxu0.compute_cycles'] + c['pmu.mxu1.compute_cycles'], 2 * c['C_run']),
             describe='Mean compute-busy fraction of the two MXUs'),
        dict(name='mxu.data_busy', family='mxu', scope='mxu', unit='ratio',
             formula='(pmu.mxu0.data_cycles + pmu.mxu1.data_cycles) / (2 * C_run)',
             inputs=['pmu.mxu0.data_cycles', 'pmu.mxu1.data_cycles', 'C_run'],
             fn=lambda c: _ratio(c['pmu.mxu0.data_cycles'] + c['pmu.mxu1.data_cycles'], 2 * c['C_run']),
             describe='Mean data-path-busy fraction of the two MXUs'),
        dict(name='mxu.executed_balance', family='mxu', scope='mxu', unit='ratio',
             formula='W_executed.mxu0 / (W_executed.mxu0 + W_executed.mxu1)', inputs=['W_executed.mxu0',
                                                                                      'W_executed.mxu1'],
             fn=lambda c: _ratio(c['W_executed.mxu0'], c['W_executed.mxu0'] + c['W_executed.mxu1']),
             describe='Share of executed MACs placed on MXU0 (0.5 = balanced). Replaces mxu.compute_balance, which '
                      'compared busy cycles and so the drain of each array (MXU0 94, MXU1 34 cycles per matmul)'),
    ]
    return out


def _family_compute():
    return [
        dict(name='mfu', family='compute', scope='system', unit='ratio', formula='W_model / (P_mxu2 * C_run)',
             inputs=['W_model', 'P_mxu2', 'C_run'], fn=lambda c: _ratio(c['W_model'], c['P_mxu2'] * c['C_run']),
             describe='Model FLOPs utilization: model MACs of the workload over the both-MXU peak and the end-to-end '
                      'window'),
        dict(name='hfu', family='compute', scope='system', unit='ratio',
             formula='(W_executed + W_model_host) / (P_mxu2 * C_run)',
             inputs=['W_executed', 'W_model_host', 'P_mxu2', 'C_run'],
             fn=lambda c: _ratio(c['W_executed'] + c['W_model_host'], c['P_mxu2'] * c['C_run']),
             describe='Hardware FLOPs utilization: MACs the MXUs execute (tile padding included) plus the host\'s, '
                      'over the both-MXU peak and the window; hfu - mfu = padding_loss'),
        dict(name='padding_loss', family='compute', scope='system', unit='ratio',
             formula='(W_executed + W_model_host - W_model) / (P_mxu2 * C_run)',
             inputs=['W_executed', 'W_model', 'W_model_host', 'P_mxu2', 'C_run'],
             fn=lambda c: _ratio(c['W_executed'] + c['W_model_host'] - c['W_model'], c['P_mxu2'] * c['C_run']),
             describe='Share of peak spent on executed MACs that are not model MACs (hfu - mfu)'),
        dict(name='padding_efficiency_atlas', family='compute', scope='atlas', unit='ratio',
             formula='W_model_atlas / W_padded_atlas', inputs=['W_model_atlas', 'W_padded_atlas'],
             fn=lambda c: _ratio(c['W_model_atlas'], c['W_padded_atlas']),
             describe='Model MACs of the Atlas calls over the same calls padded to the tile; the graph\'s W_model / '
                      'W_padded also counts host matmuls, which are never padded on an MXU'),
        dict(name='mfu_atlas', family='compute', scope='atlas', unit='ratio',
             formula='W_model_atlas / (P_mxu2 * C_atlas)',
             inputs=['W_model_atlas', 'P_mxu2', 'C_atlas'],
             fn=lambda c: _ratio(c['W_model_atlas'], c['P_mxu2'] * c['C_atlas']),
             describe='Atlas model MACs over the both-MXU peak and the Atlas-active window (pmu.core.run_cycles): what '
                      'the MXUs reached while Atlas ran, host time excluded'),
        dict(name='hfu_atlas', family='compute', scope='atlas', unit='ratio', formula='W_executed / (P_mxu2 * C_atlas)',
             inputs=['W_executed', 'P_mxu2', 'C_atlas'], fn=lambda c: _ratio(c['W_executed'], c['P_mxu2'] * c['C_atlas']),
             describe='Executed MACs over the both-MXU peak and the Atlas-active window'),
        dict(name='kernel_utilization_resident', family='compute', scope='kernel', unit='ratio', scopes=('kernel',),
             formula='W_model_atlas / (P_mxu2 * C_kernel), only when resident (no DMA command, beat or IMEM load in '
                     'the window) and W_model_host = 0',
             inputs=['W_model_atlas', 'W_model_host', 'P_mxu2', 'C_kernel', 'resident'],
             fn=lambda c: _ratio(c['W_model_atlas'], c['P_mxu2'] * c['C_kernel'])
             if c['resident'] and not c['W_model_host'] else None,
             none='the window has DMA commands, DMA beats or IMEM loads (operands not resident in VMEM: see '
                  'kernel_utilization_streamed), or host MACs (not a kernel window)',
             describe='Data-resident compute utilization of one kernel window: operands preloaded in VMEM, checked '
                      'by the PMU (no DMA command, beat or IMEM load). Kernel scope only'),
        dict(name='kernel_utilization_resident.one_mxu', family='compute', scope='kernel', unit='ratio',
             scopes=('kernel',),
             formula='W_model.mxuN / (P_mxu1 * C_kernel), resident and exactly one MXU used',
             inputs=ONE_MXU + ['C_kernel', 'resident'],
             fn=lambda c: _one_mxu_kernel(c, True),
             none='needs a resident window that uses exactly one MXU',
             describe='kernel_utilization_resident of the one MXU the kernel uses, against that MXU\'s peak'),
        dict(name='kernel_utilization_streamed', family='compute', scope='kernel', unit='ratio', scopes=('kernel',),
             formula='W_model_atlas / (P_mxu2 * C_kernel), only when not resident and W_model_host = 0',
             inputs=['W_model_atlas', 'W_model_host', 'P_mxu2', 'C_kernel', 'resident'],
             fn=lambda c: _ratio(c['W_model_atlas'],
                                 c['P_mxu2'] * c['C_kernel']) if not c['resident'] and not c['W_model_host'] else None,
             none='the window has no DMA and no IMEM load (operands resident: see kernel_utilization_resident), or '
                  'host MACs (not a kernel window)',
             describe='A kernel whose operands stream from DRAM inside its own window: its MACs over peak and its '
                      'window (C_kernel = pmu.core.run_cycles of its one device call), DMA included. Kernel scope '
                      'only'),
        dict(name='kernel_utilization_streamed.one_mxu', family='compute', scope='kernel', unit='ratio',
             scopes=('kernel',),
             formula='W_model.mxuN / (P_mxu1 * C_kernel), not resident and exactly one MXU used',
             inputs=ONE_MXU + ['C_kernel', 'resident'],
             fn=lambda c: _one_mxu_kernel(c, False),
             none='needs a streamed window that uses exactly one MXU',
             describe='kernel_utilization_streamed of the one MXU the kernel uses, against that MXU\'s peak'),
        dict(name='achieved_flops_per_cycle', family='compute', scope='system', unit='FLOP/cycle',
             formula='2 * W_model / C_run',
             inputs=['W_model', 'C_run'], fn=lambda c: _ratio(2 * c['W_model'],
                                                              c['C_run']), describe='Model FLOPs per cycle'),
        dict(name='achieved_flops_per_s', family='compute', scope='system', unit='FLOP/s',
             formula='2 * W_model * f / C_run',
             inputs=['W_model', 'C_run', 'f'], fn=lambda c: _ratio(2 * c['W_model'] * c['f'],
                                                                   c['C_run']), describe='Model FLOPs per second'),
        dict(name='runtime_s', family='compute', scope='system', unit='s', formula='C_run / f', inputs=['C_run', 'f'],
             fn=lambda c: _ratio(c['C_run'], c['f']), describe='Window length in seconds'),
        dict(name='host_mac_share', family='compute', scope='system', unit='ratio', formula='W_model_host / W_model',
             inputs=['W_model_host', 'W_model'], fn=lambda c: _ratio(c['W_model_host'], c['W_model']),
             describe='Share of model MACs executed on the host CPU instead of the MXUs'),
        dict(name='atlas_enabled', family='compute', scope='system', unit='ratio',
             formula='C_atlas / C_run = pmu.core.run_cycles / C_run',
             inputs=['C_atlas', 'C_run'], fn=lambda c: _ratio(c['C_atlas'], c['C_run']),
             describe='Fraction of the window Atlas execution is enabled (execRun); the rest is host-only time. Not '
                      'busy: see core.dma_fence_stall'),
        dict(name='attainable_utilization', family='compute', scope='system', unit='ratio',
             formula='W_model / (P_mxu2 * T_sol_overlap), T_sol_overlap = max(W_padded / P_mxu2, T_vpu, T_lsu, '
                     'Q_compulsory / B_sustained); a resident kernel drops '
                     'the DRAM term', inputs=['W_model', 'P_mxu2',
                                              'T_sol_overlap'], fn=lambda c: _ratio(c['W_model'],
                                                                                    c['P_mxu2'] * c['T_sol_overlap']),
             describe='Highest utilization any schedule can reach given tile padding, VPU work, the LSU and the '
                      'sustained DRAM bandwidth with compulsory traffic (an upper bound)'),
        dict(name='utilization_vmem_estimate', family='compute', scope='system', unit='ratio',
             formula='W_model / (P_mxu2 * T_sol_vmem_estimate), T_sol_vmem_estimate = max(W_padded / P_mxu2, T_vpu, '
                     'T_lsu, Q_vmem_estimate / B_sustained)',
             inputs=['W_model', 'P_mxu2', 'T_sol_vmem_estimate'], fn=lambda c: _ratio(c['W_model'],
                                                                                      c['P_mxu2'] * c['T_sol_vmem_estimate']),
             describe='The same with the VMEM schedule estimate as traffic: what the modelled layer-fused schedule '
                      'would reach. Not a bound (a tiled schedule can beat Q_vmem_estimate)'),
        dict(name='roofline_efficiency', family='compute', scope='system', unit='ratio', window_by_scope=True,
             formula='T_sol_overlap / C_run (T_sol_overlap / C_kernel in kernel scope)', inputs=['T_sol_overlap',
                                                                                                 'C_run'],
             fn=lambda c: _ratio(c['T_sol_overlap'], c['C_run']),
             describe='Fraction of the attainable utilization reached: mfu / attainable_utilization over C_run, the '
                      'kernel utilization over attainable over C_kernel'),
    ]


def _family_vpu():
    return [
        dict(name='vpu.utilization_model', family='vpu', scope='vpu', unit='ratio',
             formula='(V_model_atlas.1 / P_vpu + V_model_atlas.2 / P_vpu2 + V_model_atlas.r / P_vpu_red) / C_run',
             inputs=V_ATLAS + VPU_PEAKS + ['C_run'], fn=lambda c: _ratio(_atlas_vpu(c), c['C_run']),
             describe='Model element ops the device executed, at the VPU peak of their class, over the window. '
                      'Ops the host ran do not count (see vpu.host_op_share)'),
        dict(name='vpu.utilization_executed', family='vpu', scope='vpu', unit='ratio',
             formula='(V_executed.1 / P_vpu + V_executed.2 / P_vpu2 + V_executed.r / P_vpu_red) / C_run',
             inputs=V_EXECUTED + VPU_PEAKS + ['C_run'], fn=lambda c: _ratio(_executed_vpu(c), c['C_run']),
             describe='Element ops the compiled program executes on the VPU (1024 per instruction, padding included), '
                      'at peak, over the window'),
        dict(name='vpu.model_ops_at_peak', family='vpu', scope='workload', unit='ratio',
             formula='(V_model_1 / P_vpu + V_model_2 / P_vpu2 + V_model_r / P_vpu_red) / C_run',
             inputs=V_GRAPH + VPU_PEAKS + ['C_run'],
             fn=lambda c: _ratio(vpu_cycles(c), c['C_run']),
             describe='Time all the graph\'s element ops would take on the VPU at peak, wherever they ran, over the '
                      'window (the VPU term of T_sol). Not device utilization'),
        dict(name='vpu.host_op_share', family='vpu', scope='workload', unit='ratio',
             formula='V_model_host / (V_model_1 + V_model_2 + V_model_r)',
             inputs=['V_model_host'] + V_GRAPH, fn=lambda c: _ratio(c['V_model_host'],
                                                                    c['V_model_1'] + c['V_model_2'] + c['V_model_r']),
             describe='Share of the graph\'s element ops the host ran instead of the VPU'),
        dict(name='vpu.busy', family='vpu', scope='vpu', unit='ratio', formula='pmu.vpu.active_cycles / C_run',
             inputs=['pmu.vpu.active_cycles', 'C_run'], fn=lambda c: _ratio(c['pmu.vpu.active_cycles'], c['C_run']),
             describe='Fraction of the window the VPU is busy (either issue slot holds an op)'),
        dict(name='vpu.model_per_busy', family='vpu', scope='vpu', unit='ratio',
             formula='(V_model_atlas.1 / P_vpu + V_model_atlas.2 / P_vpu2 + V_model_atlas.r / P_vpu_red) / '
                     'pmu.vpu.active_cycles',
             inputs=V_ATLAS + VPU_PEAKS + ['pmu.vpu.active_cycles'],
             fn=lambda c: _ratio(_atlas_vpu(c), c['pmu.vpu.active_cycles']),
             none='the VPU was never busy in the window',
             describe='vpu.utilization_model / vpu.busy. vpu.busy is the OR of the two slots, so a stream of '
                      'one-slot ops that never pairs reads at most 50 %'),
        dict(name='vpu.executed_per_busy', family='vpu', scope='vpu', unit='ratio',
             formula='(V_executed.1 / P_vpu + V_executed.2 / P_vpu2 + V_executed.r / P_vpu_red) / '
                     'pmu.vpu.active_cycles',
             inputs=V_EXECUTED + VPU_PEAKS + ['pmu.vpu.active_cycles'],
             fn=lambda c: _ratio(_executed_vpu(c), c['pmu.vpu.active_cycles']),
             none='the VPU was never busy in the window',
             describe='vpu.utilization_executed / vpu.busy (one-slot streams cap it at 50 %)'),
        dict(name='vpu.commands', family='vpu', scope='vpu', unit='count', formula='pmu.vpu.commands',
             inputs=['pmu.vpu.commands'], fn=lambda c: c['pmu.vpu.commands'], describe='VPU commands issued'),
        dict(name='vpu.ops_per_command', family='vpu', scope='vpu', unit='op',
             formula='(V_model_atlas.1 + V_model_atlas.2 + V_model_atlas.r) / pmu.vpu.commands',
             inputs=V_ATLAS + ['pmu.vpu.commands'],
             fn=lambda c: _ratio(c['V_model_atlas.1'] + c['V_model_atlas.2'] + c['V_model_atlas.r'],
                                 c['pmu.vpu.commands']),
             none='no VPU command in the window',
             describe='Device model element ops per VPU command (1024 per command at full tile occupancy)'),
        dict(name='xlu.busy', family='xlu', scope='xlu', unit='ratio', formula='pmu.xlu.active_cycles / C_run',
             inputs=['pmu.xlu.active_cycles', 'C_run'], fn=lambda c: _ratio(c['pmu.xlu.active_cycles'], c['C_run']),
             describe='Fraction of the window the transpose unit is busy'),
        dict(name='xlu.utilization_executed', family='xlu', scope='xlu', unit='ratio',
             formula='pmu.xlu.commands * T_xlu / C_run',
             inputs=['pmu.xlu.commands', 'T_xlu', 'C_run'], fn=lambda c: _ratio(c['pmu.xlu.commands'] * c['T_xlu'],
                                                                                c['C_run']),
             describe='Transposes at the XLU\'s issue interval (one per T_xlu = 66 cycles) over the window. Busy is 65 '
                      'cycles per transpose, so this can exceed xlu.busy by 66/65 (checked)'),
        dict(name='xlu.commands', family='xlu', scope='xlu', unit='count', formula='pmu.xlu.commands',
             inputs=['pmu.xlu.commands'], fn=lambda c: c['pmu.xlu.commands'], describe='Transposes issued'),
        dict(name='xlu.rows_per_command', family='xlu', scope='xlu', unit='row', none='no transpose in the window',
             formula='pmu.xlu.mreg_write_rows / pmu.xlu.commands', inputs=['pmu.xlu.mreg_write_rows',
                                                                           'pmu.xlu.commands'],
             fn=lambda c: _ratio(c['pmu.xlu.mreg_write_rows'], c['pmu.xlu.commands']),
             describe='MREG rows written per transpose'),
    ]


def _family_dma():
    out = [
        dict(name='dma.bytes', family='dma', scope='dma', unit='B', formula='pmu.dma.read.bytes_completed + '
             'pmu.dma.write.bytes_completed', inputs=DMA_BYTES, fn=_dma_bytes,
             describe='Measured Atlas DMA traffic of the window (Q_pmu); host traffic on the same link is not '
                      'in it'),
        dict(name='dma.bandwidth', family='dma', scope='dma', unit='B/cycle', formula='dma.bytes / C_run',
             inputs=DMA_BYTES + ['C_run'], fn=lambda c: _ratio(_dma_bytes(c), c['C_run']),
             describe='Achieved Atlas DMA bandwidth over the whole window'),
        dict(name='dma.bandwidth_active', family='dma', scope='dma', unit='B/cycle',
             formula='dma.bytes / pmu.dma.active_cycles',
             inputs=DMA_BYTES + ['pmu.dma.active_cycles'], fn=lambda c: _ratio(_dma_bytes(c),
                                                                               c['pmu.dma.active_cycles']),
             describe='Achieved Atlas DMA bandwidth while at least one DMA command is live'),
        dict(name='dma.bandwidth_s', family='dma', scope='dma', unit='B/s', formula='dma.bytes * f / C_run',
             inputs=DMA_BYTES + ['C_run', 'f'], fn=lambda c: _ratio(_dma_bytes(c) * c['f'], c['C_run']),
             describe='Achieved Atlas DMA bandwidth in bytes per second'),
        dict(name='dma.bytes_per_command', family='dma', scope='dma', unit='B', formula='dma.bytes / pmu.dma.commands',
             inputs=DMA_BYTES + ['pmu.dma.commands'], fn=lambda c: _ratio(_dma_bytes(c), c['pmu.dma.commands']),
             describe='Mean DMA transfer size'),
        dict(name='dma.mean_inflight_beats', family='dma', scope='dma', unit='beat',
             formula='pmu.dma.response_wait_beat_cycles / pmu.dma.outstanding_cycles',
             inputs=['pmu.dma.response_wait_beat_cycles', 'pmu.dma.outstanding_cycles'],
             fn=lambda c: _ratio(c['pmu.dma.response_wait_beat_cycles'], c['pmu.dma.outstanding_cycles']),
             describe='Mean beats awaiting a response while any is outstanding. It counts requests queued in the '
                      'fabric too, so do not compare it with the 4 broadcast-hub trackers'),
        dict(name='dma.bandwidth_outstanding', family='dma', scope='dma', unit='B/cycle',
             formula='dma.bytes / pmu.dma.outstanding_cycles', inputs=DMA_BYTES + ['pmu.dma.outstanding_cycles'],
             fn=lambda c: _ratio(_dma_bytes(c), c['pmu.dma.outstanding_cycles']),
             describe='Achieved Atlas DMA bandwidth while at least one beat is outstanding. Little\'s law gives the '
                      'same number from the PMU (an identity, checked by pmu.check_counters), so it is not a second '
                      'metric'),
        dict(name='dma.concurrency_ceiling', family='dma', scope='dma', unit='B/cycle',
             formula='N_hub * beat / L_unloaded_read', inputs=['N_hub', 'beat', 'L_unloaded_read'],
             fn=lambda c: _ratio(c['N_hub'] * c['beat'], c['L_unloaded_read']),
             describe='The read rate the coherence hub\'s trackers allow at the unloaded round trip (Little\'s law), '
                      'one beat per 64 B line; sequential beats share a line and the hub serializes them (DMA probe '
                      'D3). The latency the PMU measures in a run is queueing in front of the hub, so it is not used'),
        dict(name='dma.request_backpressure_share', family='dma', scope='dma', unit='ratio',
             formula='pmu.dma.request_backpressure_cycles / pmu.dma.active_cycles',
             inputs=['pmu.dma.request_backpressure_cycles', 'pmu.dma.active_cycles'],
             fn=lambda c: _ratio(c['pmu.dma.request_backpressure_cycles'], c['pmu.dma.active_cycles']),
             none='no DMA command was live in the window',
             describe='Share of DMA-active cycles the memory path refuses a ready request (TileLink A valid, not '
                      'ready): how much of the DMA time is spent waiting to issue'),
        dict(name='dma.write.inflight_share', family='dma', scope='dma.write', unit='ratio',
             formula='pmu.dma.write.latency_cycles_sum / (pmu.dma.read.latency_cycles_sum + '
                     'pmu.dma.write.latency_cycles_sum)',
             inputs=['pmu.dma.read.latency_cycles_sum', 'pmu.dma.write.latency_cycles_sum'],
             fn=lambda c: _ratio(c['pmu.dma.write.latency_cycles_sum'],
                                 c['pmu.dma.read.latency_cycles_sum'] + c['pmu.dma.write.latency_cycles_sum']),
             describe='Writes\' share of the in-flight beat-cycles (equal to the response-wait integral, an identity). '
                      'The RTL has no per-direction busy counter; this is the closest per-direction occupancy'),
        dict(name='dma.link_in.atlas_occupancy', family='dma', scope='dma', unit='ratio',
             formula='link.ratio * (link.msg * pmu.dma.read.transactions_completed + link.hdr * '
                     'pmu.dma.write.transactions_completed) / C_run',
             inputs=DMA_TRANSACTIONS + LINK + ['C_run'], fn=lambda c: _ratio(_link(c, 'in'), c['C_run']),
             describe='Fraction of the window the inbound serial-link direction carries Atlas DMA: read data (30 link '
                      'cycles per 32 B) and write acknowledgements (6). Host traffic on the link is unmeasured'),
        dict(name='dma.link_out.atlas_occupancy', family='dma', scope='dma', unit='ratio',
             formula='link.ratio * (link.msg * pmu.dma.write.transactions_completed + link.hdr * '
                     'pmu.dma.read.transactions_completed) / C_run',
             inputs=DMA_TRANSACTIONS + LINK + ['C_run'], fn=lambda c: _ratio(_link(c, 'out'), c['C_run']),
             describe='Fraction of the window the outbound direction carries Atlas DMA: write data and read requests'),
        dict(name='dma.link_occupancy', family='dma', scope='dma', unit='ratio',
             formula='max(link in, link out) / C_run', inputs=DMA_TRANSACTIONS + LINK + ['C_run'],
             fn=lambda c: _ratio(max(_link(c, 'in'), _link(c, 'out')), c['C_run']),
             describe='Atlas DMA\'s occupancy of the busier serial-link direction: the DMA engine\'s utilization '
                      'of the link (both directions as one engine; the RTL has no per-direction busy counter)'),
        dict(name='dma.link_occupancy_per_busy', family='dma', scope='dma', unit='ratio',
             formula='max(link in, link out) / pmu.dma.active_cycles',
             inputs=DMA_TRANSACTIONS + LINK + ['pmu.dma.active_cycles'],
             fn=lambda c: _ratio(max(_link(c, 'in'), _link(c, 'out')), c['pmu.dma.active_cycles']),
             none='no DMA command was live in the window',
             describe='dma.link_occupancy / dma.busy: link occupancy per DMA-active cycle, the one combined DMA '
                      'efficiency (replaces dma.read and dma.write efficiency_while_active, which divided each '
                      'direction by the combined busy counter)'),
    ]
    for name, desc in (('active_cycles', 'at least one DMA command live (any channel): busy'),
                       ('outstanding_cycles', 'at least one beat outstanding'),
                       ('saturated_cycles', 'DMA at its in-flight limit'),
                       ('limit_blocked_cycles', 'a ready request blocked by the in-flight limit'),
                       ('vmem_stall_cycles', 'DMA stalled by VMEM'),
                       ('request_backpressure_cycles',
                        'TileLink A valid but not ready (the memory path refuses requests)'),
                       ('fence_wait_cycles', 'the scalar core waits on a DMA fence')):
        key = {'active_cycles': 'busy'}.get(name, name.removesuffix('_cycles'))
        out.append(dict(name=f'dma.{key}', family='dma', scope='dma', unit='ratio', formula=f'pmu.dma.{name} / C_run',
                        inputs=[f'pmu.dma.{name}', 'C_run'], fn=lambda c, n=name: _ratio(c[f'pmu.dma.{n}'], c['C_run']),
                        describe=f'Fraction of the window with {desc}'))
    for d in ('read', 'write'):
        out += [
            dict(name=f'dma.{d}.bytes', family='dma', scope=f'dma.{d}', unit='B',
                 formula=f'pmu.dma.{d}.bytes_completed',
                 inputs=[f'pmu.dma.{d}.bytes_completed'], fn=lambda c, d=d: c[f'pmu.dma.{d}.bytes_completed'],
                 describe=f'Atlas DMA {d} bytes'),
            dict(name=f'dma.{d}.bandwidth', family='dma', scope=f'dma.{d}', unit='B/cycle',
                 formula=f'pmu.dma.{d}.bytes_completed / C_run', inputs=[f'pmu.dma.{d}.bytes_completed', 'C_run'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.bytes_completed'], c['C_run']),
                 describe=f'Atlas DMA {d} bandwidth over the window'),
            dict(name=f'dma.{d}.atlas_link_share', family='dma', scope=f'dma.{d}', unit='ratio',
                 formula=f'pmu.dma.{d}.bytes_completed / (C_run * B_link_raw)', inputs=[f'pmu.dma.{d}.bytes_completed',
                                                                                        'C_run', 'B_link_raw'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.bytes_completed'], c['C_run'] * c['B_link_raw']),
                 describe=f'Atlas {d} payload over the raw serial-TL bit rate of its direction; host traffic is '
                          f'unmeasured'),
            dict(name=f'dma.{d}.payload_vs_stream_ceiling', family='dma', scope=f'dma.{d}', unit='ratio',
                 formula=f'pmu.dma.{d}.bytes_completed / (C_run * B_link_framed_{d})',
                 inputs=[f'pmu.dma.{d}.bytes_completed', 'C_run', f'B_link_framed_{d}'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.bytes_completed'], c['C_run'] * c[f'B_link_framed_{d}']),
                 describe=f'Atlas {d} payload over the framed link rate of a pure {d} stream; not a link utilization '
                          f'(requests and acknowledgements cross the other direction, host traffic is unmeasured)'),
            dict(name=f'dma.{d}.mean_latency', family='dma', scope=f'dma.{d}', unit='cycles',
                 formula=f'pmu.dma.{d}.latency_cycles_sum / pmu.dma.{d}.transactions_completed',
                 inputs=[f'pmu.dma.{d}.latency_cycles_sum', f'pmu.dma.{d}.transactions_completed'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.latency_cycles_sum'],
                                          c[f'pmu.dma.{d}.transactions_completed']),
                 describe=f'Mean TileLink A-fire to D-fire latency of a 32 B {d} at the DMA port, loaded: queueing in '
                          'front of the coherence hub included (not the unloaded round trip)'),
            dict(name=f'dma.{d}.mean_response_latency', family='dma', scope=f'dma.{d}', unit='cycles',
                 formula=f'pmu.dma.{d}.response_latency_cycles_sum / pmu.dma.{d}.transactions_completed',
                 inputs=[f'pmu.dma.{d}.response_latency_cycles_sum', f'pmu.dma.{d}.transactions_completed'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.response_latency_cycles_sum'],
                                          c[f'pmu.dma.{d}.transactions_completed']),
                 describe=f'Mean A-fire to first D-valid latency of a {d}'),
            dict(name=f'dma.{d}.latency_histogram', family='dma', scope=f'dma.{d}', unit='count',
                 formula=f'pmu.dma.{d}.latency_<bucket>', inputs=[f'pmu.dma.{d}.latency_0_15'],
                 fn=lambda c, d=d: c['histogram'](d), describe=f'Completed {d}s per latency bucket (cycles)'),
            dict(name=f'dma.{d}.latency_share_1024_plus', family='dma', scope=f'dma.{d}', unit='ratio',
                 formula=f'pmu.dma.{d}.latency_1024_plus / pmu.dma.{d}.transactions_completed',
                 inputs=[f'pmu.dma.{d}.latency_1024_plus', f'pmu.dma.{d}.transactions_completed'],
                 fn=lambda c, d=d: _ratio(c[f'pmu.dma.{d}.latency_1024_plus'],
                                          c[f'pmu.dma.{d}.transactions_completed']),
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
             formula='line * (pmu.lsu.vload_lines_issued + pmu.lsu.vstore_lines_written)',
             inputs=['line', 'pmu.lsu.vload_lines_issued', 'pmu.lsu.vstore_lines_written'],
             fn=lambda c: c['line'] * (c['pmu.lsu.vload_lines_issued'] + c['pmu.lsu.vstore_lines_written']),
             describe='VMEM bytes moved by VLOAD and VSTORE (compute-side on-chip traffic)'),
        dict(name='vmem.lsu_utilization', family='vmem', scope='vmem', unit='ratio',
             formula='vmem.lsu_bytes / (C_run * B_vmem)',
             inputs=['line', 'pmu.lsu.vload_lines_issued', 'pmu.lsu.vstore_lines_written', 'C_run', 'B_vmem'],
             fn=lambda c: _ratio(c['line'] * (c['pmu.lsu.vload_lines_issued'] + c['pmu.lsu.vstore_lines_written']),
                                 c['C_run'] * c['B_vmem']),
             describe='On-chip VMEM traffic over the LSU roof (both paths)'),
        dict(name='vmem.port_utilization', family='vmem', scope='vmem', unit='ratio',
             formula='sum_b (read_b + write_b) / (N_banks.vmem * C_run)',
             inputs=['pmu.vmem.bank_00.read_cycles', 'N_banks.vmem', 'C_run'],
             fn=lambda c: _ratio(c['bank_sum']('vmem', 'read_cycles') + c['bank_sum']('vmem', 'write_cycles'),
                                 c['N_banks.vmem'] * c['C_run']),
             describe='VMEM SRAM port use: line accesses over one 1RW port per bank per cycle. Bank counters are gated '
                      'by execRun; the reads and writes include scalar loads and stores and host TileLink accesses'),
        dict(name='vmem.banks_used', family='vmem', scope='vmem', unit='count',
             formula='banks with any read or write', inputs=['pmu.vmem.bank_00.read_cycles', 'N_banks.vmem'],
             fn=lambda c: c['banks_used']('vmem', c['N_banks.vmem']),
             describe='VMEM banks the window touched; with no contention, using few banks costs nothing'),
        dict(name='vmem.max_bank_share', family='vmem', scope='vmem', unit='ratio',
             formula='max_b(read_b + write_b) / sum_b(read_b + write_b), only with contention',
             inputs=['pmu.vmem.bank_00.read_cycles', 'pmu.vmem.bank_00.contended_cycles', 'N_banks.vmem'],
             fn=lambda c: c['max_share']('vmem', c['N_banks.vmem'], ('contended_cycles',)),
             none='no VMEM bank contention in the window: how accesses spread over banks costs nothing',
             describe='Busiest VMEM bank\'s share of accesses, shown only when banks contend'),
        dict(name='vmem.contended', family='vmem', scope='vmem', unit='ratio',
             formula='sum_b contended_b / sum_b (read_b + write_b)',
             inputs=['pmu.vmem.bank_00.contended_cycles', 'N_banks.vmem'],
             fn=lambda c: c['conflicts']('vmem', c['N_banks.vmem'], ('contended_cycles',)),
             describe='VMEM bank conflict rate; it mixes legal DMA and host waits with illegal LSU-LSU conflicts '
                      '(see vmem.unexplained_contention)'),
        dict(name='vmem.unexplained_contention', family='vmem', scope='vmem', unit='cycles', bounded=False,
             formula='sum_b contended_b - pmu.dma.vmem_stall_cycles',
             inputs=['pmu.vmem.bank_00.contended_cycles', 'pmu.dma.vmem_stall_cycles'],
             fn=lambda c: c['bank_sum']('vmem', 'contended_cycles') - c['pmu.dma.vmem_stall_cycles'],
             describe='VMEM contention the DMA stalls do not explain: an LSU-LSU conflict (illegal), a scalar or '
                      'host access. 0 on every recorded TinyLlama and kernel run; a note, not an identity'),
        dict(name='mreg.banks_used', family='mreg', scope='mreg', unit='count',
             formula='banks with any read or write', inputs=['pmu.mreg.bank_00.read_cycles', 'N_banks.mreg'],
             fn=lambda c: c['banks_used']('mreg', c['N_banks.mreg']),
             describe='MREG banks the window touched'),
        dict(name='mreg.max_bank_share', family='mreg', scope='mreg', unit='ratio',
             formula='max_b(read_b + write_b) / sum_b(read_b + write_b), only with contention',
             inputs=['pmu.mreg.bank_00.read_cycles', 'pmu.mreg.bank_00.read_contended_cycles', 'N_banks.mreg'],
             fn=lambda c: c['max_share']('mreg', c['N_banks.mreg'], ('read_contended_cycles',
                                                                     'write_contended_cycles')),
             none='no MREG bank contention in the window',
             describe='Busiest MREG bank\'s share of accesses, shown only '
             'when banks contend'),
        dict(name='mreg.conflict_cycles', family='mreg', scope='mreg', unit='cycles', bounded=False,
             formula='sum_b (read_contended_b + write_contended_b)', inputs=['pmu.mreg.bank_00.read_contended_cycles'],
             fn=lambda c: c['bank_sum']('mreg', 'read_contended_cycles') + c['bank_sum']('mreg',
                                                                                         'write_contended_cycles'),
             describe='Error flag, 0 on a correct run: an MREG bank conflict is asserted illegal and the losing '
                      'port\'s access is lost (replaces mreg.conflict_rate)'),
        dict(name='lsu.vload.busy', family='lsu', scope='lsu.vload', unit='ratio',
             formula='pmu.lsu.vload_active_cycles / C_run',
             inputs=['pmu.lsu.vload_active_cycles', 'C_run'], fn=lambda c: _ratio(c['pmu.lsu.vload_active_cycles'],
                                                                                  c['C_run']),
             describe='Fraction of the window the VLOAD path is busy (occupancy: 34 cycles per command)'),
        dict(name='lsu.vstore.busy', family='lsu', scope='lsu.vstore', unit='ratio',
             formula='pmu.lsu.vstore_active_cycles / C_run',
             inputs=['pmu.lsu.vstore_active_cycles', 'C_run'], fn=lambda c: _ratio(c['pmu.lsu.vstore_active_cycles'],
                                                                                   c['C_run']),
             describe='Fraction of the window the VSTORE path is busy (34 cycles per command)'),
        dict(name='lsu.vload.utilization_executed', family='lsu', scope='lsu.vload', unit='ratio',
             formula='pmu.lsu.vload_commands * T_lsu / C_run', inputs=['pmu.lsu.vload_commands', 'T_lsu', 'C_run'],
             fn=lambda c: _ratio(c['pmu.lsu.vload_commands'] * c['T_lsu'], c['C_run']),
             describe='VLOADs at the issue contract (one 1 KiB command per T_lsu = 35 cycles; the hardware accepts at '
                      '34) over the window. Busy is 34 cycles per command, so this can exceed lsu.vload.busy by 35/34 '
                      '(checked)'),
        dict(name='lsu.vstore.utilization_executed', family='lsu', scope='lsu.vstore', unit='ratio',
             formula='pmu.lsu.vstore_commands * T_vstore / C_run', inputs=['pmu.lsu.vstore_commands', 'T_vstore',
                                                                           'C_run'],
             fn=lambda c: _ratio(c['pmu.lsu.vstore_commands'] * c['T_vstore'], c['C_run']),
             describe='VSTOREs at the issue contract (one per T_vstore = 35 cycles) over the window'),
        dict(name='lsu.vload_bandwidth_active', family='lsu', scope='lsu.vload', unit='B/cycle',
             formula='line * pmu.lsu.vload_lines_issued / pmu.lsu.vload_active_cycles',
             inputs=['line', 'pmu.lsu.vload_lines_issued', 'pmu.lsu.vload_active_cycles'],
             fn=lambda c: _ratio(c['line'] * c['pmu.lsu.vload_lines_issued'], c['pmu.lsu.vload_active_cycles']),
             describe='VLOAD bytes per busy cycle (1 KiB / 34 = 30.1 B/cycle at most). Busy is 34 cycles and the '
                      'throughput roof 1 KiB per 35, so compare lsu.vload.utilization_executed with 1, not this with '
                      'the roof'),
        dict(name='lsu.vstore_bandwidth_active', family='lsu', scope='lsu.vstore', unit='B/cycle',
             formula='line * pmu.lsu.vstore_lines_written / pmu.lsu.vstore_active_cycles',
             inputs=['line', 'pmu.lsu.vstore_lines_written', 'pmu.lsu.vstore_active_cycles'],
             fn=lambda c: _ratio(c['line'] * c['pmu.lsu.vstore_lines_written'], c['pmu.lsu.vstore_active_cycles']),
             describe='VSTORE bytes per busy cycle (at most 1 KiB / 34)'),
        dict(name='lsu.scalar.busy', family='lsu', scope='lsu.scalar', unit='ratio',
             formula='pmu.lsu.scalar_busy_cycles / C_run',
             inputs=['pmu.lsu.scalar_busy_cycles', 'C_run'], fn=lambda c: _ratio(c['pmu.lsu.scalar_busy_cycles'],
                                                                                 c['C_run']),
             describe='Fraction of the window a scalar load is in flight'),
        dict(name='core.issue_utilization', family='core', scope='core', unit='ratio',
             formula='pmu.core.instructions_retired / C_run', inputs=['pmu.core.instructions_retired', 'C_run'],
             fn=lambda c: _ratio(c['pmu.core.instructions_retired'], c['C_run']),
             describe='Atlas scalar-core instructions per window cycle; the core retires at most one per cycle '
                      '(ScalarCore inst_retire = s1_fire). The counter is always on, unlike the execRun-gated event '
                      'counters'),
        dict(name='core.ipc', family='core', scope='core', unit='instr/cycle',
             formula='pmu.core.instructions_retired / C_atlas', inputs=['pmu.core.instructions_retired', 'C_atlas'],
             fn=lambda c: _ratio(c['pmu.core.instructions_retired'], c['C_atlas']),
             describe='Atlas scalar-core instructions per enabled cycle'),
        dict(name='core.dma_fence_stall', family='core', scope='core', unit='ratio',
             formula='pmu.dma.fence_wait_cycles / C_atlas', inputs=['pmu.dma.fence_wait_cycles', 'C_atlas'],
             fn=lambda c: _ratio(c['pmu.dma.fence_wait_cycles'], c['C_atlas']),
             none='Atlas never ran in the window',
             describe='Share of Atlas-enabled cycles the scalar core waits on a DMA fence (DMA_WAIT with a live '
                      'command): the core\'s first stall cause'),
        dict(name='core.executing', family='core', scope='core', unit='ratio',
             formula='(C_atlas - pmu.dma.fence_wait_cycles) / C_run', inputs=['C_atlas', 'pmu.dma.fence_wait_cycles',
                                                                              'C_run'],
             fn=lambda c: _ratio(c['C_atlas'] - c['pmu.dma.fence_wait_cycles'], c['C_run']),
             describe='Fraction of the window Atlas is enabled and not waiting on a DMA fence'),
        dict(name='core.other_stall', family='core', scope='core', unit='ratio',
             formula='(C_atlas - pmu.dma.fence_wait_cycles - pmu.core.instructions_retired) / C_atlas',
             inputs=['C_atlas', 'pmu.dma.fence_wait_cycles', 'pmu.core.instructions_retired'],
             fn=lambda c: _ratio(c['C_atlas'] - c['pmu.dma.fence_wait_cycles'] - c['pmu.core.instructions_retired'],
                                 c['C_atlas']),
             none='Atlas never ran in the window',
             describe='Share of Atlas-enabled cycles neither retiring nor fenced: DELAY, scoreboard and unit-busy '
                      'stalls (not separated by the PMU)'),
        dict(name='imem.not_halted_fraction', family='core', scope='imem', unit='ratio',
             formula='pmu.imem.fetch_cycles / pmu.imem.observation_cycles',
             inputs=['pmu.imem.fetch_cycles', 'pmu.imem.observation_cycles'],
             fn=lambda c: _ratio(c['pmu.imem.fetch_cycles'], c['pmu.imem.observation_cycles']),
             describe='Fraction of the PMU span the scalar core is not halted (fetch enable = !halted, DELAY and '
                      'DMA_WAIT included); not fetch demand'),
        dict(name='imem.host_write_words', family='core', scope='imem', unit='count',
             formula='pmu.imem.host_write_words',
             inputs=['pmu.imem.host_write_words'], fn=lambda c: c['pmu.imem.host_write_words'],
             describe='Instruction words the host wrote into IMEM inside the window. The harness caches programs and '
                      'writes only the words that differ from the loaded image. imem.load_overlap_cycles duplicates '
                      'imem.host_write_words_while_running'),
        dict(name='imem.host_busy', family='core', scope='imem', unit='ratio',
             formula='pmu.imem.host_busy_cycles / C_run',
             inputs=['pmu.imem.host_busy_cycles', 'C_run'], fn=lambda c: _ratio(c['pmu.imem.host_busy_cycles'],
                                                                                c['C_run']),
             describe='Fraction of the window IMEM serves host program loads: the IMEM load cost'),
        dict(name='imem.words_per_launch', family='core', scope='imem', unit='word',
             formula='pmu.imem.host_write_words / launches', inputs=['pmu.imem.host_write_words', 'launches'],
             fn=lambda c: _ratio(c['pmu.imem.host_write_words'], c['launches']),
             describe='Program words written per tile launch (only the words that differ from the loaded image)'),
        dict(name='units.overlap_2plus', family='core', scope='atlas', unit='ratio',
             formula='sim.overlap.units_2plus / C_atlas', inputs=['sim.overlap.units_2plus', 'C_atlas'],
             fn=lambda c: _ratio(c['sim.overlap.units_2plus'], c['C_atlas']),
             describe='Share of the Atlas-active cycles with at least two units busy at once, from npu_model\'s timeline '
                      '(simulated): the PMU counts each unit alone and cannot see overlap'),
        dict(name='units.overlap_3plus', family='core', scope='atlas', unit='ratio',
             formula='sim.overlap.units_3plus / C_atlas', inputs=['sim.overlap.units_3plus', 'C_atlas'],
             fn=lambda c: _ratio(c['sim.overlap.units_3plus'], c['C_atlas']),
             describe='Share of the Atlas-active cycles with at least three units busy at once (npu_model timeline)'),
        dict(name='pmu.window_agreement', family='core', scope='core', unit='ratio', bounded=False,
             formula='pmu.imem.observation_cycles / C_run', inputs=['pmu.imem.observation_cycles', 'C_run'],
             fn=lambda c: _ratio(c['pmu.imem.observation_cycles'], c['C_run']),
             describe='PMU enable span over the host cycle window (just above 1; checked as 0 <= span - C_run < 1024)'),
    ]
    return out


def _family_intensity():
    out = []
    for model, kind in (('compulsory', 'counted'), ('compulsory_per_phase', 'counted'), ('unfused', 'estimated'),
                        ('vmem_estimate', 'estimated')):
        out.append(dict(name=f'OI_{model}', family='intensity', scope='workload', unit='FLOP/B',
                        formula=f'2 * W_model / Q_{model}', inputs=['W_model', f'Q_{model}'],
                        fn=lambda c, m=model: _ratio(2 * c['W_model'], c[f'Q_{m}']),
                        describe=f'Operational intensity against {kind} {model} traffic'))
    out.append(dict(name='OI_per_dispatch', family='intensity', scope='atlas', unit='FLOP/B',
                    formula='2 * W_model_atlas / Q_per_dispatch', inputs=['W_model_atlas', 'Q_per_dispatch'],
                    fn=lambda c: _ratio(2 * c['W_model_atlas'], c['Q_per_dispatch']),
                    describe='Operational intensity of the device (MXU) work against the DMA traffic its placement '
                             'implies: every device call reads its inputs and writes its output once'))
    out.append(dict(name='OI_pmu', family='intensity', scope='atlas', unit='FLOP/B',
                    formula='2 * W_model_atlas / Q_pmu', inputs=['W_model_atlas'] + DMA_BYTES,
                    fn=lambda c: _ratio(2 * c['W_model_atlas'], _dma_bytes(c)),
                    describe='Operational intensity of the device work against the measured Atlas DMA traffic '
                             '(host-executed work and host memory traffic are outside both terms)'))
    out.append(dict(name='OI_pmu_executed', family='intensity', scope='atlas', unit='FLOP/B',
                    formula='2 * W_executed / Q_pmu', inputs=['W_executed'] + DMA_BYTES,
                    fn=lambda c: _ratio(2 * c['W_executed'], _dma_bytes(c)),
                    describe='Executed (padded) FLOP per PMU DMA byte: the operand reuse of the compiled schedule, '
                             'independent of padding. A 32x32x32 FP8 tile matmul that loads both 1 KiB operands and '
                             'stores its 2 KiB BF16 result moves 4 KiB: 16 FLOP/B, as K32 measures'))
    out.append(dict(name='OI_program_executed', family='intensity', scope='atlas', unit='FLOP/B',
                    formula='2 * W_executed / Q_program', inputs=['W_executed', 'Q_program'],
                    fn=lambda c: _ratio(2 * c['W_executed'], c['Q_program']),
                    describe='Executed FLOP per DMA byte of the compiled program, both read from the program (no run '
                             'needed)'))
    out.append(dict(name='traffic.prediction', family='intensity', scope='atlas', unit='ratio', bounded=False,
                    formula='Q_pmu / Q_program', inputs=DMA_BYTES + ['Q_program'],
                    fn=lambda c: _ratio(_dma_bytes(c), c['Q_program']),
                    describe='First factor of traffic.amplification: measured DMA bytes over the bytes the compiled '
                             'program moves; 1 when the run executed that program and nothing else'))
    out.append(dict(name='traffic.partial_sums', family='intensity', scope='atlas', unit='ratio', bounded=False,
                    formula='Q_program / (Q_program - Q_partial_sums)', inputs=['Q_program', 'Q_partial_sums'],
                    fn=lambda c: _ratio(c['Q_program'], c['Q_program'] - c['Q_partial_sums']),
                    describe='Second factor: the program\'s bytes over the same without K-split partial sums (each '
                             'seed a launch reads, and the extra write that stored it)'))
    out.append(dict(name='traffic.rereads', family='intensity', scope='atlas', unit='ratio', bounded=False,
                    formula='(Q_program - Q_partial_sums) / Q_per_dispatch_padded', inputs=['Q_program',
                                                                                            'Q_partial_sums',
                                                                                            'Q_per_dispatch_padded'],
                    fn=lambda c: _ratio(c['Q_program'] - c['Q_partial_sums'], c['Q_per_dispatch_padded']),
                    describe='Third factor: the program\'s bytes without partial sums over the padded operands read '
                             'once. Above 1: operands re-read (each 32-row A tile is reloaded for every output tile); '
                             'below 1: reuse in VMEM'))
    out.append(dict(name='traffic.dma_padding', family='intensity', scope='atlas', unit='ratio', bounded=False,
                    formula='Q_per_dispatch_padded / Q_per_dispatch', inputs=['Q_per_dispatch_padded',
                                                                              'Q_per_dispatch'],
                    fn=lambda c: _ratio(c['Q_per_dispatch_padded'], c['Q_per_dispatch']),
                    describe='Fourth factor: operands and outputs padded to the 32x32 tile over their graph bytes (an '
                             'M = 1 decode row is DMAed as a 32-row tile; scale exponents are not padded)'))
    out.append(dict(name='traffic.amplification', family='intensity', scope='atlas', unit='ratio', bounded=False,
                    formula='Q_pmu / Q_per_dispatch = traffic.prediction * traffic.partial_sums * traffic.rereads * '
                            'traffic.dma_padding',
                    inputs=['Q_per_dispatch'] + DMA_BYTES, fn=lambda c: _ratio(_dma_bytes(c), c['Q_per_dispatch']),
                    describe='Measured Atlas DMA traffic over the traffic the placement implies. Read its three '
                             'factors, not this product, to tell re-reads from padding'))
    return out


CATALOG = _family_compute() + _family_mxu() + _family_vpu() + _family_dma() + _family_memory() + _family_intensity()
FAMILIES = ('compute', 'mxu', 'vpu', 'xlu', 'dma', 'vmem', 'mreg', 'lsu', 'core', 'intensity')
WINDOWS = {'C_kernel': 'C_kernel: kernel window, pmu.core.run_cycles of the one device call',
           'C_atlas': 'C_atlas: Atlas-active window, pmu.core.run_cycles',
           'C_run': 'C_run: host rdcycle span around merlin_deployment_run()'}
def window_of(entry):
    """The window a metric divides by, read from its inputs: C_run, C_kernel or C_atlas (None when it uses no window);
    C_run wins when a metric relates C_atlas to C_run (atlas_enabled, core.executing)."""
    inputs = set(entry['inputs'])
    for symbol in ('C_run', 'C_kernel', 'C_atlas'):
        if symbol in inputs:
            return symbol
    return None


def is_bounded(entry):
    return entry.get('bounded', entry['unit'] == 'ratio')


def markdown():
    """docs/perf/METRICS.md, generated from the catalog."""
    lines = ['# Atlas metric catalog', '',
             'Generated by `atlascc perf platforms --metrics --markdown` from `src/atlascc/perf/catalog.py`. Do not '
             'edit by hand.',
             'Symbols are defined in [METHODOLOGY.md](METHODOLOGY.md#symbols). A metric whose inputs are missing is '
             'reported as `unavailable` with the missing symbol; it is never estimated. A ratio marked bounded above 1 '
             'marks the run `inconsistent`. The window column names what the metric divides by: `C_run` (host rdcycle '
             'span), `C_atlas` (Atlas-active, `pmu.core.run_cycles`) or `C_kernel` (one kernel call). '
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
    return '\n'.join(lines)

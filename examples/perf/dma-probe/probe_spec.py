"""Case table, command traces and DRAM-path models of the TL100 DMA probe (shared by every probe script).

The probe asks one question of the TL100 DRAM path: does the broadcast hub or the serial TileLink limit an
Atlas DMA stream? Every case is one Atlas stream with its own PMU window. The groups:

  d1  isolated 32 B round trips (one command in flight, DMA.WAIT after each), 256 reads and 256 writes at
      sequential addresses and again at a 4 KiB stride: the unloaded latency L. The stream times every transfer
      with the Atlas cycle CSR and stores it to VMEM; the PMU adds its A-to-D latency sum and histogram
  d3  one-beat 32 B commands, 8 in flight (7 for writes), DRAM stride 32 B, 64 B and 4 KiB (the decisive test)
  d2  read, write and mixed at 32 B..4 KiB per command with 1, 2, 4 or 8 commands outstanding (7, not 8, when
      the stream stores: see STORE_SLOTS and check_ring)
      The 4 KiB points with the most outstanding (d2.r.4k.s8, d2.w.4k.s7, d2.m.4k.s7) move 256 KiB: they stand
      in for the first probe's corners, which the TL100 FPGA has measured (run-merlin-tl100-20261204t0026).
  ms  npu_model's Mess points (calibration/dma/programs/perf_dma_probe_<rd>r_<bg>bg_<size>.S): one timed 32 B
      access on channel 0 against background traffic from `bg` channels; feeds fit_dma_probe_curve.py

The two models (`simulate`) run the very command trace a case executes, beat by beat, through the DMA engine's
rules (atlas-npu DMA.scala: in-order issue of one command at a time, one beat per cycle, 64 beats in flight) and
then through one of:

  hub   rocket-chip's broadcast hub (WithBroadcastManager; rocket-chip d4796e78 tilelink/Broadcast.scala): one
        A input in order (lines 240-252), 4 trackers, one operation per 64 B line (lines 429-443), so a beat
        whose line is busy blocks the input until that line's round trip ends; then the serial TileLink.
  link  the serial TileLink alone: TileLink-over-serial framing per direction (30 link cycles for a 32 B data
        message, 6 for a header-only one, at 100 MHz = 5 chip cycles each), no hub limit.

Both take the unloaded round trip L (cycles, per direction) as their only free parameter: the probe measures it
in d1, and split_uart.py uses that measured value. Constants come from the tl100 platform facts (atlascc).
"""

import heapq
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def atlascc_root():
    """atlascc checkout: $ATLASCC, else the tree this example lives in (examples/perf/dma-probe)."""
    if os.environ.get('ATLASCC'):
        return Path(os.environ['ATLASCC']).resolve()
    tree = HERE.parents[2]
    if (tree / 'src' / 'atlascc').is_dir():
        return tree
    raise SystemExit('set ATLASCC to the atlascc checkout (its src/ provides the tl100 platform facts)')


sys.path.insert(0, str(atlascc_root() / 'src'))
from atlascc.perf import platform as plat  # noqa: E402

_TL100 = plat.read('tl100')[0]
FACT = lambda name: plat.value(_TL100, name)  # noqa: E731
CHANNELS = FACT('dma.channels')
BEAT = FACT('dma.beat_bytes')
MAX_TRANSFER = FACT('dma.max_transfer_bytes')
MAX_IN_FLIGHT = FACT('dma.max_in_flight')
VMEM_BYTES = FACT('vmem.bytes')
VMEM_BANK_BYTES = VMEM_BYTES // FACT('vmem.banks')       # block banked: 256 KiB per bank
IMEM_WORDS = FACT('imem.bytes') // 4
CORE_HZ = FACT('clock.core_hz')
LINK_HZ = FACT('clock.serial_tl_hz')
TRACKERS = FACT('coherence.broadcast_trackers')
LINE_BYTES = 64          # WithBroadcastManager cache line (fact coherence.broadcast_trackers: "64 B lines")
CHIP_PER_LINK = CORE_HZ // LINK_HZ                         # 5 chip cycles per serial-TL cycle
_FRAME = FACT('serial_tl.flits_per_beat') * FACT('serial_tl.phits_per_flit')   # link cycles per serial-TL beat
HEADER_LINK = _FRAME                                        # Get or AccessAck: header only
DATA_LINK = (1 + BEAT // FACT('serial_tl.beat_bytes')) * _FRAME                # 32 B Put or AccessAckData
assert abs(BEAT / (DATA_LINK * FACT('serial_tl.phit_bits') // 8) - FACT('serial_tl.read_efficiency')) < 1e-9
# chip cycles a 32 B beat occupies the link (outbound, inbound): reads send a header and get data back
LINK_COST = {'load': (HEADER_LINK * CHIP_PER_LINK, DATA_LINK * CHIP_PER_LINK),
             'store': (DATA_LINK * CHIP_PER_LINK, HEADER_LINK * CHIP_PER_LINK)}
LINK_CAP = BEAT / (DATA_LINK * CHIP_PER_LINK)               # 0.2133 B/cycle per direction
LINK_CAP_MIXED = 2 * BEAT / ((DATA_LINK + HEADER_LINK) * CHIP_PER_LINK)  # 0.3556 B/cycle, 1:1 mix, both directions

# Memory map of the cases (DRAM addresses inside the TL100 deployments' DMA window 0x90000000-0xC0000000)
READ_BASE, WRITE_BASE, MIXED_WRITE_BASE = 0x90000000, 0xA0000000, 0xB0000000
WINDOW, WINDOW_BYTES = 0x90000000, 768 << 20
LOAD_VMEM, STORE_VMEM = 0, VMEM_BANK_BYTES       # bank 0 load destinations, bank 1 store sources
RESULT_VMEM = VMEM_BYTES - 64                    # Mess timing results (two words), end of the last bank
RT_VMEM = VMEM_BYTES - 4096                      # d1 per-transfer round trips (one word each), below them
RT_SAMPLES = 256                                 # isolated transfers per d1 case

# npu_model's Mess program constants (scripts/gen_dma_probe_programs.py)
MESS_BG_BASE, MESS_PROBE_DRAM = 0x90000000, 0x90100000
MESS_PROBE_VMEM, MESS_BG_VMEM = 0, 8192
MESS_REPEATS = 4

SIZE_TAG = {32: '32', 64: '64', 256: '256', 1024: '1k', 4096: '4k'}
DIRS = {'r': 'read', 'w': 'write', 'm': 'mixed'}

# Prior unloaded round trips for the static prediction table (the audit's 0.08-0.16 B/cycle range is 64 B per
# 800..400 cycles); split_uart.py replaces them with the d1 measurement.
PRIOR_LATENCIES = (400, 800)
PESSIMISTIC_RATE = 0.08          # B/cycle, the budget's data rate
PESSIMISTIC_LATENCY = 1023       # cycles, top of the expected d1 bucket, for cases slower than 0.08 B/cycle


def sweep(name, group, direction, size, slots, stride, nbytes):
    """A command loop: `slots` channels in rotation, a channel reused only after DMA.WAIT on it, so at most
    `slots` commands are outstanding. Mixed rounds alternate load and store commands."""
    if direction == 'mixed':
        width = slots * 2 // math.gcd(slots, 2)               # a whole number of load/store pairs per round
        roles = [('load' if p % 2 == 0 else 'store') for p in range(width)]
        channels = [p % slots for p in range(width)]
    else:
        width = slots
        roles = ['load' if direction == 'read' else 'store'] * slots
        channels = list(range(slots))
    rounds = nbytes // (size * width)                         # nbytes is a target: whole rounds only
    if rounds < 1:
        raise ValueError(f'{name}: {nbytes} B is less than one {width}-command round of {size} B')
    loads = [p for p, r in enumerate(roles) if r == 'load']
    stores = [p for p, r in enumerate(roles) if r == 'store']
    bases = {'load': READ_BASE, 'store': MIXED_WRITE_BASE if direction == 'mixed' else WRITE_BASE}
    positions = []
    for p, (ch, role) in enumerate(zip(channels, roles)):
        same = loads if role == 'load' else stores
        k = same.index(p)
        positions.append({'channel': ch, 'dir': role, 'size': size,
                          'vmem': (LOAD_VMEM if role == 'load' else STORE_VMEM) + p * size,
                          'dram': bases[role] + k * stride, 'step': len(same) * stride, 'count': rounds})
    n_load, n_store = rounds * len(loads), rounds * len(stores)
    return {'name': name, 'kind': 'sweep', 'group': group, 'direction': direction, 'size': size, 'slots': slots,
            'stride': stride, 'rounds': rounds, 'positions': positions,
            'read_base': bases['load'] if loads else 0, 'write_base': bases['store'] if stores else 0,
            'load_transfers': n_load, 'store_transfers': n_store,
            'read_bytes': n_load * size, 'write_bytes': n_store * size}


def round_trips(name, direction, stride, count):
    """d1: `count` isolated 32 B transfers on channel 0, each waited for before the next and timed by the stream
    (cycle CSR before the command and after its DMA.WAIT), the times stored to VMEM RT_VMEM + 4 k."""
    case = sweep(name, 'd1', direction, BEAT, 1, stride, count * BEAT)
    case.update(kind='rt', samples=count, marks=[m for k in range(count) for m in (f'rs{k}', f're{k}')])
    return case


def mess(rd, bg, size, probe):
    """npu_model's perf_dma_probe_<rd>r_<bg>bg_<size>[_st]: channels 1..bg re-issue `size` B transfers
    MESS_REPEATS times (the first ceil(rd %) of them load) and channel 0 times one 32 B access after the first
    round. Background DRAM and VMEM are spaced by max(size, 1 KiB), as the original spaces DRAM."""
    spacing = max(size, 1024)
    program = f'perf_dma_probe_{rd}r_{bg}bg_{size}' + ('_st' if probe == 'store' else '')
    if bg:
        name = f'ms.{rd}.{bg}.{SIZE_TAG[size]}'
    else:
        name = 'ms.ld' if probe == 'load' else 'ms.st'
    positions = [{'channel': 0, 'dir': probe, 'size': BEAT, 'vmem': MESS_PROBE_VMEM, 'dram': MESS_PROBE_DRAM,
                  'step': 0, 'count': 1}]
    for ch in range(1, bg + 1):
        role = 'load' if (100 * (ch - 1)) // bg < rd else 'store'
        positions.append({'channel': ch, 'dir': role, 'size': size, 'vmem': MESS_BG_VMEM + spacing * (ch - 1),
                          'dram': MESS_BG_BASE + spacing * (ch - 1), 'step': 0, 'count': MESS_REPEATS})
    rbytes = sum(p['size'] * p['count'] for p in positions if p['dir'] == 'load')
    wbytes = sum(p['size'] * p['count'] for p in positions if p['dir'] == 'store')
    return {'name': name, 'kind': 'mess', 'group': 'ms', 'direction': 'mixed' if rbytes and wbytes else
            ('read' if rbytes else 'write'), 'size': size, 'slots': bg + 1, 'stride': 0, 'rd': rd, 'bg': bg,
            'probe': probe, 'program': program, 'repeats': MESS_REPEATS, 'positions': positions,
            'marks': list(MESS_MARKS),
            'background_bytes': bg * size * MESS_REPEATS,
            'read_base': 0, 'write_base': 0,
            'load_transfers': sum(p['count'] for p in positions if p['dir'] == 'load'),
            'store_transfers': sum(p['count'] for p in positions if p['dir'] == 'store'),
            'read_bytes': rbytes, 'write_bytes': wbytes}


# The Mess points kept: unloaded (load and store probe), then rd {100, 50, 0} x bg {2, 7} x size {256 B, 4 KiB}.
MESS_POINTS = ([(100, 0, 1024, 'load'), (100, 0, 1024, 'store')] +
               [(rd, bg, size, 'load') for rd in (100, 50, 0) for bg in (2, 7) for size in (256, 4096)])


# At most 7 commands outstanding when the stream stores (see check_ring): DMA.scala's VMEM read sequencer
# (`io.vmemRead.valid := slotActive(requestIdx) && currentCmdIsStore && !vmemReadComplete`) does not check
# slotDispatched, so with 8 live commands the issue pointer can wrap onto a dispatched, still-live store and fetch
# its buffer again; those beats then feed the next store command dispatched, possibly in a later launch.
STORE_SLOTS = CHANNELS - 1
SLOTS = {'read': (1, 2, 4, CHANNELS), 'write': (1, 2, 4, STORE_SLOTS), 'mixed': (1, 2, 4, STORE_SLOTS)}


PROFILES = ('tl100', 'sims', 'quick', 'sims-quick')


def cases(profile='tl100'):
    """The probe's cases in run order. `tl100` sizes every point for the FPGA; `sims` keeps every stream shape
    with fewer bytes, for the EE290SimConfig Verilator run. `quick` and `sims-quick` are d1 and d3 alone. Byte
    counts are targets rounded down to whole rounds."""
    if profile not in PROFILES:
        raise ValueError(f'profile {profile!r} is none of {PROFILES}')
    sims = profile.startswith('sims')
    n = 32 if sims else RT_SAMPLES
    out = [round_trips('d1.r', 'read', BEAT, n), round_trips('d1.w', 'write', BEAT, n),
           round_trips('d1.r.4k', 'read', 4096, n), round_trips('d1.w.4k', 'write', 4096, n)]
    for d in ('r', 'w'):
        for stride in (32, 64, 4096):
            out.append(sweep(f'd3.{d}.{SIZE_TAG[stride]}', 'd3', DIRS[d], 32, SLOTS[DIRS[d]][-1], stride,
                             (4 if sims else 64) << 10))
    for d in ('r', 'w', 'm') if not profile.endswith('quick') else ():
        for size in (32, 256, 1024, 4096):
            for slots in SLOTS[DIRS[d]]:
                width = slots * 2 // math.gcd(slots, 2) if d == 'm' else slots
                if sims:
                    nbytes = max(4096, 2 * size * width)
                elif size == 32 and slots == 1:
                    nbytes = 16 << 10
                elif size == MAX_TRANSFER and slots == SLOTS[DIRS[d]][-1]:
                    nbytes = 256 << 10                        # the corners' stand-ins
                else:
                    nbytes = 64 << 10
                out.append(sweep(f'd2.{d}.{SIZE_TAG[size]}.s{slots}', 'd2', DIRS[d], size, slots, size, nbytes))
    if not profile.endswith('quick'):
        out += [mess(*point) for point in MESS_POINTS]
    for index, case in enumerate(out, 1):
        case['index'] = index
    return out


def ops(case):
    """The case's command trace in program order: ('dma', channel, dir, dram, vmem, size), ('wait', channel) and,
    for Mess cases, ('csr', name) where the stream reads the cycle CSR."""
    trace = []
    pos = case['positions']
    if case['kind'] == 'rt':
        p = pos[0]
        for r in range(case['rounds']):
            trace += [('csr', f'rs{r}'), ('dma', p['channel'], p['dir'], p['dram'] + r * p['step'], p['vmem'], p['size']),
                      ('wait', p['channel']), ('csr', f're{r}')]
        trace += [('wait', ch) for ch in range(CHANNELS)]
        return trace
    if case['kind'] == 'sweep':
        for r in range(case['rounds']):
            for p in pos:
                trace.append(('wait', p['channel']))
                trace.append(('dma', p['channel'], p['dir'], p['dram'] + r * p['step'], p['vmem'], p['size']))
        trace += [('wait', ch) for ch in range(CHANNELS)]
        return trace
    probe, background = pos[0], pos[1:]
    trace.append(('csr', 'phase_start'))
    for rep in range(case['repeats']):
        for p in background:
            trace.append(('dma', p['channel'], p['dir'], p['dram'], p['vmem'], p['size']))
        if rep == 0:
            trace.append(('csr', 'probe_start'))
            trace.append(('dma', 0, probe['dir'], probe['dram'], probe['vmem'], probe['size']))
            trace.append(('wait', 0))
            trace.append(('csr', 'probe_end'))
        trace += [('wait', p['channel']) for p in background]
    trace.append(('csr', 'phase_end'))
    return trace


def transfers(case):
    """Issued DMA transfers in order: (dir, dram, vmem, size)."""
    return [op[2:] for op in ops(case) if op[0] == 'dma']


def check_ring(trace):
    """The DMA engine's 8-slot command ring (atlas-npu DMA.scala), checked on a command trace. Returns problems.

    - Overwrite: command k goes into slot k mod 8 without a ready handshake (commandQueue, enqueueIdx), so it
      must not be issued before command k-8 is known complete (a DMA.WAIT on its channel issued after it).
    - Stale store prefetch: after dispatching command k the issue pointer moves to slot (k+1) mod 8. If that slot
      still holds command k-7, a store, the VMEM read sequencer reads its buffer again (vmemRead.valid has no
      !slotDispatched term) and leaves the beats and vmemReadComplete for the next store dispatched. That is
      harmless only when the next command put in that slot is a store of the same VMEM buffer and size. A
      store k-7 not yet waited for when command k is issued is assumed to be prefetched.
    - Drain: every command is waited for before ECALL, and no prefetched beats are left for a later launch."""
    problems, issued, waited_upto, stale = [], [], {}, {}
    for index, op in enumerate(trace):
        if op[0] == 'wait':
            waited_upto[op[1]] = len(issued)          # every command so far on this channel is complete
        elif op[0] == 'dma':
            _, ch, direction, _, vmem, size = op
            k, slot = len(issued), len(issued) % CHANNELS
            if k >= CHANNELS:
                old = issued[k - CHANNELS]
                if waited_upto.get(old[0], 0) <= k - CHANNELS:
                    problems.append(f'command {k} (op {index}) overwrites slot {slot} while command '
                                    f'{k - CHANNELS} on channel {old[0]} may be live')
            if slot in stale:
                j, svmem, ssize = stale.pop(slot)
                if (direction, vmem, size) != ('store', svmem, ssize):
                    problems.append(f'command {k} ({direction} {size} B from VMEM {vmem:#x}) is put in slot {slot}, '
                                    f'whose store command {j} may have been prefetched again')
            issued.append((ch, direction, vmem, size))
            j = k - (CHANNELS - 1)
            if j >= 0 and issued[j][1] == 'store' and waited_upto.get(issued[j][0], 0) <= j:
                stale[j % CHANNELS] = (j, issued[j][2], issued[j][3])
    for k, (ch, *_) in enumerate(issued):
        if waited_upto.get(ch, 0) <= k:
            problems.append(f'command {k} on channel {ch} not drained before ECALL')
            break
    for slot, (j, _, _) in sorted(stale.items()):
        problems.append(f'store command {j} may leave prefetched beats in the store queue for a later launch')
    return problems


# ---------------------------------------------------------------------------------------------------------------
# Models

def simulate(case, model, latency, *, trackers=TRACKERS, buffer_beats=4, command_cycles=3, launch_cycles=300,
             trace=None, counters=False):
    """Beat-level prediction of one case. `latency` is the unloaded round trip in chip cycles, a number or a
    {'load': L, 'store': L} dict. Returns window cycles, bytes, B/cycle, mean beats in flight and mean latency at
    the DMA port, and (Mess) the probe and phase cycles.

    Engine: commands enter when the scalar stream issues them (`command_cycles` per command, DMA.WAIT stalls
    until the channel's command completed); beats issue in command order, at most one per cycle, at most
    MAX_IN_FLIGHT outstanding. `hub`: a beat leaves the DMA port into `buffer_beats` of queueing (the first probe's
    TL100 corners showed 5.7 beats in flight at the port, K64 5.1, with one or two accepted by the hub), and the
    hub accepts beats in order, one per cycle, each needing its 64 B line idle and one of `trackers` trackers,
    which stay busy for the round trip. `link`:
    no hub. Both: each beat occupies the outbound link, then the inbound link (LINK_COST), and completes at
    acceptance + L when the link is idle."""
    lat = latency if isinstance(latency, dict) else {'load': latency, 'store': latency}
    trace = trace or ops(case)
    hub = model == 'hub'
    port, accept, done, ready_at, kinds = [], [], [], [], []   # per beat: port fire, hub accept, completion
    lines, busy = {}, []                       # line -> completion of its last op; heap of tracker end times
    tx_free = rx_free = 0.0
    last_issue = -1.0
    command_end = []
    marks = {}
    limited = [0.0]

    def run_command(enter, direction, dram, size):
        nonlocal tx_free, rx_free, last_issue
        end = enter
        tx, rx = LINK_COST[direction]
        for b in range(size // BEAT):
            n = len(port)
            t = max(enter + 1, last_issue + 1)
            if n >= MAX_IN_FLIGHT and done[n - MAX_IN_FLIGHT] > t:
                limited[0] += done[n - MAX_IN_FLIGHT] - t      # ready, but MAX_IN_FLIGHT beats outstanding
                t = done[n - MAX_IN_FLIGHT]
            ready_at.append(t)
            if hub:
                if n >= buffer_beats:
                    t = max(t, accept[n - buffer_beats])
                a = max(t, accept[-1] + 1 if accept else t)
                line = (dram + b * BEAT) // LINE_BYTES
                if line in lines and lines[line] > a:
                    a = lines[line]
                while busy and busy[0] <= a:
                    heapq.heappop(busy)
                if len(busy) >= trackers:
                    a = max(a, heapq.heappop(busy))
                    while busy and busy[0] <= a:
                        heapq.heappop(busy)
            else:
                a = t
            start = max(a, tx_free)
            tx_free = start + tx
            ready = start + lat[direction] - rx
            arrive = max(ready, rx_free)
            rx_free = arrive + rx
            finish = arrive + rx
            if hub:
                lines[line] = finish
                heapq.heappush(busy, finish)
            port.append(t)
            kinds.append(direction)
            accept.append(a)
            done.append(finish)
            last_issue = t
            end = max(end, finish)
        return end

    clock, channel_end = 0.0, {}
    for op in trace:
        if op[0] == 'dma':
            _, ch, direction, dram, _, size = op
            channel_end[ch] = run_command(clock, direction, dram, size)
            command_end.append(channel_end[ch])
            clock += command_cycles
        elif op[0] == 'wait':
            clock = max(clock + 1, channel_end.get(op[1], 0.0))
        else:
            marks[op[1]] = clock
            clock += 2
    end = max([clock] + done)
    window = end + launch_cycles
    nbytes = case['read_bytes'] + case['write_bytes']
    wait = sum(d - p for p, d in zip(port, done))
    covered, reach = 0.0, None
    for p, d in sorted(zip(port, done)):
        if reach is None or p > reach:
            covered += d - p
            reach = d
        elif d > reach:
            covered += d - reach
            reach = d
    out = {'window_cycles': window, 'bytes': nbytes, 'B_per_cycle': nbytes / window,
           'beats_in_flight': wait / covered if covered else 0.0, 'latency_mean': wait / len(port) if port else 0.0}
    if case['kind'] == 'mess':
        out['probe_cycles'] = marks['probe_end'] - marks['probe_start']
        out['phase_cycles'] = marks['phase_end'] - marks['phase_start']
    if case['kind'] == 'rt':
        out['round_trip_mean'] = sum(marks[f're{k}'] - marks[f'rs{k}'] for k in range(case['samples'])) / case['samples']
    if counters:
        out['counters'] = _counters(port, done, ready_at, kinds, covered, sum(o[0] == 'dma' for o in trace), limited[0])
        out['marks'] = marks
    return out


BUCKETS = ('0_15', '16_31', '32_63', '64_127', '128_255', '256_511', '512_1023', '1024_plus')


def bucket(latency):
    for name, top in zip(BUCKETS, (16, 32, 64, 128, 256, 512, 1024)):
        if latency < top:
            return name
    return '1024_plus'


def _counters(port, done, ready_at, kinds, covered, commands, limited):
    """The tile PMU counters the probe reads, as the model would produce them (integers). Saturated and
    limit-blocked cycles are both the time a ready beat waited for the in-flight limit (DMA.scala perfSaturated,
    perfLimitBlocked)."""
    c = {'dma.commands': commands, 'dma.beats_issued': len(port), 'dma.beats_completed': len(port),
         'dma.outstanding_cycles': round(covered), 'dma.saturated_cycles': round(limited),
         'dma.limit_blocked_cycles': round(limited),
         'dma.response_wait_beat_cycles': 0,
         'dma.request_backpressure_cycles': round(sum(p - r for p, r in zip(port, ready_at)))}
    for side, direction in (('read', 'load'), ('write', 'store')):
        lat = [round(d) - round(p) for p, d, k in zip(port, done, kinds) if k == direction]
        c[f'dma.{side}.transactions_issued'] = c[f'dma.{side}.transactions_completed'] = len(lat)
        c[f'dma.{side}.bytes_completed'] = BEAT * len(lat)
        c[f'dma.{side}.latency_cycles_sum'] = sum(lat)
        c['dma.response_wait_beat_cycles'] += sum(lat)
        for name in BUCKETS:
            c[f'dma.{side}.latency_{name}'] = sum(bucket(x) == name for x in lat)
    return c


def predictions(case, latency):
    """Hub and link predictions at one unloaded latency (B/cycle, plus the hub's in-flight and the probe)."""
    hub, link = simulate(case, 'hub', latency), simulate(case, 'link', latency)
    return {'latency': latency, 'hub': hub, 'link': link}


def cap(case):
    """The serial-TL framing ceiling for the case's mix, total B/cycle."""
    r, w = case['read_bytes'], case['write_bytes']
    f = r / (r + w)
    out_link = f * LINK_COST['load'][0] + (1 - f) * LINK_COST['store'][0]
    in_link = f * LINK_COST['load'][1] + (1 - f) * LINK_COST['store'][1]
    return BEAT / max(out_link, in_link)


def pessimistic_cycles(case):
    """Budget cycles: bytes at PESSIMISTIC_RATE, or the slower of both models at PESSIMISTIC_LATENCY."""
    nbytes = case['read_bytes'] + case['write_bytes']
    slowest = min(simulate(case, m, PESSIMISTIC_LATENCY)['B_per_cycle'] for m in ('hub', 'link'))
    return nbytes / min(PESSIMISTIC_RATE, slowest)


# ---------------------------------------------------------------------------------------------------------------
# Stream interpreter and data signatures (gen_program.py verify, spike_check.py)

def interpret(rows, *, csr=None, on_dma=None, on_store=None, limit=50_000_000):
    """Execute decoded Atlas words functionally: rows are atlas-emit --program-json or atlas-mlir
    tools/check_program_decode.py instructions ({'operation', 'fields'}). Models what the probe streams use:
    LUI, ADDI, ADD, SUB, BNE with its delay slot, DMA config/load/store/wait, cycle CSR reads, SW and ECALL.
    `csr(name_index)` returns the value of the n-th cycle-CSR read (default: instructions executed so far).
    Returns {'trace': ops-style trace, 'executed', 'halted', 'problems', 'stores': [(vmem byte, value)]}."""
    x, base, pc, pending, executed = [0] * 32, 0, 0, None, 0
    trace, problems, stores, reads = [], [], [], 0
    w = lambda r, v: x.__setitem__(r, v & 0xffffffff) if r else None  # noqa: E731
    halted = False
    while executed < limit:
        if not 0 <= pc < len(rows):
            problems.append(f'control left the image at pc {pc}')
            break
        op, f = rows[pc]['operation'], rows[pc]['fields']
        executed += 1
        target = None
        if op == 'atlas.upper' and f['kind'] == 'lui':
            w(f['dst'], f['immediate'] << 12)
        elif op == 'atlas.alu_imm' and f['kind'] == 'addi':
            w(f['dst'], x[f['src']] + f['immediate'])
        elif op == 'atlas.alu_reg' and f['kind'] in ('add', 'sub'):
            w(f['dst'], x[f['lhs']] + x[f['rhs']] if f['kind'] == 'add' else x[f['lhs']] - x[f['rhs']])
        elif op == 'atlas.branch' and f['kind'] == 'bne':
            if pending is not None:
                problems.append(f'branch in a delay slot at pc {pc}')
            if x[f['lhs']] != x[f['rhs']]:
                target = pc + f['offset_bytes'] // 2
        elif op == 'atlas.dma_config':
            base = x[f['base_reg']]
        elif op == 'atlas.dma':
            dram = base << 32 | x[f['dram']]
            vbyte = (x[f['reg']] & ~7) * 4            # word address -> 32-byte line (AtlasCore vmemLineAddr)
            n = x[f['size']] & 0x1fff                 # DmaParams.transferSizeBits = 13
            if (x[f['reg']] & 7) or x[f['size']] != n:
                problems.append(f'pc {pc}: DMA operand bits the RTL drops (vmem word {x[f["reg"]]}, size {x[f["size"]]})')
            trace.append(('dma', f['channel'], f['direction'], dram, vbyte, n))
            if on_dma:
                on_dma(f['direction'], dram, vbyte, n)
        elif op == 'atlas.dma_wait':
            trace.append(('wait', f['channel']))
        elif op == 'atlas.csr' and f['kind'] == 'rrs' and f['address'] == 0xc00 and f['source'] == 0:
            trace.append(('csr', reads))
            w(f['dst'], csr(reads) if csr else executed)
            reads += 1
        elif op == 'atlas.scalar_store' and f['kind'] == 'sw':
            address = (x[f['base']] + f['offset']) & 0xffffffff
            stores.append((address, x[f['src']]))
            if on_store:
                on_store(address, x[f['src']])
        elif op == 'atlas.trap' and f['kind'] == 'ecall':
            halted = True
            break
        else:
            problems.append(f'unmodeled instruction {op} {f} at pc {pc}')
            break
        if pending is not None:
            pc, pending = pending, None
        else:
            pc, pending = pc + 1, target
    if not halted and not problems:
        problems.append(f'no ECALL within {limit} instructions')
    return {'trace': trace, 'executed': executed, 'halted': halted, 'problems': problems, 'stores': stores,
            'final_pc': pc}


MESS_MARKS = ('phase_start', 'probe_start', 'probe_end', 'phase_end')


def named_trace(case, trace):
    """An interpreted trace with the stream's cycle-CSR reads named as in ops() (Mess and d1 cases)."""
    names = case.get('marks')
    if not names:
        return [op for op in trace if op[0] != 'csr']
    return [('csr', names[op[1]] if op[1] < len(names) else op[1]) if op[0] == 'csr' else op for op in trace]


def dram_sig(index, position, end):
    """Load marks the guest writes to DRAM: distinct per case, position and end of the block."""
    return 0xd3a0000000000000 | index << 40 | end << 36 | position << 8 | 0x5a


def vmem_sig(index, position, end):
    """Store marks the guest writes to a store position's VMEM buffer."""
    return 0x5eed000000000000 | index << 40 | end << 36 | position << 8 | 0xa5


def last_block(position):
    return position['dram'] + (position['count'] - 1) * position['step']


RESULT_SENTINEL = 0xffffffff

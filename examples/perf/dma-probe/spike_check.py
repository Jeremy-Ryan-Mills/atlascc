#!/usr/bin/env python3
"""Run the unchanged TL100 probe ELF in Spike against a scripted Atlas and PMU double.

    python3 spike_check.py ELF GEN_DIR --out DIR [--model hub|link] [--latency L] [--inject-pmu-error CASE]

This checks the host side of the probe end to end: startup, the raw Atlas launch protocol, PMU control and
readout, the guest's own PMU and data checks, the UART record format, and that split_uart.py parses the log and
reaches the verdict of the model the double plays. It does not check hardware timing: the double executes the
Atlas words functionally and reports the counters and cycle-CSR values that probe_spec.simulate predicts for the
executed command trace under `--model` at unloaded latency `--latency` (it stays busy for as many guest polls as
the model's window lasts, so the guest's rdcycle windows follow the model too).

Devices are atlas-mlir's Spike plugins (python/atlas_mlir/chiprunner/spike_atlas.cc), built into DIR:

  atlas_mmio  0x20000 (IMEM, CSR) and 0x41000 (tile PMU): words forwarded to this script over one pipe pair
  atlas_vmem  0x20000000 (VMEM, 1.5 MiB) and 0x90000000 (the DMA DRAM window, 768 MiB): files shared with
              this script, so the CPU and the double's DMA see the same bytes
  atlas_uart  0x10020000 (penguin26 UART0): ends the run at `ATLAS COMPLETE` or a failing `ATLAS STATUS`

The double decodes IMEM with atlas-mlir's RTL decoder inventory (tools/check_program_decode.py), identifies the
launched case by its image digest, and runs probe_spec.interpret on the decoded fields: LUI, ADDI, ADD, SUB,
BNE with its delay slot, DMA load/store/wait/config, cycle-CSR reads, SW, ECALL; the raw-launch epilogue's CSR
accesses are modelled here. --inject-pmu-error CASE makes its PMU under-report that case's DMA bytes by one beat;
the guest must then report exactly that case as FAIL and the run must not complete (a negative test).
"""

import argparse
import hashlib
import json
import mmap
import os
import select
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_spec as spec  # noqa: E402
from atlascc.perf import pmu as perf_pmu  # noqa: E402  (probe_spec put atlascc/src on the path)

IMEM, CSR, PMU, VMEM, DRAM = 0x20000, 0x40000, 0x41000, 0x20000000, 0x90000000
VMEM_BYTES, DRAM_BYTES = 0x180000, 0x30000000
POLL_CYCLES = 309            # Spike guest cycles per completion poll (256-cycle spacing, the poll, its MMIO reads)
EPILOGUE = (0x00000013, 0xc1102ff3, 0x00000013, 0xc10f9073, 0x00000013, 0x00000073)   # atlas_host.c


class AtlasDouble:
    def __init__(self, decode, inventory, vmem, dram, names, cases, model, latency, inject=None):
        self.decode, self.inventory, self.vmem, self.dram = decode, inventory, vmem, dram
        self.names, self.inject, self.model, self.latency = names, inject, model, latency
        self.cases = cases                     # launched in this order; d3.x.32 and d2.x.32.s8 share a stream
        self.imem, self.csr = {}, {0x10: 0, 0x14: 0}
        self.busy, self.retired = 0, 0
        self.live = dict.fromkeys(names, 0)
        self.snapshot = dict.fromkeys(names, 0)
        self.pmu_enabled = False
        self.launches, self.errors = [], []

    # MMIO --------------------------------------------------------------------------------------------
    def read(self, address):
        if CSR <= address < CSR + 0x1000:
            off = address - CSR
            if off == 0x08:
                if self.busy:
                    self.busy -= 1
                    return 0
                return 1 | (2 << 1) if self.launches else 1          # halted; reason 2 = ECALL
            return {0x04: self.retired, 0x0c: 0, 0x00: 0}.get(off, self.csr.get(off, 0)) & 0xffffffff
        if PMU <= address < PMU + 0x1000:
            off = address - PMU
            if off == 0x018:
                return 1 | len(self.names) << 16
            if off == 0x01c:
                return 64
            if off == 0x010:
                return int(self.pmu_enabled) | 2
            if off >= 0x100:
                index, high = divmod(off - 0x100, 8)
                value = self.snapshot[self.names[index]] if index < len(self.names) else 0
                return (value >> 32 if high else value) & 0xffffffff
            return 0
        if IMEM <= address < CSR:
            return self.imem.get((address - IMEM) // 4, 0)
        self.errors.append(f'read of unmodeled address {address:#x}')
        return 0

    def write(self, address, word):
        if IMEM <= address < CSR:
            self.imem[(address - IMEM) // 4] = word
        elif CSR <= address < CSR + 0x1000:
            off = address - CSR
            if off == 0x18 and word == 1:
                self.run()
            elif off in (0x10, 0x14):
                self.csr[off] = word
        elif PMU <= address < PMU + 0x1000:
            off = address - PMU
            if off == 0x000:
                self.pmu_enabled = bool(word & 1)
            elif off == 0x008 and word == 1:
                self.live = dict.fromkeys(self.names, 0)
            elif off == 0x008 and word == 2:
                self.snapshot = dict(self.live)
        else:
            self.errors.append(f'write of unmodeled address {address:#x}')

    # Atlas -------------------------------------------------------------------------------------------
    def run(self):
        # IMEM keeps longer earlier images past this one; the current image ends at its first ECALL (the
        # epilogue's: atlas_host_load_raw refuses streams with an ECALL before their last word).
        count = max(self.imem) + 1 if self.imem else 0
        words = [self.imem.get(i, 0) for i in range(count)]
        image = words[:words.index(0x00000073) + 1] if 0x00000073 in words else words
        if tuple(image[-6:]) != EPILOGUE:
            self.errors.append('IMEM does not end with the raw-launch epilogue')
        stream = image[:-6] + [0x00000073]
        digest = hashlib.sha256(struct.pack(f'<{len(stream)}I', *stream)).hexdigest()
        k = len(self.launches)
        case = self.cases[k] if k < len(self.cases) and self.cases[k]['sha256'] == digest else None
        if case is None:
            self.errors.append(f'launch {k}: image {digest[:12]} is not case {k + 1} of the generated cases')
            self.busy = 0
            return
        rows = self.decode(self.inventory, struct.pack(f'<{len(image)}I', *image))['instructions']
        body = rows[:len(stream) - 1] + [rows[-1]]           # the stream; the epilogue's CSR copy is modelled below
        first = spec.interpret(body)
        trace = spec.named_trace(case, first['trace'])
        model = spec.simulate(case, self.model, self.latency, trace=trace, counters=True)
        order = [op[1] for op in trace if op[0] == 'csr']
        values = [int(model['marks'][name]) + 1000 for name in order]
        moved = {'load': 0, 'store': 0}

        def dma(direction, dram, vbyte, n):
            if not (DRAM <= dram and dram + n <= DRAM + DRAM_BYTES and vbyte + n <= VMEM_BYTES and n % 32 == 0):
                self.errors.append(f'DMA outside the modeled windows: dram {dram:#x} vmem {vbyte:#x} {n} B')
                return
            d = dram - DRAM
            if direction == 'load':
                self.vmem[vbyte:vbyte + n] = self.dram[d:d + n]
            else:
                self.dram[d:d + n] = self.vmem[vbyte:vbyte + n]
            moved[direction] += n

        def store(address, value):
            if address + 4 > VMEM_BYTES:
                self.errors.append(f'SW outside VMEM: {address:#x}')
                return
            self.vmem[address:address + 4] = struct.pack('<I', value)

        second = spec.interpret(body, csr=lambda n: values[n], on_dma=dma, on_store=store)
        self.errors += [f'{case["name"]}: {p}' for p in second['problems']]
        self.csr[0x10] = self.csr[0x14]                       # epilogue: DBG0 <- DBG1 (the invocation marker)
        self.retired += second['executed'] + len(EPILOGUE) - 1
        self.busy = max(3, round(model['window_cycles'] / POLL_CYCLES))
        counters = dict(model['counters'])
        counters.update({'core.instructions_retired': second['executed'], 'core.run_cycles': round(model['window_cycles']),
                         'imem.observation_cycles': round(model['window_cycles']),
                         'dma.active_cycles': counters['dma.outstanding_cycles']})
        if self.inject == case['name']:
            key = 'dma.read.bytes_completed' if counters['dma.read.bytes_completed'] else 'dma.write.bytes_completed'
            counters[key] -= 32
        if self.pmu_enabled:
            for name, value in counters.items():
                self.live[name] += value
        self.launches.append({'case': case['name'], 'image_sha256': digest, 'instructions': second['executed'],
                              'read_bytes': moved['load'], 'write_bytes': moved['store'],
                              'transfers': sum(op[0] == 'dma' for op in second['trace']),
                              'model_window_cycles': round(model['window_cycles'])})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('elf', type=Path)
    ap.add_argument('gen', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--atlas-root', type=Path, default=Path(os.environ['ATLAS_MLIR']) if os.environ.get('ATLAS_MLIR') else None,
                    required=not os.environ.get('ATLAS_MLIR'), help='atlas-mlir checkout (default: $ATLAS_MLIR)')
    ap.add_argument('--riscv', type=Path, default=Path(os.environ['RISCV']) if os.environ.get('RISCV') else None,
                    required=not os.environ.get('RISCV'), help='riscv-tools prefix (default: $RISCV)')
    ap.add_argument('--model', choices=('hub', 'link'), default='hub', help='the hypothesis the double plays')
    ap.add_argument('--latency', type=int, default=800, help='unloaded round trip the double plays (cycles)')
    ap.add_argument('--inject-pmu-error', metavar='CASE')
    ap.add_argument('--pmu-header', type=Path, help="the image's tile_pmu_platform.h (default: GEN/../platform/)")
    ap.add_argument('--npu-predictions', type=Path, help='passed on to split_uart.py')
    ap.add_argument('--timeout', type=float, default=1800)
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.atlas_root))
    from tools.check_program_decode import decode_binary
    inventory = json.loads((args.atlas_root / 'docs' / 'selected-variant-inventory.json').read_text())
    meta = json.loads((args.gen / 'programs.json').read_text())
    cases = spec.cases(meta['profile'])
    if [(c['name'], r['name']) for c, r in zip(cases, meta['cases'])] != [(c['name'], c['name']) for c in cases] \
            or len(cases) != len(meta['cases']):
        raise SystemExit(f'{args.gen}/programs.json does not list probe_spec.cases({meta["profile"]!r})')
    for c, r in zip(cases, meta['cases']):
        c['sha256'] = r['sha256']
    if args.inject_pmu_error and args.inject_pmu_error not in [c['name'] for c in cases]:
        raise SystemExit(f'--inject-pmu-error: no case {args.inject_pmu_error}')
    spike = args.riscv / 'bin' / 'spike'
    plugin = out / 'spike_atlas.so'
    source = args.atlas_root / 'python' / 'atlas_mlir' / 'chiprunner' / 'spike_atlas.cc'
    subprocess.run(['g++', '-std=c++17', '-O2', '-shared', '-fPIC', '-Wall', '-I', str(args.riscv / 'include'),
                    str(source), '-o', str(plugin)], check=True)
    if shutil.which('dtc') is None:
        raise SystemExit('dtc on PATH is required to attach Spike plugin devices')
    files = {}
    for name, size in (('vmem.bin', VMEM_BYTES), ('dram.bin', DRAM_BYTES)):
        path = out / name
        with path.open('wb') as f:
            f.truncate(size)
        fd = os.open(path, os.O_RDWR)
        files[name] = mmap.mmap(fd, size)
        os.close(fd)
    header = args.pmu_header or args.gen.resolve().parent / 'platform' / 'tile_pmu_platform.h'
    names = [e['name'] for e in perf_pmu.events(str(header))]
    double = AtlasDouble(decode_binary, inventory, files['vmem.bin'], files['dram.bin'], names, cases,
                         args.model, args.latency, args.inject_pmu_error)
    requests, plugin_requests = os.pipe()
    plugin_responses, responses = os.pipe()
    uart = out / 'uart.log'
    argv_spike = [str(spike), '--isa=rv64gc_zicntr', '--priv=m', '-m0x80000000:0x10000000', '--pc=0x80000000',
                  f'--extlib={plugin}',
                  f'--device=atlas_vmem,0x{VMEM:x},0x{VMEM_BYTES:x},{out / "vmem.bin"}',
                  f'--device=atlas_vmem,0x{DRAM:x},0x{DRAM_BYTES:x},{out / "dram.bin"}',
                  f'--device=atlas_mmio,0x{IMEM:x},{plugin_requests},{plugin_responses}',
                  f'--device=atlas_mmio,0x{PMU:x},{plugin_requests},{plugin_responses}',
                  f'--device=atlas_uart,0x10020000,{uart},ATLAS', str(args.elf.resolve())]
    start, deadline = time.time(), time.monotonic() + args.timeout
    with (out / 'spike.log').open('wb') as log:
        process = subprocess.Popen(argv_spike, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                                   pass_fds=(plugin_requests, plugin_responses))
    os.close(plugin_requests)
    os.close(plugin_responses)
    timed_out = False
    try:
        pending = b''
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([requests], [], [], remaining)[0]:
                timed_out = True
                break
            chunk = os.read(requests, 65536)
            if not chunk:
                break
            pending += chunk
            while len(pending) >= 13:
                operation, address, word = pending[:1], *struct.unpack_from('<QI', pending, 1)
                pending = pending[13:]
                if operation == b'R':
                    os.write(responses, struct.pack('<I', double.read(address) & 0xffffffff))
                else:
                    double.write(address, word)
        code = process.wait(timeout=60) if not timed_out else None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        os.close(requests)
        os.close(responses)
    text = uart.read_text(errors='replace') if uart.is_file() else ''
    lines = text.splitlines()
    problems = list(double.errors)
    if timed_out:
        problems.append('timeout')
    expected_fail = args.inject_pmu_error
    status = {}
    for line in lines:
        parts = line.split()
        if parts[:1] == ['DP'] and len(parts) > 2 and parts[1].isdigit():
            status[parts[2]] = 'FAIL' if 'FAIL' in parts else ('PASS' if parts[-1] == 'ok' else '?')
    for c in cases:
        want = 'FAIL' if c['name'] == expected_fail else 'PASS'
        if status.get(c['name']) != want:
            problems.append(f'{c["name"]}: guest check {status.get(c["name"])}, expected {want}')
    if [launch['case'] for launch in double.launches] != [c['name'] for c in cases]:
        problems.append(f'{len(double.launches)} launches, not the {len(cases)} cases in order')
    for c, launch in zip(cases, double.launches):
        if launch['image_sha256'] != c['sha256']:
            problems.append(f'{c["name"]}: launched image differs from the generated stream')
        if (launch['read_bytes'], launch['write_bytes']) != (c['read_bytes'], c['write_bytes']):
            problems.append(f'{c["name"]}: double moved {launch["read_bytes"]}/{launch["write_bytes"]} B')
    start_line = next((line for line in lines if line.startswith('DMA PROBE START ')), '')
    if f'cases={len(cases)}' not in start_line.split() or 'build=' not in start_line:
        problems.append(f'start line {start_line!r} does not identify the build and case count')
    if not expected_fail:
        if code != 0 or 'ATLAS COMPLETE' not in lines or not any(
                line.startswith('DMA PROBE COMPLETE PASS failed=0 stopped=0') for line in lines):
            problems.append(f'run did not complete cleanly (spike exit {code})')
    elif 'ATLAS COMPLETE' in lines or code == 0 or not any(
            line.startswith('DMA PROBE COMPLETE FAIL failed=1 ') for line in lines):
        problems.append('injected PMU error was not reported as exactly one failing case')
    analysis = None
    if not timed_out:
        done = subprocess.run([sys.executable, str(HERE / 'split_uart.py'), str(uart), '--json', str(out / 'summary.json'),
                               '--programs', str(args.gen / 'programs.json')]
                              + (['--npu-predictions', str(args.npu_predictions)] if args.npu_predictions else []),
                              capture_output=True, text=True)
        (out / 'split_uart.txt').write_text(done.stdout + done.stderr)
        if (out / 'summary.json').is_file():
            summary = json.loads((out / 'summary.json').read_text())
            analysis = {'exit': done.returncode, 'cases_parsed': len(summary['cases']),
                        'verdict': summary['verdict'], 'unloaded_latency': summary['unloaded_latency']}
            if len(summary['cases']) != len(cases):
                problems.append(f'split_uart parsed {len(summary["cases"])} cases')
            if not expected_fail and summary['verdict']['d3'] != args.model:
                problems.append(f'split_uart d3 verdict {summary["verdict"]["d3"]!r}, the double played {args.model!r}')
        else:
            problems.append(f'split_uart failed: {done.stderr[-500:]}')
    report = {'schema': 'atlascc.dma_probe.spike_check', 'evidence': 'functional (Spike host, scripted Atlas/PMU double)',
              'elf': str(args.elf), 'elf_sha256': hashlib.sha256(args.elf.read_bytes()).hexdigest(),
              'spike': str(spike), 'plugin_source': str(source),
              'plugin_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'model': args.model, 'latency': args.latency,
              'inject_pmu_error': expected_fail, 'spike_exit': code, 'seconds': round(time.time() - start, 1),
              'uart_lines': len(lines), 'uart_chars': len(text), 'start_line': start_line,
              'guest_checks': status, 'launches': double.launches, 'analysis': analysis,
              'problems': problems, 'status': 'PASS' if not problems else 'FAIL'}
    (out / 'spike-check.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('status', 'spike_exit', 'uart_chars', 'analysis', 'seconds')} |
                     {'failed_cases': [k for k, v in status.items() if v != 'PASS'], 'problems': problems[:10]}))
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())

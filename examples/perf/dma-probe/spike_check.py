#!/usr/bin/env python3
"""Run the unchanged TL100 probe ELF in Spike against a scripted Atlas and PMU double.

    python3 spike_check.py ELF GEN_DIR --out DIR [--inject-pmu-error CASE]

This checks the host side of the probe end to end: startup, the raw Atlas launch protocol, PMU control and
readout, the guest's own checks, the UART record format, and that atlascc parses the result. It does not
check hardware timing or counter semantics: the double executes the Atlas words functionally and its PMU
reports counts the double derives from that execution.

Devices are atlas-mlir's Spike plugins (python/atlas_mlir/chiprunner/spike_atlas.cc), built into DIR:

  atlas_mmio  0x20000 (IMEM, CSR) and 0x41000 (tile PMU): words forwarded to this script over one pipe pair
  atlas_vmem  0x20000000 (VMEM, 1.5 MiB) and 0x90000000 (the DMA DRAM window, 768 MiB): files shared with
              this script, so the CPU and the double's DMA see the same bytes
  atlas_uart  0x10020000 (penguin26 UART0): ends the run at `ATLAS COMPLETE` or a failing `ATLAS STATUS`

The double decodes IMEM with atlas-mlir's RTL decoder inventory (tools/check_program_decode.py) and
interprets the decoded fields: LUI, ADDI, ADD, BNE with its delay slot, DMA load/store/wait/config, the
raw-launch epilogue's CSR accesses, and ECALL. It reports busy for a few STATUS polls after each start.
--inject-pmu-error CASE makes its PMU under-report that case's DMA bytes by one beat; the guest must then
report that case as FAIL (a negative test of the guest's PMU check).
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
TASK = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[2] / 'src'))
from atlascc.perf import pmu as perf_pmu  # noqa: E402

IMEM, CSR, PMU, VMEM, DRAM = 0x20000, 0x40000, 0x41000, 0x20000000, 0x90000000
VMEM_BYTES, DRAM_BYTES = 0x180000, 0x30000000
BUSY_POLLS = 3


class AtlasDouble:
    def __init__(self, decode, inventory, vmem, dram, names, inject=None):
        self.decode, self.inventory, self.vmem, self.dram = decode, inventory, vmem, dram
        self.names, self.inject = names, inject
        self.imem, self.csr = {}, {0x10: 0, 0x14: 0}
        self.halted, self.busy, self.retired = True, 0, 0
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
        count = max(self.imem) + 1 if self.imem else 0
        raw = struct.pack(f'<{count}I', *(self.imem.get(i, 0) for i in range(count)))
        rows = self.decode(self.inventory, raw)['instructions']
        x, base, csr = [0] * 32, 0, {0xc10: self.csr[0x10], 0xc11: self.csr[0x14]}
        moved = {'load': 0, 'store': 0}
        transfers, executed, pc, pending = [], 0, 0, None
        w = lambda r, v: x.__setitem__(r, v & 0xffffffff) if r else None
        while True:
            if not 0 <= pc < len(rows) or executed > 50_000_000:
                self.errors.append(f'Atlas control left the image at pc {pc}')
                break
            op, f = rows[pc]['operation'], rows[pc]['fields']
            executed += 1
            target = None
            if op == 'atlas.upper' and f['kind'] == 'lui':
                w(f['dst'], f['immediate'] << 12)
            elif op == 'atlas.alu_imm' and f['kind'] == 'addi':
                w(f['dst'], x[f['src']] + f['immediate'])
            elif op == 'atlas.alu_reg' and f['kind'] == 'add':
                w(f['dst'], x[f['lhs']] + x[f['rhs']])
            elif op == 'atlas.branch' and f['kind'] == 'bne':
                if pending is not None:
                    self.errors.append(f'branch in a delay slot at pc {pc}')
                if x[f['lhs']] != x[f['rhs']]:
                    target = pc + f['offset_bytes'] // 2
            elif op == 'atlas.dma_config':
                base = x[f['base_reg']]
            elif op == 'atlas.dma':
                dram = base << 32 | x[f['dram']]
                vbyte = (x[f['reg']] & ~7) * 4          # word address -> 32-byte line (AtlasCore vmemLineAddr)
                n = x[f['size']] & 0x1fff               # DmaParams.transferSizeBits = 13
                if not (DRAM <= dram and dram + n <= DRAM + DRAM_BYTES and vbyte + n <= VMEM_BYTES and n % 32 == 0):
                    self.errors.append(f'DMA outside the modeled windows: dram {dram:#x} vmem {vbyte:#x} {n} B')
                    break
                d, v = dram - DRAM, vbyte
                if f['direction'] == 'load':
                    self.vmem[v:v + n] = self.dram[d:d + n]
                else:
                    self.dram[d:d + n] = self.vmem[v:v + n]
                moved[f['direction']] += n
                transfers.append((f['direction'], dram, n))
            elif op == 'atlas.dma_wait':
                pass
            elif op == 'atlas.csr' and f['kind'] in ('rrs', 'rrw'):
                old = csr.get(f['address'], 0)
                if f['kind'] == 'rrw':
                    csr[f['address']] = x[f['source']]
                elif f['source']:
                    csr[f['address']] = old | x[f['source']]
                w(f['dst'], old)
            elif op == 'atlas.trap' and f['kind'] == 'ecall':
                break
            else:
                self.errors.append(f'unmodeled instruction {rows[pc]["mode_id"]} at pc {pc}')
                break
            if pending is not None:
                pc, pending = pending, None
            else:
                pc, pending = pc + 1, target
        self.csr[0x10], self.csr[0x14] = csr[0xc10], csr[0xc11]
        self.retired += executed
        self.busy = BUSY_POLLS
        image = raw[:-24]  # without the 6-word epilogue atlas_host_load_raw appends
        launch = {'image_sha256_without_epilogue': hashlib.sha256(image + struct.pack('<I', 0x73)).hexdigest(),
                  'instructions': executed, 'read_bytes': moved['load'], 'write_bytes': moved['store'],
                  'transfers': len(transfers), 'marker': self.csr[0x10]}
        self.launches.append(launch)
        if self.pmu_enabled:
            rd, wr = moved['load'], moved['store']
            if self.inject is not None and len(self.launches) - 1 == self.inject:
                if rd:
                    rd -= 32
                else:
                    wr -= 32
            for name, value in (('core.instructions_retired', executed), ('core.run_cycles', executed),
                                ('imem.observation_cycles', executed), ('dma.commands', len(transfers)),
                                ('dma.read.bytes_completed', rd), ('dma.write.bytes_completed', wr),
                                ('dma.read.transactions_issued', rd // 32), ('dma.read.transactions_completed', rd // 32),
                                ('dma.write.transactions_issued', wr // 32), ('dma.write.transactions_completed', wr // 32),
                                ('dma.read.latency_0_15', rd // 32), ('dma.write.latency_0_15', wr // 32),
                                ('dma.beats_issued', (rd + wr) // 32), ('dma.beats_completed', (rd + wr) // 32),
                                ('dma.active_cycles', (rd + wr) // 32), ('dma.outstanding_cycles', (rd + wr) // 32)):
                self.live[name] += value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('elf', type=Path)
    ap.add_argument('gen', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--atlas-root', type=Path, default=TASK / 'atlas-mlir')
    ap.add_argument('--riscv', type=Path, default=Path(os.environ['RISCV']) if os.environ.get('RISCV') else None,
                    required=not os.environ.get('RISCV'), help='riscv-tools prefix (default: $RISCV)')
    ap.add_argument('--inject-pmu-error', choices=('read', 'write', 'mixed'))
    ap.add_argument('--timeout', type=float, default=900)
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.atlas_root))
    from tools.check_program_decode import decode_binary
    inventory = json.loads((args.atlas_root / 'docs' / 'selected-variant-inventory.json').read_text())
    meta = json.loads((args.gen / 'programs.json').read_text())
    cases = meta['cases']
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
    names = [e['name'] for e in perf_pmu.events()]
    inject = None if args.inject_pmu_error is None else [c['case'] for c in cases].index(args.inject_pmu_error)
    double = AtlasDouble(decode_binary, inventory, files['vmem.bin'], files['dram.bin'], names, inject)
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
    checks = {line.split()[4]: line.split()[5] for line in lines if line.startswith('DMA PROBE CHECK ')}
    for c in cases:
        want = 'FAIL' if c['case'] == expected_fail else 'PASS'
        if checks.get(c['case']) != want:
            problems.append(f'{c["case"]}: guest check {checks.get(c["case"])}, expected {want}')
    if len(double.launches) != len(cases) and not expected_fail:
        problems.append(f'{len(double.launches)} launches, expected {len(cases)}')
    for c, launch in zip(cases, double.launches):
        if launch['image_sha256_without_epilogue'] != c['sha256']:
            problems.append(f'{c["case"]}: launched image differs from the generated stream')
        if (launch['read_bytes'], launch['write_bytes']) != (c['read_bytes'], c['write_bytes']):
            problems.append(f'{c["case"]}: double moved {launch["read_bytes"]}/{launch["write_bytes"]} B')
    if not expected_fail:
        if code != 0 or 'ATLAS COMPLETE' not in lines or 'DMA PROBE COMPLETE PASS failed_case_mask=0' not in lines:
            problems.append(f'run did not complete cleanly (spike exit {code})')
    elif 'ATLAS COMPLETE' in lines or code == 0:
        problems.append('injected PMU error was not reported as a failing run')
    parsed = perf_pmu.parse_uart(text)
    report = {'schema': 'atlascc.dma_probe.spike_check', 'evidence': 'functional (Spike host, scripted Atlas/PMU double)',
              'elf': str(args.elf), 'elf_sha256': hashlib.sha256(args.elf.read_bytes()).hexdigest(),
              'spike': str(spike), 'plugin_source': str(source),
              'plugin_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'inject_pmu_error': expected_fail, 'spike_exit': code, 'seconds': round(time.time() - start, 1),
              'launches': double.launches, 'guest_checks': checks, 'uart_lines': len(lines),
              'atlascc_parse': {'regions': parsed['regions'], 'stages': parsed['stages'], 'complete': parsed['complete']},
              'problems': problems, 'status': 'PASS' if not problems else 'FAIL'}
    (out / 'spike-check.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('status', 'spike_exit', 'guest_checks', 'problems', 'seconds')}))
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())

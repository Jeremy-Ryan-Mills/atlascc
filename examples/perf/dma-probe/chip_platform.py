#!/usr/bin/env python3
"""The TL100 CHIP platform files for the probe, made as atlas-mlir makes them for a deployment chip.elf.

    chip_platform.py prepare OUT       write OUT/platform/{crt0.S,trap.S,chip.ld,tile_pmu*.h,settings.json,flags}
    chip_platform.py qualify OUT ELF   check the linked ELF; write OUT/qualification.json

Everything comes from atlas-mlir (python/ on PYTHONPATH), so the probe gets the startup, linker layout, PMU
headers and board settings of the TL100 deployments (`deployment_link.objects`, the recipe of a deployment
`chip.elf`):

  board settings   atlas_mlir.deploy.board_settings('ddr', f2_pmu=True): 500 MHz, 115200 baud, tohost
  crt0.S, trap.S   Baremetal-IDE glossy sources with deployment_link's scalar-entry edits (_SCALAR_ENTRY;
                   trap entry keeps MPP), replacing glossy's copies in the build
  chip.ld          atlas_mlir_native.deployment_platform._platform_linker (symbolic stack/heap): HOST
                   0x80000000 + 256 MiB with an 8 KiB stack and no heap, WINDOW 0x90000000 + 768 MiB (the
                   probe's DMA sweeps; nothing is linked there)
  PMU headers      atlas_mlir.deployment_pmu.stage_headers from ATLAS_F2_PMU_PLATFORM (the TL100 image's
                   platform.json), which checks the image's pinned header digests

`qualify` runs deployment_link's startup check (UART set up before main, trap vector without the LBR CSR,
Shuttle core errata) and generated-frame stack bound, then checks the entry, loads, symbolic heap/stack
and the linked clock against the settings.
"""

import hashlib
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

HOST, HOST_BYTES = 0x80000000, 256 << 20
WINDOW, WINDOW_BYTES = 0x90000000, 768 << 20
STACK, HEAP = 8192, 0


def prepare(out, ide):
    from atlas_mlir.deploy import board_settings
    from atlas_mlir.deployment_link import _DETERMINISTIC_ARCHIVES, _SCALAR_ENTRY
    from atlas_mlir.deployment_pmu import stage_headers
    from atlas_mlir_native.c_runtime import IMAGE_SECTION
    from atlas_mlir_native.deployment_platform import PARAMETER_SECTION, WINDOW_SECTION, _platform_linker

    if not os.environ.get('ATLAS_F2_PMU_PLATFORM'):
        raise SystemExit('ATLAS_F2_PMU_PLATFORM must name the staged platform.json of the TL100 image')
    platform = out / 'platform'
    platform.mkdir(parents=True, exist_ok=True)
    sources = {}
    # The edits atlas-mlir's deployment_link.objects makes to glossy's startup (it exposes no function for them):
    # the host launches in M-mode, so trap entry already records MPP.
    for member, pattern, replacement in (
            ('startup/crt0.S', r'(?m)^(_start:\n[ \t]*\.cfi_startproc)[ \t]*$', r'\1' + _SCALAR_ENTRY),
            ('trap/trap.S', r'(?m)^[ \t]*li t0, MSTATUS_MPP\n[ \t]*csrs mstatus, t0$', '')):
        source = ide / 'glossy' / 'src' / member
        text, count = re.subn(pattern, replacement, source.read_text())
        if member == 'startup/crt0.S' and count == 1:
            text, count = re.subn(r'(?m)^[ \t]*li t0, \(MSTATUS_FS \| MSTATUS_XS \| MSTATUS_VS\)\n'
                                  r'[ \t]*csrs mstatus, t0$', '', text)
        if count != 1:
            raise SystemExit(f'{source}: expected status sequence not found')
        (platform / source.name).write_text(text)
        sources[member] = str(source)
    linker = _platform_linker(HOST, WINDOW, HOST_BYTES, WINDOW_BYTES, {'stack': STACK, 'heap': HEAP}, hex(WINDOW),
                              WINDOW_SECTION, IMAGE_SECTION, PARAMETER_SECTION, symbolic=True)
    (platform / 'chip.ld').write_bytes(linker)
    pmu = stage_headers(ide, platform)
    settings = board_settings('ddr', f2_pmu=True)
    flags = f"-DSYS_CLK_FREQ={settings['clock_hz']} -DMTIME_FREQ={settings['mtime_hz']} -DGLOSSY_NO_LBR_CSR"
    (platform / 'flags').write_text(flags + '\n')
    (platform / 'archives.cmake').write_text(_DETERMINISTIC_ARCHIVES)
    doc = {'settings': settings, 'flags': flags, 'pmu': pmu, 'glossy_sources': sources,
           'host': [HOST, HOST_BYTES], 'window': [WINDOW, WINDOW_BYTES], 'stack': STACK, 'heap': HEAP,
           'platform_json': os.environ['ATLAS_F2_PMU_PLATFORM']}
    (platform / 'settings.json').write_text(json.dumps(doc, indent=1) + '\n')
    print(json.dumps({'baud': settings['receiver_baud'], 'clock_hz': settings['clock_hz'], 'pmu': pmu['profile'],
                      'agfi': pmu['agfi']}))


def qualify(out, elf, objects):
    from atlas_mlir.deployment_link import _elf_symbols, _startup_check, generated_stack

    doc = json.loads((out / 'platform' / 'settings.json').read_text())
    raw = elf.read_bytes()
    entry, phoff = struct.unpack_from('<QQ', raw, 24)
    phsize, phcount = struct.unpack_from('<HH', raw, 54)
    problems = []
    loads = []
    for i in range(phcount):
        kind, flags, offset, address, physical, size, memory, _ = struct.unpack_from('<II6Q', raw, phoff + i * phsize)
        if kind == 1 and memory:
            loads.append(dict(address=address, file_bytes=size, memory_bytes=memory, flags=flags))
            if not (HOST <= address and address + memory <= HOST + HOST_BYTES):
                problems.append(f'load at {address:#x} outside the host region')
    if entry != HOST:
        problems.append(f'entry {entry:#x} != {HOST:#x}')
    sections, symbols = _elf_symbols(raw)
    code = [(address, raw[offset:offset + size]) for _, kind, flags, address, offset, size, *_ in sections
            if flags & 4 and size and kind != 8]
    startup = _startup_check(elf, code=code, entry=entry)
    value, size, index = symbols['sys_clk_freq']
    section = sections[index]
    clock = int.from_bytes(raw[section[4] + value - section[3]:section[4] + value - section[3] + size], 'little')
    if clock != doc['settings']['clock_hz']:
        problems.append(f'linked sys_clk_freq {clock} != {doc["settings"]["clock_hz"]}')
    reservations = {n: symbols[n][0] for n in ('__heap_start', '__heap_end', '__stack_start', '__stack_end', '__sp')}
    host_end = max(row['address'] + row['memory_bytes'] for row in loads)
    if not (host_end <= reservations['__heap_start'] <= reservations['__stack_start'] < reservations['__sp'] <= WINDOW
            and reservations['__stack_end'] - reservations['__stack_start'] == STACK):
        problems.append('heap/stack reservations are not symbolic and inside the host region')
    stack = generated_stack(objects, shutil.which('riscv64-unknown-elf-readelf'))
    if stack['generated_stack_bytes'] > STACK:
        problems.append(f'generated frames may use {stack["generated_stack_bytes"]} B > {STACK} B stack')
    record = {'schema': 'atlascc.dma_probe.chip_qualification', 'elf': str(elf),
              'sha256': hashlib.sha256(raw).hexdigest(), 'entry': entry, 'loads': loads, 'clock_hz': clock,
              'receiver_baud': doc['settings']['receiver_baud'], 'startup_qualification': startup,
              'host_reservations': reservations, 'host_usage': stack, 'pmu': doc['pmu'],
              'problems': problems, 'status': 'PASS' if not problems else 'FAIL'}
    (out / 'qualification.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({k: record[k] for k in ('status', 'problems')} |
                     {'generated_stack_bytes': stack['generated_stack_bytes'], 'startup': startup}))
    return 0 if not problems else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) >= 2 and argv[0] == 'prepare':
        ide = Path(os.environ.get('BAREMETAL_IDE', '')).resolve()
        return prepare(Path(argv[1]).resolve(), ide)
    if len(argv) >= 3 and argv[0] == 'qualify':
        return qualify(Path(argv[1]).resolve(), Path(argv[2]).resolve(), [Path(p) for p in argv[3:]])
    raise SystemExit(__doc__)


if __name__ == '__main__':
    raise SystemExit(main())

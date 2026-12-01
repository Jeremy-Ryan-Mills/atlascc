"""Sparse step images: the zero spans a step ELF clears at startup, and the bytes a loader then leaves out."""
from pathlib import Path
import re
import struct
import tempfile
import unittest

from atlas_mlir.chiprunner.composed_sim import elf_loads, step_loads
from atlascc.runner.composed_tcl import TclTransport

HOST, WINDOW = 0x08000000, 0x200c0000


def elf(segments, table=None):
    """ELF64 RISC-V image, one PT_LOAD per (address, flags, data), with an optional cleared-span table symbol in the
    first segment's trailing bytes."""
    raw = bytearray(64 + 56 * len(segments)); raw[:6] = b'\x7fELF\x02\x01'
    struct.pack_into('<H', raw, 18, 243); struct.pack_into('<QQ', raw, 24, HOST, 64); struct.pack_into('<HH', raw, 54, 56, len(segments))
    symbol = None
    for i, (address, flags, data) in enumerate(segments):
        if i == 0 and table is not None:
            words = b''.join(struct.pack('<QQ', *span) for span in [*table, (0, 0)])
            symbol = (address + len(data), len(words)); data = data + words
        struct.pack_into('<IIQQQQQQ', raw, 64 + 56 * i, 1, flags, len(raw), address, address, len(data), len(data), 8)
        raw += data
    if symbol is None:
        return bytes(raw)
    strings = b'\0atlas_window_zero\0'
    symbols = bytes(24) + struct.pack('<IBBHQQ', 1, 0x11, 0, 1, *symbol)
    strings_at = len(raw); raw += strings
    symbols_at = len(raw); raw += symbols
    sections_at = len(raw)
    raw += bytes(64)
    raw += struct.pack('<IIQQQQIIQQ', 0, 2, 0, 0, symbols_at, len(symbols), 2, 1, 8, 24)
    raw += struct.pack('<IIQQQQIIQQ', 0, 3, 0, 0, strings_at, len(strings), 0, 0, 1, 0)
    struct.pack_into('<Q', raw, 40, sections_at); struct.pack_into('<HHH', raw, 58, 64, 3, 0)
    return bytes(raw)


def window_image():
    """Scratch zeros at +0, an input (zeros, the runner writes it) at +256, data at +320, output poison at +512, and
    scratch zeros at +576."""
    return bytes(256) + bytes(64) + b'\x07' * 192 + b'\xa5' * 64 + bytes(448)


class TclLoadTests(unittest.TestCase):
    def test_step_loads_its_sparse_image_and_other_images_load_as_packaged(self):
        class RPC:
            timeout, broken = 1, False
            def __init__(self): self.commands = []
            def command(self, text): self.commands.append(text); return ''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = elf([(HOST, 5, b'\x13' * 32), (WINDOW, 6, window_image())], [(WINDOW, 256), (WINDOW + 576, 448)])
            (root / 'step.elf').write_bytes(raw)
            (root / 'plain.elf').write_bytes(elf([(HOST, 5, b'\x13' * 32), (WINDOW, 6, b'\x01' * 64)]))
            rpc = RPC(); transport = TclTransport(root, root, {}, rpc=rpc)
            region = dict(kind='elf', elf='step.elf', inputs=[dict(address=WINDOW + 256, bytes=64)], weights=[],
                          outputs=[dict(address=WINDOW + 512, bytes=64)])
            transport.prepare(region)
            transport.prepare(dict(region, elf='plain.elf'))
            loaded = [re.fullmatch(r'(load|verify)_image \{([^}]+)\}', text).groups() for text in rpc.commands[1:]]
            image = Path(loaded[0][1])
            self.assertEqual(loaded, [('load', str(image)), ('verify', str(image)),
                                      ('load', str(root / 'plain.elf')), ('verify', str(root / 'plain.elf'))])
            expected = step_loads(raw, [(WINDOW + 256, 64), (WINDOW + 512, 64)])[0]
            self.assertEqual([(a, d) for a, d, *_ in elf_loads(image.read_bytes())[1]], [(a, d) for a, d, *_ in expected])
            self.assertEqual(elf_loads(image.read_bytes())[0], HOST)


if __name__ == '__main__':
    unittest.main()

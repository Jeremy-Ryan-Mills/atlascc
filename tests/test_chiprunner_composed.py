"""Runner protocol tests, distinct from model/ELF integration qualification."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest


def inventory(root):
    names=['manifest.json','device.fs','host.elf','input.bin','weight.bin','a.bin','b.bin']
    (root/'SHA256SUMS').write_text(''.join(hashlib.sha256((root/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names))


def fixture(root):
    for name,data in {'device.fs':b'protocol stub','host.elf':b'protocol stub','input.bin':b'\x02','weight.bin':b'\x03','a.bin':b'\x06','b.bin':b'\x07'}.items():
        (root/name).write_bytes(data)
    address=0x200c0000
    regions=[dict(id='a',kind='device',program='device.fs',inputs=[dict(id='x',address=address,bytes=1,file='input.bin')],weights=[dict(id='w',address=address+1,bytes=1,file='weight.bin')],outputs=[dict(id='y',address=address+2,bytes=1,reference='a.bin')]),dict(id='b',kind='host',elf='host.elf',inputs=[dict(id='x',address=address,bytes=1,source=dict(region='a',output='y'))],outputs=[dict(id='y',address=address+2,bytes=1,reference='b.bin')])]
    (root/'manifest.json').write_text(json.dumps(dict(composed=dict(regions=regions))))
    raw=bytearray(184); raw[:6]=b'\x7fELF\x02\x01'; struct.pack_into('<H',raw,18,243); struct.pack_into('<QQ',raw,24,0x08000000,64); struct.pack_into('<HH',raw,54,56,1); struct.pack_into('<IIQQQQQQ',raw,64,1,5,120,0x08000000,0x08000000,64,64,8)
    (root/'host.elf').write_bytes(raw)
    manifest=json.loads((root/'manifest.json').read_text()); manifest['composed']['regions'][1].update(entry=0x08000000,status=dict(address=0x0800f000,done_value=1))
    (root/'manifest.json').write_text(json.dumps(manifest)); inventory(root)


def elf(entry, segments):
    """ELF64 RISC-V image with one PT_LOAD per (address, flags, data) segment."""
    table=64+56*len(segments); raw=bytearray(table); raw[:6]=b'\x7fELF\x02\x01'
    struct.pack_into('<H',raw,18,243); struct.pack_into('<QQ',raw,24,entry,64); struct.pack_into('<HH',raw,54,56,len(segments))
    for i,(address,flags,data) in enumerate(segments):
        struct.pack_into('<IIQQQQQQ',raw,64+56*i,1,flags,len(raw),address,address,len(data),len(data),8); raw+=data
    return bytes(raw)


class PersistentTclTests(unittest.TestCase):
    def test_one_session_loads_and_verifies_before_staging(self):
        from atlascc.runner.composed_tcl import TclTransport
        class RPC:
            timeout=1
            broken=False
            def __init__(self): self.commands=[]; self.memory={}
            def command(self,text):
                import re
                self.commands.append(text)
                match=re.fullmatch(r'(load_image|verify_image|dump_image) \{([^}]+)\}(?: (0x[0-9a-f]+) (bin|[0-9]+))?',text)
                if match and match[3]:
                    op,path,address,tail=match.groups(); address=int(address,16)
                    if op=='load_image':
                        for i,b in enumerate(Path(path).read_bytes()): self.memory[address+i]=b
                    elif op=='dump_image': Path(path).write_bytes(bytes(self.memory[address+i] for i in range(int(tail))))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'app.elf').write_bytes(b'packaging stub')
            rpc=RPC(); transport=TclTransport(root,root,{},rpc=rpc)
            region=dict(kind='host',elf='app.elf',entry=0x08000000,status=dict(address=0x0800f000,done_value=1))
            for value in (b'first',b'second'):
                transport.prepare(region); transport.write(0x200c0000,value)
                self.assertEqual(transport.read(0x200c0000,len(value)),value)
                transport.launch(region); transport.write(0x0800f000,(1).to_bytes(8,'little'))
                transport.wait(region,1)
            transport.close()
            self.assertEqual(rpc.commands.count('reset halt'),1)
            self.assertEqual(rpc.commands.count('resume 0x8000000'),2)
            self.assertEqual(rpc.commands.count('load_image {'+str(root/'app.elf')+'}'),2)


if __name__=='__main__': unittest.main()

"""Apply offset-based copies only in the isolated AWQ service."""
import os
import struct
from pathlib import Path


def install():
    from lmdeploy.pytorch.engine.executor import mp_executor as mp
    cls = mp.SharedBuffer
    original_pack = cls.pack_data
    original_receive = cls._receive_step1
    block = mp.SHARED_BLOCK_SIZE
    # Once per process and side, outside the measured trajectories during smoke.
    seen = set()
    def witness(side, size):
        if side not in seen:
            seen.add(side)
            out = Path(os.environ['AWQ_COPY_EVIDENCE'])/f'{side}-{os.getpid()}.txt'
            out.write_text(f'{size} {block}\n')

    def pack(self, data, receiver_mask):
        if not isinstance(data, dict) or data.get('method') != 'forward_async':
            yield from original_pack(self, data, receiver_mask)
            return
        inputs = data['args'][0]['inputs']
        if inputs is None or inputs.is_decoding or inputs.vision_inputs is None:
            yield from original_pack(self, data, receiver_mask)
            return
        raw = mp.pickle.dumps(data, protocol=mp.pickle.HIGHEST_PROTOCOL)
        view = memoryview(raw)
        size = len(view)
        witness('send', size)
        header = struct.pack('II', size, receiver_mask)
        for offset in range(0, size, block):
            chunk = view[offset:offset + block]
            with self.acquire_buf() as buf:
                buf[:mp.HEAD_SIZE] = header
                buf[mp.HEAD_SIZE:mp.HEAD_SIZE + len(chunk)] = chunk
                yield buf

    def receive(self, first, is_receiver, remaining):
        if not is_receiver or not remaining:
            return original_receive(self, first, is_receiver, remaining)
        size = len(first) + remaining
        witness('receive', size)
        out = bytearray(size)
        view = memoryview(out)
        offset = len(first)
        view[:offset] = first
        while offset < size:
            with self.notifier.wait(), self.acquire_buf() as buf:
                n = min(size-offset, block)
                view[offset:offset+n] = buf[mp.HEAD_SIZE:mp.HEAD_SIZE+n]
                offset += n
        return mp.pickle.loads(out)

    cls.pack_data = pack
    cls._receive_step1 = receive

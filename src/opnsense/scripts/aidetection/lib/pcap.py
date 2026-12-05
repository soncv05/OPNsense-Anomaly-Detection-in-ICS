import collections
import os
import select
import socket
import struct
import subprocess
import threading
import time

PCAP_MAGIC = {
    b'\xd4\xc3\xb2\xa1': ('<', 1e-6),
    b'\xa1\xb2\xc3\xd4': ('>', 1e-6),
    b'\x4d\x3c\xb2\xa1': ('<', 1e-9),
    b'\xa1\xb2\x3c\x4d': ('>', 1e-9),
}
MAX_RECORD = 1 << 20


class PcapError(Exception):
    pass


class SourceError(Exception):
    pass


class PcapStreamReader:
    """Classic pcap reader for a byte stream (pipe or file); yields None when `timeout` passes without data."""

    def __init__(self, stream, timeout=None):
        self.fd = stream if isinstance(stream, int) else stream.fileno()
        self.timeout = timeout
        self.buf = bytearray()
        self.pos = 0
        self.linktype = None
        self.endian = None
        self.ts_scale = None
        self.eof = False
        self.truncated = False

    def _fill(self, timeout):
        if timeout is not None:
            ready, _, _ = select.select([self.fd], [], [], timeout)
            if not ready:
                return 'timeout'
        data = os.read(self.fd, 65536)
        if not data:
            self.eof = True
            return 'eof'
        if self.pos:
            del self.buf[:self.pos]
            self.pos = 0
        self.buf += data
        return 'data'

    def _parse_header(self):
        if len(self.buf) - self.pos < 24:
            return False
        head = bytes(self.buf[self.pos:self.pos + 24])
        if head[:4] not in PCAP_MAGIC:
            raise PcapError('not a classic pcap stream (magic %s)' % head[:4].hex())
        self.endian, self.ts_scale = PCAP_MAGIC[head[:4]]
        network = struct.unpack(self.endian + 'I', head[20:24])[0]
        self.linktype = network & 0xFFFF
        self.pos += 24
        return True

    def read_header(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._parse_header():
            remaining = None if deadline is None else max(deadline - time.monotonic(), 0)
            state = self._fill(remaining)
            if state == 'eof':
                raise PcapError('stream closed before pcap header was complete')
            if state == 'timeout':
                raise TimeoutError('no pcap header within %.1f s' % timeout)
        return self.linktype

    def _next_record(self):
        avail = len(self.buf) - self.pos
        if avail < 16:
            return None
        ts_sec, ts_frac, incl, _orig = struct.unpack(self.endian + 'IIII', self.buf[self.pos:self.pos + 16])
        if incl > MAX_RECORD:
            raise PcapError('corrupt record length %d' % incl)
        if avail < 16 + incl:
            return None
        start = self.pos + 16
        frame = bytes(self.buf[start:start + incl])
        self.pos = start + incl
        return ts_sec + ts_frac * self.ts_scale, frame

    def records(self):
        while self.linktype is None:
            if self._parse_header():
                break
            state = self._fill(self.timeout)
            if state == 'timeout':
                yield None
            elif state == 'eof':
                self.truncated = len(self.buf) > self.pos
                return
        while True:
            rec = self._next_record()
            if rec is not None:
                yield rec
                continue
            state = self._fill(self.timeout)
            if state == 'timeout':
                yield None
            elif state == 'eof':
                self.truncated = len(self.buf) > self.pos
                return


class PacketSource:
    finite = False    # True: the end of frames() is the normal end of the session (capture files)

    def open(self):
        """Block until the capture is live; raise SourceError otherwise."""
        raise NotImplementedError

    def frames(self):
        """Yield (ts, linktype, frame) tuples, or None on idle timeout; return when the source closes."""
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    def describe_exit(self):
        return ''


class TcpdumpSource(PacketSource):
    """Live capture of every frame on `interface` (optionally narrowed by a BPF filter expression)."""

    TCPDUMP = '/usr/sbin/tcpdump'

    def __init__(self, interface, bpf='', timeout=1.0, startup_timeout=10.0):
        self.interface = interface
        self.bpf = (bpf or '').strip()
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.proc = None
        self.reader = None
        self.stderr_lines = collections.deque(maxlen=20)

    def _drain_stderr(self):
        for line in self.proc.stderr:
            self.stderr_lines.append(line.decode(errors='replace').rstrip())

    def stderr_text(self):
        return ' | '.join(l for l in self.stderr_lines if l)

    def open(self):
        try:
            socket.if_nametoindex(self.interface)
        except (OSError, ValueError):
            raise SourceError('interface %r does not exist' % self.interface)
        try:
            self.proc = subprocess.Popen(
                [self.TCPDUMP, '-i', self.interface, '-n', '-U', '--immediate-mode', '-w', '-'] + ([self.bpf] if self.bpf else []),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except OSError as e:
            raise SourceError('cannot run tcpdump: %s' % e)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        self.reader = PcapStreamReader(self.proc.stdout, self.timeout)
        try:
            self.reader.read_header(self.startup_timeout)
        except (PcapError, TimeoutError) as e:
            self.close()
            self.wait(2)
            time.sleep(0.1)
            raise SourceError('tcpdump failed to start: %s' % (self.stderr_text() or e))

    def frames(self):
        for item in self.reader.records():
            yield None if item is None else (item[0], self.reader.linktype, item[1])

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def wait(self, timeout):
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return self.proc.wait()

    def describe_exit(self):
        code = self.wait(2)
        time.sleep(0.1)
        return 'tcpdump exited with code %s: %s' % (code, self.stderr_text() or 'no output')


class PcapFileSource(PacketSource):
    """Offline analysis of a capture file; frames keep their capture timestamps."""

    finite = True

    def __init__(self, path):
        self.path = path
        self.fh = None
        self.reader = None
        self.closed = False

    def open(self):
        try:
            self.fh = open(self.path, 'rb')
        except OSError as e:
            raise SourceError('cannot open %s: %s' % (self.path, e))
        self.reader = PcapStreamReader(self.fh)
        try:
            self.reader.read_header()
        except PcapError as e:
            self.close()
            raise SourceError('%s: %s' % (self.path, e))

    def frames(self):
        for item in self.reader.records():
            if self.closed:
                return
            yield item[0], self.reader.linktype, item[1]

    def close(self):
        self.closed = True
        if self.fh is not None:
            self.fh.close()
            self.fh = None

    def describe_exit(self):
        return 'end of %s%s' % (self.path, ' (truncated)' if self.reader is not None and self.reader.truncated else '')

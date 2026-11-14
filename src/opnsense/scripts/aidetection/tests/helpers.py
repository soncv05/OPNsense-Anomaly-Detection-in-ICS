import os
import socket
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')


def modbus(trans_id=1, unit_id=1, func_code=3, data=b'\x00\x00\x00\x0a'):
    return struct.pack('!HHHBB', trans_id, 0, len(data) + 2, unit_id, func_code) + data


def ipv4_tcp(payload=b'', src='10.0.0.1', dst='10.0.0.2', sport=40000, dport=502, ip_id=1, ttl=64,
             frag=0x4000, flags=0x18, window=1024, tcp_options=b''):
    doff = (20 + len(tcp_options)) // 4
    tcp = struct.pack('!HHIIBBHHH', sport, dport, 1, 1, doff << 4, flags, window, 0, 0) + tcp_options + payload
    ip = struct.pack('!BBHHHBBH4s4s', 0x45, 0, 20 + len(tcp), ip_id, frag, ttl, 6, 0,
                     socket.inet_aton(src), socket.inet_aton(dst))
    return ip + tcp


def ethernet(ip, vlans=(), pad=True):
    frame = b'\x02' * 6 + b'\x04' * 6
    for vid in vlans:
        frame += struct.pack('!HH', 0x8100, vid)
    frame += b'\x08\x00' + ip
    if pad and len(frame) < 60:
        frame += b'\x00' * (60 - len(frame))
    return frame


def null_frame(ip, endian='<'):
    return struct.pack(endian + 'I', 2) + ip


def pcap_header(linktype=1, endian='<', nano=False):
    magic = 0xa1b23c4d if nano else 0xa1b2c3d4
    return struct.pack(endian + 'IHHiIII', magic, 2, 4, 0, 0, 262144, linktype)


def pcap_record(ts_sec, ts_frac, frame, endian='<'):
    return struct.pack(endian + 'IIII', ts_sec, ts_frac, len(frame), len(frame)) + frame


def pcap_bytes(frames, linktype=1, endian='<', nano=False):
    out = pcap_header(linktype, endian, nano)
    for i, frame in enumerate(frames):
        out += pcap_record(1700000000 + i, 250000 if not nano else 250000000, frame, endian)
    return out

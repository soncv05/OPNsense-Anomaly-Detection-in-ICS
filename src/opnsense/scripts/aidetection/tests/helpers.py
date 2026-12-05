import os
import socket
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')
MAC_A = b'\x02\x00\x00\x00\x00\x0a'
MAC_B = b'\x02\x00\x00\x00\x00\x0b'


def modbus(trans_id=1, unit_id=1, func_code=3, data=b'\x00\x00\x00\x0a'):
    return struct.pack('!HHHBB', trans_id, 0, len(data) + 2, unit_id, func_code) + data


def ipv4(proto, l4, src='10.0.0.1', dst='10.0.0.2', ip_id=1, ttl=64, frag=0x4000, total=None):
    return struct.pack('!BBHHHBBH4s4s', 0x45, 0, total or 20 + len(l4), ip_id, frag, ttl, proto, 0,
                       socket.inet_aton(src), socket.inet_aton(dst)) + l4


def ipv4_tcp(payload=b'', src='10.0.0.1', dst='10.0.0.2', sport=40000, dport=502, ip_id=1, ttl=64,
             frag=0x4000, flags=0x18, window=1024, tcp_options=b'', seq=1, ack=1):
    doff = (20 + len(tcp_options)) // 4
    tcp = struct.pack('!HHIIBBHHH', sport, dport, seq, ack, doff << 4, flags, window, 0, 0) + tcp_options + payload
    return ipv4(6, tcp, src, dst, ip_id, ttl, frag)


def ipv4_icmp(payload=b'\x00' * 32, src='10.0.0.1', dst='10.0.0.2', frag=0x0000, ttl=64):
    return ipv4(1, struct.pack('!BBHHH', 8, 0, 0, 1, 1) + payload, src, dst, ttl=ttl, frag=frag)


def ipv4_udp(payload=b'\x00' * 8, src='10.0.0.1', dst='10.0.0.2', sport=1234, dport=7):
    return ipv4(17, struct.pack('!HHHH', sport, dport, 8 + len(payload), 0) + payload, src, dst)


def ethernet(ip, vlans=(), pad=True, src=MAC_A, dst=MAC_B, ethertype=0x0800):
    frame = dst + src
    for vid in vlans:
        frame += struct.pack('!HH', 0x8100, vid)
    frame += struct.pack('!H', ethertype) + ip
    if pad and len(frame) < 60:
        frame += b'\x00' * (60 - len(frame))
    return frame


def arp(op=1, src=MAC_A, dst=b'\xff' * 6, spa='10.0.0.1', tpa='10.0.0.2'):
    body = struct.pack('!HHBBH6s4s6s4s', 1, 0x0800, 6, 4, op, src, socket.inet_aton(spa),
                       b'\x00' * 6 if op == 1 else dst, socket.inet_aton(tpa))
    return ethernet(body, src=src, dst=dst, ethertype=0x0806)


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

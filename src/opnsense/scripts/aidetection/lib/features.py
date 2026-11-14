import socket
from dataclasses import dataclass

LINKTYPE_NULL = 0
LINKTYPE_ETHERNET = 1
LINKTYPE_RAW = 101
LINKTYPE_LOOP = 108
RAW_LINKTYPES = (LINKTYPE_RAW, 12, 14)
VLAN_ETHERTYPES = (0x8100, 0x88A8, 0x9100)
AF_INET_VALUES = (2, 2 << 24)


@dataclass
class PacketRecord:
    ts: float
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    trans_id: int
    unit_id: int
    func_code: int
    bytes30: bytes


class ModbusFeatureExtractor:
    """IPv4 + TCP + matching port + non-empty payload -> the 30 bytes used at training time (design 7.2)."""

    def __init__(self, port=502):
        self.port = int(port)

    @staticmethod
    def ip_offset(linktype, frame):
        if linktype == LINKTYPE_ETHERNET:
            off = 12
            if len(frame) < off + 2:
                return None
            etype = int.from_bytes(frame[off:off + 2], 'big')
            while etype in VLAN_ETHERTYPES and len(frame) >= off + 6:
                off += 4
                etype = int.from_bytes(frame[off:off + 2], 'big')
            return off + 2 if etype == 0x0800 else None
        if linktype in (LINKTYPE_NULL, LINKTYPE_LOOP):
            if len(frame) < 4:
                return None
            return 4 if int.from_bytes(frame[:4], 'big') in AF_INET_VALUES else None
        if linktype in RAW_LINKTYPES:
            return 0
        return None

    def extract(self, ts, linktype, frame):
        off = self.ip_offset(linktype, frame)
        if off is None:
            return None
        ip = frame[off:]
        if len(ip) < 20 or ip[0] >> 4 != 4 or ip[9] != 6:
            return None
        ihl = (ip[0] & 0x0F) * 4
        total = int.from_bytes(ip[2:4], 'big')
        if ihl < 20 or total < ihl:
            return None
        if int.from_bytes(ip[6:8], 'big') & 0x3FFF:
            return None  # fragments: MF set or non-zero offset
        tcp = ip[ihl:min(total, len(ip))]
        if len(tcp) < 20:
            return None
        doff = (tcp[12] >> 4) * 4
        if doff < 20:
            return None
        sport = int.from_bytes(tcp[0:2], 'big')
        dport = int.from_bytes(tcp[2:4], 'big')
        if self.port not in (sport, dport):
            return None
        if total - ihl - doff <= 0:
            return None
        payload = tcp[doff:doff + 12]
        b30 = ip[0:10] + tcp[0:4] + tcp[12:16] + payload + b'\x00' * (12 - len(payload))
        return PacketRecord(
            ts=ts,
            src_ip=socket.inet_ntoa(ip[12:16]),
            src_port=sport,
            dst_ip=socket.inet_ntoa(ip[16:20]),
            dst_port=dport,
            trans_id=int.from_bytes(payload[0:2], 'big') if len(payload) >= 2 else None,
            unit_id=payload[6] if len(payload) >= 7 else None,
            func_code=payload[7] if len(payload) >= 8 else None,
            bytes30=bytes(b30),
        )

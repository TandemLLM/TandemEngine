"""Pure-stdlib RFC 6455 WebSocket upgrade and frame loop for `GET /v1/realtime`.

Model-agnostic transport: upgrades a `BaseHTTPRequestHandler` connection to WebSocket, handles
RFC 6455 framing (masking, fragmented messages, Ping/Pong, Close), and dispatches text/binary
messages to a session created by `duplex_factory.create_session()`.
"""

from __future__ import annotations

import base64
import hashlib
import socket
import struct
import threading

WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_WS_PAYLOAD = 4 * 1024 * 1024  # 4 MiB


def compute_accept_key(sec_ws_key: str) -> str:
    digest = hashlib.sha1(sec_ws_key.strip().encode("ascii") + WS_GUID).digest()
    return base64.b64encode(digest).decode("ascii")


def encode_server_frame(opcode: int, payload: bytes) -> bytes:
    """Build an unmasked server-to-client RFC 6455 frame."""
    n = len(payload)
    first = 0x80 | (opcode & 0x0F)
    if n < 126:
        hdr = struct.pack("!BB", first, n)
    elif n < 65536:
        hdr = struct.pack("!BBH", first, 126, n)
    else:
        hdr = struct.pack("!BBQ", first, 127, n)
    return hdr + payload


def _read_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = sock.recv(rem)
        if not b:
            raise EOFError("websocket peer closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def read_client_frame(sock: socket.socket) -> tuple[bool, int, bytes]:
    """Read one client-to-server RFC 6455 frame -> `(fin, opcode, unmasked_payload)`."""
    b0, b1 = _read_exact(sock, 2)
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    if length == 126:
        (length,) = struct.unpack("!H", _read_exact(sock, 2))
    elif length == 127:
        (length,) = struct.unpack("!Q", _read_exact(sock, 8))
    if length > MAX_WS_PAYLOAD:
        raise ValueError(f"websocket frame too large ({length} bytes)")
    mask = _read_exact(sock, 4) if masked else None
    data = _read_exact(sock, length) if length > 0 else b""
    if mask is not None and data:
        # Fast XOR unmasking using 4-byte repeating pattern.
        ba = bytearray(data)
        m0, m1, m2, m3 = mask[0], mask[1], mask[2], mask[3]
        for i in range(0, len(ba) - 3, 4):
            ba[i] ^= m0
            ba[i + 1] ^= m1
            ba[i + 2] ^= m2
            ba[i + 3] ^= m3
        for i in range((len(ba) // 4) * 4, len(ba)):
            ba[i] ^= mask[i & 3]
        data = bytes(ba)
    return fin, opcode, data


def upgrade_and_serve(handler, duplex_factory) -> None:
    """Perform RFC 6455 handshake on `handler` and run the realtime duplex session loop."""
    if duplex_factory is None:
        handler._json(501, {"error": {"message": "realtime duplex is not available for the loaded model",
                                      "type": "not_implemented"}})
        return

    upgrade = (handler.headers.get("Upgrade") or "").strip().lower()
    conn_hdr = (handler.headers.get("Connection") or "").strip().lower()
    ws_key = (handler.headers.get("Sec-WebSocket-Key") or "").strip()
    ws_ver = (handler.headers.get("Sec-WebSocket-Version") or "").strip()
    if upgrade != "websocket" or "upgrade" not in conn_hdr or not ws_key or (ws_ver and ws_ver != "13"):
        handler._json(400, {"error": {"message": "expected RFC 6455 WebSocket upgrade headers",
                                      "type": "invalid_request_error"}})
        return

    accept = compute_accept_key(ws_key)
    sock: socket.socket = handler.connection
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n"
        "\r\n"
    ).encode("ascii")
    try:
        sock.sendall(resp)
    except OSError:
        handler.close_connection = True
        return

    handler.close_connection = True
    send_lock = threading.Lock()

    def _send_raw(opcode: int, payload: bytes) -> None:
        frame = encode_server_frame(opcode, payload)
        with send_lock:
            sock.sendall(frame)

    def send_text(text: str) -> None:
        _send_raw(1, text.encode("utf-8"))

    def send_bin(data: bytes) -> None:
        _send_raw(2, data)

    session = duplex_factory.create_session()
    frag_opcode = 0
    frag_chunks: list[bytes] = []
    try:
        sock.settimeout(None)
        while True:
            fin, opcode, payload = read_client_frame(sock)
            if opcode == 8:  # Close
                try:
                    _send_raw(8, payload[:2])
                except OSError:
                    pass
                break
            if opcode == 9:  # Ping
                _send_raw(10, payload)
                continue
            if opcode == 10:  # Pong
                continue
            if opcode in (1, 2):
                if fin:
                    msg_op, msg_data = opcode, payload
                else:
                    frag_opcode = opcode
                    frag_chunks = [payload]
                    continue
            elif opcode == 0:
                if frag_opcode == 0:
                    break
                frag_chunks.append(payload)
                if not fin:
                    continue
                msg_op, msg_data = frag_opcode, b"".join(frag_chunks)
                frag_opcode = 0
                frag_chunks.clear()
            else:
                break

            if msg_op == 1:
                try:
                    text = msg_data.decode("utf-8")
                except UnicodeDecodeError:
                    send_text('{"type":"duplex.error","message":"invalid UTF-8 frame"}')
                    continue
                session.handle_text(text, send_text, send_bin)
            elif msg_op == 2:
                session.handle_binary(msg_data, send_text, send_bin)
    except (EOFError, OSError, ValueError):
        pass
    finally:
        session.close()

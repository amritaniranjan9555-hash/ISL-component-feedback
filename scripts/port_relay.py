#!/usr/bin/env python3
"""
Tiny TCP relay for the LOGIN node (standard library only; no heavy work):
listens on localhost:<listen_port> and forwards every connection to
<node>:<node_port>. Use it if VS Code cannot forward a port of another host:
VS Code can always forward a localhost port of the machine it is connected to.

    python scripts/port_relay.py 8000 cn03 8000     # then forward localhost:8000 in VS Code
"""

import socket
import sys
import threading


def pipe(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def main():
    listen_port, node, node_port = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", listen_port))          # localhost only: not exposed to other users
    srv.listen(16)
    print(f"relay localhost:{listen_port} -> {node}:{node_port}  (Ctrl+C to stop)", flush=True)
    while True:
        client, _ = srv.accept()
        try:
            upstream = socket.create_connection((node, node_port), timeout=10)
        except OSError as exc:
            print("cannot reach the app:", exc, flush=True)
            client.close()
            continue
        upstream.settimeout(None)
        for a, b in ((client, upstream), (upstream, client)):
            threading.Thread(target=pipe, args=(a, b), daemon=True).start()


if __name__ == "__main__":
    main()

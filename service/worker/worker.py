# worker.py
import os, sys, socket, struct, json
import numpy as np
import pandas as pd

# preload blocks here — this is intentional, worker only signals ready after this
from preload import predict_batch

SOCKET_PATH = os.environ["WORKER_SOCKET"]  # e.g. /tmp/worker_0.sock

def handle(conn):
    # protocol: 4-byte little-endian length prefix, then JSON body
    raw_len = conn.recv(4)
    if not raw_len:
        return
    length = struct.unpack("<I", raw_len)[0]
    body = b""
    while len(body) < length:
        body += conn.recv(length - len(body))
    
    payload = json.loads(body)
    df = pd.DataFrame(payload["instances"])
    ids = df["ID"].tolist()
    scores = predict_batch(df)
    
    result = json.dumps({
        "predictions": [
            {"ID": id_, "prediction": float(s)}
            for id_, s in zip(ids, scores)
        ]
    }).encode()
    
    conn.sendall(struct.pack("<I", len(result)) + result)

if os.path.exists(SOCKET_PATH):
    os.unlink(SOCKET_PATH)

server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(SOCKET_PATH)
server.listen(1)

# signal ready to Go
sys.stdout.write("READY\n")
sys.stdout.flush()

while True:
    conn, _ = server.accept()
    with conn:
        handle(conn)
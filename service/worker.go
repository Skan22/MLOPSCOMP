// worker.go
package main

import (
    "bufio"
    "encoding/binary"
    "encoding/json"
    "fmt"
    "net"
    "os/exec"
    "sync"
	"os"
	"io"
)

type Worker struct {
    cmd    *exec.Cmd
    conn   net.Conn
    socket string
    mu     sync.Mutex  // one request at a time per worker
}

type WorkerPool struct {
    workers []*Worker
    ch      chan *Worker  // available workers channel
}

func NewWorkerPool(n int) *WorkerPool {
    workers := make([]*Worker, n)
    for i := range workers {
        workers[i] = &Worker{
            socket: fmt.Sprintf("/tmp/worker_%d.sock", i),
        }
    }
    return &WorkerPool{
        workers: workers,
        ch:      make(chan *Worker, n),
    }
}

func (p *WorkerPool) Start() {
    var wg sync.WaitGroup
    for _, w := range p.workers {
        wg.Add(1)
        go func(w *Worker) {
            defer wg.Done()
            w.spawn()  // blocks until Python prints READY
            p.ch <- w  // now available
        }(w)
    }
    wg.Wait()  // all workers ready before returning
}

func (w *Worker) spawn() {
    w.cmd = exec.Command("python3", "worker/worker.py")
    w.cmd.Env = append(os.Environ(), "WORKER_SOCKET="+w.socket)
    
    stdout, _ := w.cmd.StdoutPipe()
    w.cmd.Start()
    
    // wait for READY signal
    scanner := bufio.NewScanner(stdout)
    for scanner.Scan() {
        if scanner.Text() == "READY" {
            break
        }
    }
    
    // connect to Unix socket
    conn, err := net.Dial("unix", w.socket)
    if err != nil {
        panic(err)
    }
    w.conn = conn
}

func (p *WorkerPool) Dispatch(req PredictRequest) (*PredictResponse, error) {
    w := <-p.ch          // grab available worker (blocks if all busy)
    defer func() { p.ch <- w }()  // return worker when done
    return w.infer(req)
}

func (w *Worker) infer(req PredictRequest) (*PredictResponse, error) {
    body, _ := json.Marshal(req)
    
    // send: 4-byte length prefix + JSON
    lenBuf := make([]byte, 4)
    binary.LittleEndian.PutUint32(lenBuf, uint32(len(body)))
    w.conn.Write(lenBuf)
    w.conn.Write(body)
    
    // recv: 4-byte length prefix + JSON
    binary.Read(w.conn, binary.LittleEndian, &lenBuf)
    respLen := binary.LittleEndian.Uint32(lenBuf)
    respBody := make([]byte, respLen)
    io.ReadFull(w.conn, respBody)
    
    var resp PredictResponse
    json.Unmarshal(respBody, &resp)
    return &resp, nil
}
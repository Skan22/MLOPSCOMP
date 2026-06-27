// main.go - abbreviated structure
package main

import (
    "encoding/json"
    "log"
    "net/http"
    
    "runtime"
)

type PredictRequest struct {
    Instances []map[string]interface{} `json:"instances"`
}

type PredictResponse struct {
    Predictions []Prediction `json:"predictions"`
}

type Prediction struct {
    ID         interface{} `json:"ID"`
    Prediction float64     `json:"prediction"`
}
var pool *WorkerPool
var healthy bool

func main() {
    numWorkers := runtime.NumCPU()  // one Python worker per core
    
    pool = NewWorkerPool(numWorkers)
    pool.Start()  // spawns Python processes, waits for READY signals
    
    healthy = true
    
    http.HandleFunc("/health", healthHandler)
    http.HandleFunc("/predict", predictHandler)
    log.Fatal(http.ListenAndServe(":8080", nil))
}

func healthHandler(w http.ResponseWriter, r *http.Request) {
    if !healthy {
        w.WriteHeader(http.StatusServiceUnavailable)
        return
    }
    w.Header().Set("Content-Type", "application/json")
    w.Write([]byte(`{"status":"ok"}`))
}

func predictHandler(w http.ResponseWriter, r *http.Request) {
    var req PredictRequest
    if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
        http.Error(w, "bad request", 400)
        return
    }
    
    resp, err := pool.Dispatch(req)
    if err != nil {
        http.Error(w, "inference error", 500)
        return
    }
    
    w.Header().Set("Content-Type", "application/json")
    json.NewEncoder(w).Encode(resp)
}
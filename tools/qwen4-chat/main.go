// qwen4-chat: minimal HTTP wrapper around the Blood Qwen4 SERVE child.
// One POST /chat with {"prompt":"...", "max_tokens":N}; returns reply text,
// token count, ms, and first-token latency. Standard library only.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type config struct {
	listen  string
	blood   string
	shard1  string
	shard2  string
	maxOut  int
	maxBody int64
}

type chatRequest struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
}

type chatResponse struct {
	Reply              string  `json:"reply"`
	Tokens             int     `json:"tokens"`
	Ms                 float64 `json:"ms"`
	FirstTokenMs       float64 `json:"first_token_ms"`
	EncodeMs           float64 `json:"encode_ms"`
	PrefillMs          float64 `json:"prefill_ms"`
	PromptTokens       int     `json:"prompt_tokens"`
	TokensPerS         float64 `json:"tokens_per_s"`
	PrefillTokensPerS  float64 `json:"prefill_tokens_per_s"`
}

type server struct {
	cfg config

	mu     sync.Mutex
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Reader
	alive  bool
}

func (s *server) startChild() error {
	cmd := exec.Command(s.cfg.blood, s.cfg.shard1, s.cfg.shard2, "SERVE", "", "", "0")
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return err
	}
	s.cmd = cmd
	s.stdin = stdin
	s.stdout = bufio.NewReaderSize(stdoutPipe, 64*1024)
	s.alive = true
	log.Printf("blood child started pid=%d", cmd.Process.Pid)
	go func() {
		err := cmd.Wait()
		log.Printf("blood child exited: %v", err)
		s.mu.Lock()
		s.alive = false
		s.mu.Unlock()
	}()
	return nil
}

func (s *server) chat(prompt string, maxTokens int) (chatResponse, int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.alive || s.cmd == nil || s.stdin == nil || s.stdout == nil {
		return chatResponse{}, http.StatusServiceUnavailable, errors.New("blood child is not running")
	}
	header := fmt.Sprintf("%d %d\n", maxTokens, len(prompt))
	if _, err := io.WriteString(s.stdin, header); err != nil {
		s.alive = false
		return chatResponse{}, http.StatusBadGateway, fmt.Errorf("write request header: %w", err)
	}
	if _, err := io.WriteString(s.stdin, prompt); err != nil {
		s.alive = false
		return chatResponse{}, http.StatusBadGateway, fmt.Errorf("write prompt: %w", err)
	}
	line, err := s.stdout.ReadString('\n')
	if err != nil {
		s.alive = false
		return chatResponse{}, http.StatusBadGateway, fmt.Errorf("read response header: %w", err)
	}
	line = strings.TrimRight(line, "\r\n")
	if strings.HasPrefix(line, "ERR ") {
		return chatResponse{}, http.StatusInternalServerError, errors.New(strings.TrimPrefix(line, "ERR "))
	}
	fields := strings.Fields(line)
	if len(fields) != 8 || fields[0] != "OK" {
		s.alive = false
		return chatResponse{}, http.StatusBadGateway, fmt.Errorf("bad response header %q", line)
	}
	var vals [7]int64
	for i := 0; i < 7; i++ {
		v, err := strconv.ParseInt(fields[i+1], 10, 64)
		if err != nil || v < 0 {
			return chatResponse{}, http.StatusBadGateway, fmt.Errorf("bad response number %q", fields[i+1])
		}
		vals[i] = v
	}
	// OK prompt_tokens reply_tokens encode_us prefill_us first_us total_us reply_len
	ptok, rtok, encUS, preUS, firstUS, totalUS, replyLen := vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]
	if replyLen > int64(s.cfg.maxOut) {
		return chatResponse{}, http.StatusBadGateway, fmt.Errorf("reply frame too large: %d", replyLen)
	}
	reply := make([]byte, replyLen)
	if _, err := io.ReadFull(s.stdout, reply); err != nil {
		s.alive = false
		return chatResponse{}, http.StatusBadGateway, fmt.Errorf("read reply: %w", err)
	}
	totalMS := float64(totalUS) / 1000.0
	preMS := float64(preUS) / 1000.0
	resp := chatResponse{
		Reply:         string(reply),
		Tokens:        int(rtok),
		Ms:            round3(totalMS),
		FirstTokenMs:  round3(float64(firstUS) / 1000.0),
		EncodeMs:      round3(float64(encUS) / 1000.0),
		PrefillMs:     round3(preMS),
		PromptTokens:  int(ptok),
		TokensPerS:    0,
		PrefillTokensPerS: 0,
	}
	if totalUS > 0 {
		resp.TokensPerS = round3(float64(rtok) * 1e6 / float64(totalUS))
	}
	if preUS > 0 {
		resp.PrefillTokensPerS = round3(float64(ptok) * 1e6 / float64(preUS))
	}
	return resp, http.StatusOK, nil
}

func round3(v float64) float64 {
	return math.Round(v*1000) / 1000
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func main() {
	cfg := config{}
	flag.StringVar(&cfg.listen, "listen", "0.0.0.0:8090", "address to listen on")
	flag.StringVar(&cfg.blood, "blood", "/data/local/tmp/qwen4chat/qwen4_chat", "Blood SERVE binary")
	flag.StringVar(&cfg.shard1, "shard1", "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", "first GGUF shard")
	flag.StringVar(&cfg.shard2, "shard2", "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", "second GGUF shard")
	flag.IntVar(&cfg.maxOut, "max-out", 64<<20, "maximum reply bytes accepted from the child")
	flag.Parse()
	cfg.maxBody = 16 << 20

	s := &server{cfg: cfg}
	if err := s.startChild(); err != nil {
		log.Fatalf("start blood child: %v", err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeError(w, http.StatusMethodNotAllowed, "GET only")
			return
		}
		s.mu.Lock()
		alive := s.alive
		s.mu.Unlock()
		if !alive {
			writeError(w, http.StatusServiceUnavailable, "child not running")
			return
		}
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = io.WriteString(w, "ok\n")
	})
	mux.HandleFunc("/chat", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST only")
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, cfg.maxBody+1))
		if err != nil {
			writeError(w, http.StatusBadRequest, "cannot read request body")
			return
		}
		if int64(len(body)) > cfg.maxBody {
			writeError(w, http.StatusRequestEntityTooLarge, "request body too large")
			return
		}
		var in chatRequest
		dec := json.NewDecoder(bytes.NewReader(body))
		if err := dec.Decode(&in); err != nil {
			writeError(w, http.StatusBadRequest, "bad JSON")
			return
		}
		if in.Prompt == "" {
			writeError(w, http.StatusBadRequest, "prompt is empty")
			return
		}
		maxTok := in.MaxTokens
		if maxTok <= 0 {
			maxTok = 64
		}
		if maxTok > 512 {
			maxTok = 512
		}
		start := time.Now()
		resp, status, err := s.chat(in.Prompt, maxTok)
		if err != nil {
			log.Printf("POST /chat max_tokens=%d prompt_bytes=%d -> %d: %v", maxTok, len(in.Prompt), status, err)
			writeError(w, status, err.Error())
			return
		}
		log.Printf("POST /chat max_tokens=%d prompt_bytes=%d -> prompt_tokens=%d tokens=%d ms=%.1f first_token_ms=%.1f http_ms=%.1f",
			maxTok, len(in.Prompt), resp.PromptTokens, resp.Tokens, resp.Ms, resp.FirstTokenMs, float64(time.Since(start).Microseconds())/1000.0)
		writeJSON(w, http.StatusOK, resp)
	})

	srv := &http.Server{
		Addr:              cfg.listen,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}
	log.Printf("qwen4-chat listening on %s", cfg.listen)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("listen: %v", err)
	}
	s.mu.Lock()
	if s.cmd != nil && s.cmd.Process != nil {
		_ = s.cmd.Process.Kill()
	}
	s.mu.Unlock()
}

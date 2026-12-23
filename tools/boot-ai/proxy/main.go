// boot-ai-proxy: one small HTTP server for the rtwo boot-to-chat node.
//
// It serves one offline chat page at / and streams /api/chat to a local
// llama-server's /v1/chat/completions. Standard library only.
package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed web/index.html
var indexHTML []byte

const (
	maxBodyBytes  = 1 << 20
	maxUpstreamKB = 32 << 10
)

type config struct {
	listen      string
	upstream    string
	token       string
	upstreamKey string
	maxTokens   int
	model       string
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Messages  []chatMessage `json:"messages"`
	MaxTokens int           `json:"max_tokens,omitempty"`
}

type upstreamRequest struct {
	Model          string        `json:"model,omitempty"`
	Messages       []chatMessage `json:"messages"`
	Stream         bool          `json:"stream"`
	Temperature    float64       `json:"temperature"`
	Seed           int           `json:"seed"`
	MaxTokens      int           `json:"max_tokens"`
	ReturnProgress bool          `json:"return_progress,omitempty"`
}

type server struct {
	cfg   config
	http  *http.Client
	mu    sync.Mutex
	model string
}

func main() {
	cfg := config{}
	flag.StringVar(&cfg.listen, "listen", "0.0.0.0:8000", "address to listen on")
	flag.StringVar(&cfg.upstream, "upstream", "http://127.0.0.1:8080", "llama-server base URL")
	flag.StringVar(&cfg.token, "token", os.Getenv("BOOT_AI_TOKEN"), "optional client token (empty = off)")
	flag.StringVar(&cfg.upstreamKey, "upstream-key", os.Getenv("LLAMA_API_KEY"), "optional Authorization key for llama-server")
	flag.IntVar(&cfg.maxTokens, "max-tokens", 512, "default and maximum reply tokens")
	flag.StringVar(&cfg.model, "model", "", "model id for llama-server (empty = read /v1/models)")
	flag.Parse()

	cfg.upstream = strings.TrimRight(cfg.upstream, "/")
	if cfg.maxTokens < 1 {
		cfg.maxTokens = 512
	}
	if cfg.maxTokens > 4096 {
		cfg.maxTokens = 4096
	}

	dialer := &net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}
	s := &server{
		cfg: cfg,
		http: &http.Client{Transport: &http.Transport{
			DialContext:           dialer.DialContext,
			ResponseHeaderTimeout: 0,
			IdleConnTimeout:       30 * time.Second,
		}},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.handleIndex)
	mux.HandleFunc("/api/chat", s.handleChat)
	mux.HandleFunc("/api/status", s.handleStatus)
	mux.HandleFunc("/healthz", s.handleHealth)
	srv := &http.Server{
		Addr:              cfg.listen,
		Handler:           logRequests(mux),
		ReadHeaderTimeout: 10 * time.Second,
	}

	log.Printf("boot-ai-proxy listening on %s, upstream %s, client token %s, upstream key %s",
		cfg.listen, cfg.upstream, onOff(cfg.token != ""), onOff(cfg.upstreamKey != ""))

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
}

func onOff(b bool) string {
	if b {
		return "on"
	}
	return "off"
}

// authorized checks the optional client token. It accepts a Bearer header,
// X-Boot-AI-Token, the token query param, or the bootai_token cookie.
func (s *server) authorized(r *http.Request) bool {
	if s.cfg.token == "" {
		return true
	}
	if h := r.Header.Get("Authorization"); strings.HasPrefix(h, "Bearer ") {
		if strings.TrimSpace(strings.TrimPrefix(h, "Bearer ")) == s.cfg.token {
			return true
		}
	}
	if r.Header.Get("X-Boot-AI-Token") == s.cfg.token {
		return true
	}
	if r.URL.Query().Get("token") == s.cfg.token {
		return true
	}
	if c, err := r.Cookie("bootai_token"); err == nil && c.Value == s.cfg.token {
		return true
	}
	return false
}

func (s *server) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if !s.authorized(r) {
		http.Error(w, "401: token required. Open /?token=<token> or send Authorization: Bearer <token>.", http.StatusUnauthorized)
		return
	}
	// If the page was opened with ?token=, set an HttpOnly cookie and clean the URL.
	if s.cfg.token != "" && r.URL.Query().Get("token") == s.cfg.token {
		http.SetCookie(w, &http.Cookie{
			Name:     "bootai_token",
			Value:    s.cfg.token,
			Path:     "/",
			HttpOnly: true,
			SameSite: http.SameSiteStrictMode,
			MaxAge:   7 * 24 * 3600,
		})
		http.Redirect(w, r, "/", http.StatusSeeOther)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	// Everything is inline and local: no external fetch is allowed.
	w.Header().Set("Content-Security-Policy",
		"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:")
	w.WriteHeader(http.StatusOK)
	if r.Method == http.MethodGet {
		_, _ = w.Write(indexHTML)
	}
}

func (s *server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = io.WriteString(w, "ok\n")
}

func (s *server) handleStatus(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		writeJSONError(w, http.StatusUnauthorized, "token required")
		return
	}
	ready := s.upstreamReady(r.Context())
	if ready {
		_, _ = io.WriteString(w, "ready\n")
		return
	}
	_, _ = io.WriteString(w, "loading\n")
}

func (s *server) upstreamReady(ctx context.Context) bool {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.cfg.upstream+"/health", nil)
	if err != nil {
		return false
	}
	s.addUpstreamAuth(req)
	resp, err := s.http.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	return resp.StatusCode == http.StatusOK
}

func (s *server) addUpstreamAuth(req *http.Request) {
	if s.cfg.upstreamKey != "" {
		req.Header.Set("Authorization", "Bearer "+s.cfg.upstreamKey)
	}
}

func (s *server) modelID(ctx context.Context) string {
	s.mu.Lock()
	if s.model != "" {
		m := s.model
		s.mu.Unlock()
		return m
	}
	s.mu.Unlock()
	if s.cfg.model != "" {
		return s.cfg.model
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.cfg.upstream+"/v1/models", nil)
	if err != nil {
		return ""
	}
	s.addUpstreamAuth(req)
	resp, err := s.http.Do(req)
	if err != nil {
		return ""
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return ""
	}
	var out struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&out); err != nil {
		return ""
	}
	if len(out.Data) == 0 || out.Data[0].ID == "" {
		return ""
	}
	id := out.Data[0].ID
	s.mu.Lock()
	s.model = id
	s.mu.Unlock()
	return id
}

func (s *server) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if !s.authorized(r) {
		writeJSONError(w, http.StatusUnauthorized, "token required")
		return
	}
	var in chatRequest
	body, err := io.ReadAll(io.LimitReader(r.Body, maxBodyBytes+1))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "cannot read request")
		return
	}
	if len(body) > maxBodyBytes {
		writeJSONError(w, http.StatusRequestEntityTooLarge, "request too large")
		return
	}
	if err := json.Unmarshal(body, &in); err != nil {
		writeJSONError(w, http.StatusBadRequest, "bad JSON")
		return
	}
	if len(in.Messages) == 0 {
		writeJSONError(w, http.StatusBadRequest, "messages is empty")
		return
	}
	if len(in.Messages) > 16 {
		in.Messages = in.Messages[len(in.Messages)-16:]
	}
	for _, m := range in.Messages {
		if m.Role != "user" && m.Role != "assistant" && m.Role != "system" {
			writeJSONError(w, http.StatusBadRequest, "bad role")
			return
		}
		if strings.TrimSpace(m.Content) == "" {
			writeJSONError(w, http.StatusBadRequest, "empty message")
			return
		}
	}
	maxTok := s.cfg.maxTokens
	if in.MaxTokens > 0 {
		maxTok = in.MaxTokens
	}
	if maxTok > s.cfg.maxTokens {
		maxTok = s.cfg.maxTokens
	}
	if maxTok < 1 {
		maxTok = 1
	}

	model := s.modelID(r.Context())
	payload, err := json.Marshal(upstreamRequest{
		Model:          model,
		Messages:       in.Messages,
		Stream:         true,
		Temperature:    0,
		Seed:           1,
		MaxTokens:      maxTok,
		ReturnProgress: true,
	})
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "cannot build request")
		return
	}
	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, s.cfg.upstream+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "bad upstream URL")
		return
	}
	upReq.Header.Set("Content-Type", "application/json")
	upReq.Header.Set("Accept", "text/event-stream")
	s.addUpstreamAuth(upReq)

	resp, err := s.http.Do(upReq)
	if err != nil {
		writeJSONError(w, http.StatusBadGateway, "model server is not reachable at "+s.cfg.upstream)
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<10))
		text := strings.TrimSpace(string(msg))
		if text == "" {
			text = fmt.Sprintf("model server returned HTTP %d", resp.StatusCode)
		}
		writeJSONError(w, http.StatusBadGateway, text)
		return
	}

	ct := resp.Header.Get("Content-Type")
	if ct == "" {
		ct = "text/event-stream"
	}
	w.Header().Set("Content-Type", ct)
	w.Header().Set("Cache-Control", "no-cache, no-store")
	w.Header().Set("X-Accel-Buffering", "no")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	buf := make([]byte, 4096)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if rerr != nil {
			if !errors.Is(rerr, io.EOF) {
				log.Printf("stream read: %v", rerr)
			}
			return
		}
	}
}

func writeJSONError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rec := &statusRecorder{ResponseWriter: w, status: 200}
		next.ServeHTTP(rec, r)
		path := r.URL.Redacted()
		if r.URL.RawQuery != "" {
			path = r.URL.Path + "?<query>"
		}
		log.Printf("%s %s -> %d (%d bytes, %s)", r.Method, path, rec.status, rec.bytes, time.Since(start).Round(time.Millisecond))
	})
}

type statusRecorder struct {
	http.ResponseWriter
	status int
	bytes  int64
}

func (r *statusRecorder) WriteHeader(code int) {
	r.status = code
	r.ResponseWriter.WriteHeader(code)
}

func (r *statusRecorder) Write(p []byte) (int, error) {
	n, err := r.ResponseWriter.Write(p)
	r.bytes += int64(n)
	return n, err
}

func (r *statusRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

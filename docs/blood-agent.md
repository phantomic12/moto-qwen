# Blood agent serving notes

## What is in the tree

- `SERVE` keeps KV, recurrent state, conv history and PLE history across
  requests in one process.
- Prefix reuse: compare new prompt token ids with `cached_ids`; keep the cache
  only if the token LCP covers every written KV position (`lcp >= cached_kv_n`)
  and new tokens remain; prefill only the new suffix. `Q4_NO_PREFIX=1` forces
  the baseline full-prefill path.
- Raw message prompts starting with `<|im_start|>` are passed through; normal
  prompts use the model chat template.
- Tools: request header is `max_tokens prompt_len tools_len` followed by prompt
  and tool JSON. The server inserts the template tool section and parses a tool
  call reply into structured JSON (`TOOL ...` header, or `OK ...` for text).
  Measured tool loop (197-token prompt, add tool): tool call returned as JSON
  `[{"type":"function","id":"toolu_01","name":"add","arguments":{"a":2,"b":3}}]`
  after 89.7 s; tool result "5" answer after 109.6 s; loop 199.7 s. The second
  request did not reuse the prefix (lcp 194 < cached 236) because its raw
  history differed from the server-rendered tool prompt.

## Measured agent table

See `docs/qwen4-speed.md` section "Agent session and prompt prefix reuse" for
the 5-turn baseline vs prefix table (36 to 224 tokens, one round; 2,500-token
session not measured; 3-round spread not measured). Prefix prefill dropped from
32-87 s to 22-23 s on turns 2-5.

## Not done / limits

- Real 2,500-token 5-turn session and 3-round spread.
- Context ceiling measurement for f32 KV and q4_0 KV; q4_0 KV is not
  implemented in Blood.
- Tool-call format: model emitted JSON array instead of template XML; parser
  accepts both. Tool history reuse needs matching rendered prefixes.
- CPU off remains default; pager 8080, proxy 8000, chat 8090, boot untouched.

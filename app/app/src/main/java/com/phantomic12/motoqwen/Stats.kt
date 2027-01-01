package com.phantomic12.motoqwen

import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale

data class PagerOptions(
    val lfu: Boolean = false,
    val k8v4: Boolean = false,
    val pagedKv: Boolean = false
)

data class ChatResult(
    val ok: Boolean,
    val reply: String,
    val error: String = "",
    val promptPerSec: Double? = null,
    val genPerSec: Double? = null,
    val promptTokens: Long = 0,
    val genTokens: Long = 0,
    val wallSec: Double = 0.0
)

data class MetricCounters(val promptTokens: Long, val genTokens: Long)

data class Stats(
    val alive: Boolean = false,
    val pid: Int? = null,
    val genPerSecNow: Double? = null,
    val genPerSecAvg: Double? = null,
    val promptPerSecNow: Double? = null,
    val promptTokens: Long = 0,
    val genTokens: Long = 0,
    val requests: Long = 0,
    val ctxTotal: Int? = null,
    val ctxUsed: Int? = null,
    val kvCacheUsage: Double? = null,
    val memUsedMb: Long? = null,
    val memFreeMb: Long? = null,
    val swapUsedMb: Long? = null,
    val tempC: Double? = null,
    val pager: ServerSummary? = null,
    val pagerHitRate: Double? = null,
    val pagerReadMbPerToken: Double? = null,
    val pagerHits: Long? = null,
    val pagerMisses: Long? = null,
    val pagerReadBytes: Long? = null,
    val activeExperts: List<String> = emptyList(),
    val note: String? = null
)

object ServerManager {
    @Volatile var lastStats: Stats = Stats()
    @Volatile var lastError: String? = null

    // Previous sample for rate calculation, kept by the poller.
    private var prevGen: Long? = null
    private var prevPrompt: Long? = null
    private var prevTime: Long? = null
    private var firstGen: Long? = null
    private var firstTime: Long? = null
    private var firstPrompt: Long? = null
    private var baseGen: Long = 0
    private var basePrompt: Long = 0
    private var lastGenNow: Double? = null
    private var lastPromptNow: Double? = null

    fun resetRates() {
        prevGen = null; prevPrompt = null; prevTime = null
        firstGen = null; firstTime = null; firstPrompt = null
        baseGen = 0; basePrompt = 0
        lastGenNow = null; lastPromptNow = null
    }

    /** Pick server binary on the phone. */
    fun serverBinary(): String {
        val r = Root.run("if [ -x ${Core.SERVER_PAGER} ]; then echo ${Core.SERVER_PAGER}; " +
            "elif [ -x ${Core.SERVER_PLAIN} ]; then echo ${Core.SERVER_PLAIN}; else echo MISSING; fi")
        val b = r.out.trim().lines().lastOrNull()?.trim() ?: "MISSING"
        return b
    }

    fun runningPid(): Int? {
        val r = Root.run("if [ -f ${Core.PID_FILE} ]; then P=\$(cat ${Core.PID_FILE}); " +
            "if [ -n \"\$P\" ] && kill -0 \$P 2>/dev/null; then echo \$P; fi; fi; " +
            "if [ -f ${Core.CHAT_PID_FILE} ]; then P=\$(cat ${Core.CHAT_PID_FILE}); " +
            "if [ -n \"\$P\" ] && kill -0 \$P 2>/dev/null; then echo \$P; fi; fi")
        return r.out.trim().split(Regex("\\s+")).firstOrNull()?.toIntOrNull()
    }

    /** True when the Blood chat server answers GET /healthz on this port. */
    fun bloodHealthy(port: Int): Boolean {
        val (code, body) = httpGet("http://127.0.0.1:$port/healthz", "", 800)
        return code == 200 && body.trim().startsWith("ok")
    }

    /** Use the configured port when a server answers there, else fall back to the Blood server on 8090. */
    fun resolvePort(configured: Int): Int {
        if (bloodHealthy(configured)) return configured
        val (mc, _) = httpGet("http://127.0.0.1:$configured/metrics", "", 800)
        if (mc == 200 || mc == 401) return configured
        if (configured != Core.BLOOD_PORT && bloodHealthy(Core.BLOOD_PORT)) return Core.BLOOD_PORT
        return configured
    }

    private fun bloodPrompt(messages: List<Pair<String, String>>): String {
        if (messages.size == 1) return messages[0].second
        val sb = StringBuilder()
        for ((role, content) in messages) {
            when (role) {
                "assistant" -> sb.append("Assistant: ")
                "system" -> sb.append("System: ")
                else -> sb.append("User: ")
            }
            sb.append(content).append("\n\n")
        }
        sb.append("Assistant:")
        return sb.toString()
    }

    private fun chatBlood(
        port: Int,
        messages: List<Pair<String, String>>,
        maxTokens: Int?,
        startMs: Long
    ): ChatResult {
        try {
            val req = org.json.JSONObject()
                .put("prompt", bloodPrompt(messages))
                .put("max_tokens", maxTokens ?: 128)
            val c = URL("http://127.0.0.1:$port/chat").openConnection() as HttpURLConnection
            c.connectTimeout = 10000
            c.readTimeout = 600_000
            c.requestMethod = "POST"
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/json")
            c.outputStream.use { it.write(req.toString().toByteArray(Charsets.UTF_8)) }
            val code = c.responseCode
            val stream = if (code in 200..299) c.inputStream else c.errorStream
            val body = stream?.use { it.readBytes().toString(Charsets.UTF_8) } ?: ""
            c.disconnect()
            val wall = (System.currentTimeMillis() - startMs) / 1000.0
            if (code != 200) {
                return ChatResult(false, "", "HTTP $code: ${body.take(300)}", wallSec = wall)
            }
            val o = org.json.JSONObject(body)
            val reply = o.optString("reply", "")
            val tokens = o.optLong("tokens", 0L)
            val promptTokens = o.optLong("prompt_tokens", 0L)
            val tps = o.optDouble("tokens_per_s", Double.NaN).takeUnless { it.isNaN() }
            val pps = o.optDouble("prefill_tokens_per_s", Double.NaN).takeUnless { it.isNaN() }
            val ms = o.optDouble("ms", 0.0)
            return ChatResult(
                ok = true,
                reply = reply,
                promptPerSec = pps,
                genPerSec = tps,
                promptTokens = promptTokens,
                genTokens = tokens,
                wallSec = if (ms > 0.0) ms / 1000.0 else wall
            )
        } catch (e: Exception) {
            val wall = (System.currentTimeMillis() - startMs) / 1000.0
            return ChatResult(false, "", e.javaClass.simpleName + ": " + (e.message ?: ""), wallSec = wall)
        }
    }

    fun start(
        model: ModelFile,
        ctx: Int,
        threads: Int,
        cacheMb: Int,
        workers: Int,
        port: Int,
        apiKey: String,
        options: PagerOptions = PagerOptions()
    ): ShellResult {
        val bin = serverBinary()
        if (bin == "MISSING") {
            return ShellResult(2, "", "No server binary at ${Core.SERVER_PAGER} or ${Core.SERVER_PLAIN}")
        }
        val q: (String) -> String = { Core.shellQuote(it) }
        val env = StringBuilder()
        env.append("LLAMA_MMAP_ADVICE=random ")
        if (model.isQwen4) {
            env.append("LLAMA_EXPERT_PAGER_MB=$cacheMb ")
            env.append("LLAMA_EXPERT_PAGER_POLICY=lru ")
            env.append("LLAMA_EXPERT_PAGER_WORKERS=$workers ")
            env.append("LLAMA_EXPERT_PAGER_DEBUG=1 ")
            if (options.lfu) env.append("LLAMA_PAGER_LFU=1 ")
        }
        if (options.k8v4) env.append("LLAMA_KV_K8V4=1 ")
        if (options.pagedKv) {
            env.append("LLAMA_KV_PAGED=1 ")
            env.append("LLAMA_KV_PAGED_DIR=${Core.QWEN_DIR}/kv-paged ")
        }
        val args = StringBuilder()
        args.append("-m ${q(model.path)} ")
        if (model.isQwen4) {
            args.append("--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU ")
        }
        args.append("--perf --metrics ")
        args.append("-c $ctx -t $threads -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off ")
        args.append("--host 0.0.0.0 --port $port -np 1 --no-webui --seed 1 --temp 0 ")
        args.append("--cache-ram 0 --no-cache-idle-slots ")
        val safeKey = apiKey.trim().filter { it.isLetterOrDigit() || it == '-' || it == '_' }
        if (safeKey.isNotEmpty()) args.append("--api-key ${q(safeKey)} ")
        val logQ = q(Core.LOG_FILE)
        val pidQ = q(Core.PID_FILE)
        val cmd = "mkdir -p ${q(Core.QWEN_DIR)} ${q(Core.QWEN_DIR + "/kv-paged")}; cd ${q(Core.QWEN_DIR)} || exit 1; " +
            "if [ -f $pidQ ]; then OLD=\$(cat $pidQ); if [ -n \"\$OLD\" ] && kill -0 \$OLD 2>/dev/null; then echo \"already running pid \$OLD\"; exit 9; fi; fi; " +
            "env $env${q(bin)} $args> $logQ 2>&1 < /dev/null & " +
            "LPID=\$!; echo \$LPID > $pidQ; echo -1000 > /proc/\$LPID/oom_score_adj 2>/dev/null; echo \"PID \$LPID\""
        val r = Root.run(cmd, 15)
        if (r.ok) resetRates()
        return r
    }

    fun stop(): ShellResult {
        val pidQ: (String) -> String = { Core.shellQuote(it) }
        val cmd = "if [ -f ${Core.PID_FILE} ]; then P=\$(cat ${Core.PID_FILE}); " +
            "kill -INT \$P 2>/dev/null; i=0; while kill -0 \$P 2>/dev/null && [ \$i -lt 15 ]; do sleep 1; i=\$((i+1)); done; " +
            "kill -TERM \$P 2>/dev/null; sleep 1; kill -9 \$P 2>/dev/null; rm -f ${Core.PID_FILE}; echo \"stopped \$P\"; " +
            "else echo \"not running\"; fi"
        return Root.run(cmd, 30)
    }

    fun readLogTail(lines: Int = 300): String {
        val q: (String) -> String = { Core.shellQuote(it) }
        val r = Root.run("if [ -s ${q(Core.LOG_FILE)} ]; then tail -n $lines ${q(Core.LOG_FILE)}; " +
            "elif [ -f ${q(Core.CHAT_LOG)} ]; then tail -n $lines ${q(Core.CHAT_LOG)}; fi")
        return r.out
    }

    fun httpGet(url: String, apiKey: String = "", timeoutMs: Int = 2500): Pair<Int, String> {
        return try {
            val c = URL(url).openConnection() as HttpURLConnection
            c.connectTimeout = timeoutMs
            c.readTimeout = timeoutMs
            c.requestMethod = "GET"
            if (apiKey.isNotEmpty()) c.setRequestProperty("Authorization", "Bearer $apiKey")
            val code = c.responseCode
            val stream = if (code in 200..299) c.inputStream else c.errorStream
            val body = stream?.use { it.readBytes().toString(Charsets.UTF_8) } ?: ""
            c.disconnect()
            code to body
        } catch (e: Exception) {
            -1 to (e.javaClass.simpleName + ": " + (e.message ?: ""))
        }
    }

    fun checkModels(port: Int, apiKey: String): Pair<Boolean, String> {
        val p = resolvePort(port)
        val (code, body) = httpGet("http://127.0.0.1:$p/v1/models", apiKey)
        if (code == 200) return true to body.take(400)
        if (code == 401) return false to "HTTP 401: API key missing or wrong"
        if (bloodHealthy(p)) {
            return true to "Blood chat server on port $p: /healthz ok. Use POST /chat with {\"prompt\":\"...\",\"max_tokens\":N}. No /v1 API."
        }
        return false to "HTTP $code: ${body.take(300)}"
    }

    /** Read /proc/meminfo (readable without root on Android). */
    fun readMeminfo(): MemInfo? {
        return try {
            val text = java.io.File("/proc/meminfo").readText()
            Core.parseMeminfo(text)
        } catch (e: Exception) {
            null
        }
    }

    fun readCounters(port: Int, apiKey: String): MetricCounters? {
        val (code, body) = httpGet("http://127.0.0.1:$port/metrics", apiKey)
        if (code != 200) return null
        val m = Core.parseMetrics(body)
        return MetricCounters(m.promptTokens, m.genTokens)
    }

    /** Local model id from /v1/models, or "local" when it cannot be read. */
    fun modelId(port: Int, apiKey: String): String {
        val p = resolvePort(port)
        if (bloodHealthy(p)) return "blood-qwen4"
        val (code, body) = httpGet("http://127.0.0.1:$p/v1/models", apiKey)
        if (code == 200) {
            try {
                val arr = org.json.JSONObject(body).optJSONArray("data")
                if (arr != null && arr.length() > 0) {
                    val id = arr.getJSONObject(0).optString("id", "")
                    if (id.isNotEmpty()) return id
                }
            } catch (_: Exception) {}
        }
        return "local"
    }

    /** POST /v1/chat/completions with a simple role/content message list. */
    fun chatComplete(
        port: Int,
        apiKey: String,
        modelId: String,
        messages: List<Pair<String, String>>,
        maxTokens: Int? = null,
        timeoutMs: Int = 600_000
    ): ChatResult {
        val startMs = System.currentTimeMillis()
        val p = resolvePort(port)
        if (bloodHealthy(p)) return chatBlood(p, messages, maxTokens, startMs)
        try {
            val arr = org.json.JSONArray()
            for ((role, content) in messages) {
                arr.put(org.json.JSONObject().put("role", role).put("content", content))
            }
            val req = org.json.JSONObject()
                .put("model", modelId)
                .put("messages", arr)
                .put("stream", false)
                .put("temperature", 0)
                .put("seed", 1)
            if (maxTokens != null) req.put("max_tokens", maxTokens)
            val c = URL("http://127.0.0.1:$p/v1/chat/completions").openConnection() as HttpURLConnection
            c.connectTimeout = 10000
            c.readTimeout = timeoutMs
            c.requestMethod = "POST"
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/json")
            if (apiKey.isNotEmpty()) c.setRequestProperty("Authorization", "Bearer $apiKey")
            c.outputStream.use { it.write(req.toString().toByteArray(Charsets.UTF_8)) }
            val code = c.responseCode
            val stream = if (code in 200..299) c.inputStream else c.errorStream
            val body = stream?.use { it.readBytes().toString(Charsets.UTF_8) } ?: ""
            c.disconnect()
            val wall = (System.currentTimeMillis() - startMs) / 1000.0
            if (code != 200) {
                val msg = if (code == 401) "HTTP 401: API key missing or wrong" else "HTTP $code: ${body.take(300)}"
                return ChatResult(false, "", msg, wallSec = wall)
            }
            val o = org.json.JSONObject(body)
            val choices = o.optJSONArray("choices")
            var reply = ""
            if (choices != null && choices.length() > 0) {
                val msg = choices.getJSONObject(0).optJSONObject("message")
                reply = msg?.optString("content", "") ?: choices.getJSONObject(0).optString("text", "")
            }
            val t = o.optJSONObject("timings")
            val usage = o.optJSONObject("usage")
            val promptPerSec = t?.optDouble("prompt_per_second", Double.NaN)?.takeUnless { it.isNaN() }
            val genPerSec = t?.optDouble("predicted_per_second", Double.NaN)?.takeUnless { it.isNaN() }
            val promptTokens = t?.optLong("prompt_n", 0L) ?: 0L
            val genTokens = t?.optLong("predicted_n", 0L) ?: 0L
            return ChatResult(
                ok = true,
                reply = reply,
                promptPerSec = promptPerSec,
                genPerSec = genPerSec,
                promptTokens = if (promptTokens > 0) promptTokens else (usage?.optLong("prompt_tokens", 0L) ?: 0L),
                genTokens = if (genTokens > 0) genTokens else (usage?.optLong("completion_tokens", 0L) ?: 0L),
                wallSec = wall
            )
        } catch (e: Exception) {
            val wall = (System.currentTimeMillis() - startMs) / 1000.0
            return ChatResult(false, "", e.javaClass.simpleName + ": " + (e.message ?: ""), wallSec = wall)
        }
    }

    fun readTemperatures(): Double? {
        val r = Root.run("for z in /sys/class/thermal/thermal_zone*; do " +
            "T=\$(cat \$z/type 2>/dev/null); V=\$(cat \$z/temp 2>/dev/null); [ -n \"\$T\" ] && [ -n \"\$V\" ] && echo \"\$T \$V\"; done", 5)
        if (!r.ok) return null
        return Core.pickTemperature(r.out)
    }

    fun readContext(port: Int, apiKey: String): Pair<Int?, Int?> {
        var ctxTotal: Int? = null
        var ctxUsed: Int? = null
        val (pc, pbody) = httpGet("http://127.0.0.1:$port/props", apiKey)
        if (pc == 200) {
            try {
                val o = org.json.JSONObject(pbody)
                val dg = o.optJSONObject("default_generation_settings")
                if (dg != null) {
                    val n = dg.optInt("n_ctx", -1)
                    if (n > 0) ctxTotal = n
                }
            } catch (_: Exception) {}
        }
        val (sc, sbody) = httpGet("http://127.0.0.1:$port/slots", apiKey)
        if (sc == 200) {
            try {
                val arr = org.json.JSONArray(sbody)
                for (i in 0 until arr.length()) {
                    val slot = arr.getJSONObject(i)
                    if (ctxTotal == null) {
                        val n = slot.optInt("n_ctx", -1)
                        if (n > 0) ctxTotal = n
                    }
                    val nt = slot.optJSONObject("next_token")
                    if (nt != null) {
                        if (ctxTotal == null) {
                            val n = nt.optInt("n_ctx", -1)
                            if (n > 0) ctxTotal = n
                        }
                        val np = nt.optInt("n_past", -1)
                        if (np >= 0) ctxUsed = maxOf(ctxUsed ?: 0, np)
                    }
                }
            } catch (_: Exception) {}
        }
        return ctxTotal to ctxUsed
    }

    /** One poll of everything. Called from the foreground service every ~2 s. */
    fun poll(port: Int, apiKey: String): Stats {
        val effPort = resolvePort(port)
        val pid = runningPid()
        if (bloodHealthy(effPort)) {
            val mem = readMeminfo()
            val temp = readTemperatures()
            lastStats = Stats(
                alive = true,
                pid = pid,
                memUsedMb = mem?.usedMb,
                memFreeMb = mem?.availableMb,
                swapUsedMb = mem?.swapUsedMb,
                tempC = temp,
                note = "Blood chat server on port $effPort. It has no /metrics, /slots or /props endpoints, so live token counters are not shown. Chat and benchmark work."
            )
            return lastStats
        }
        if (pid == null) {
            resetRates()
            var summary: ServerSummary? = null
            val log = readLogTail(250)
            for (line in log.lines()) {
                val s = Core.parsePagerSummary(line)
                if (s != null) summary = s
            }
            val note = if (summary != null) {
                "Server is not running. Showing the last end-of-run pager summary from the log."
            } else {
                "Server is not running. No end-of-run pager summary in the log."
            }
            lastStats = Stats(
                alive = false,
                pager = summary,
                pagerHitRate = summary?.hitRate,
                pagerReadBytes = summary?.readBytes,
                pagerHits = null,
                pagerMisses = null,
                note = note
            )
            return lastStats
        }
        val now = System.currentTimeMillis()
        val notes = ArrayList<String>()
        val mem = readMeminfo()

        var promptTokens = 0L
        var genTokens = 0L
        var requests = 0L
        var kvUsage: Double? = null
        var promptTps: Double? = null
        var genTps: Double? = null
        val (mc, mbody) = httpGet("http://127.0.0.1:$effPort/metrics", apiKey)
        if (mc == 200) {
            val m = Core.parseMetrics(mbody)
            promptTokens = m.promptTokens
            genTokens = m.genTokens
            requests = m.requests
            kvUsage = m.kvCacheUsage
            promptTps = m.promptTokensPerSec
            genTps = m.predictedTokensPerSec
        } else {
            notes.add("metrics HTTP $mc")
        }

        // Rates from counter deltas.
        if (firstGen == null) {
            firstGen = genTokens; firstTime = now
            firstPrompt = promptTokens
            baseGen = genTokens; basePrompt = promptTokens
        }
        val pg = prevGen
        val pp = prevPrompt
        val pt = prevTime
        if (pg != null && pp != null && pt != null && now > pt) {
            val dt = (now - pt) / 1000.0
            val dg = genTokens - pg
            val dp = promptTokens - pp
            if (dg >= 0) lastGenNow = dg / dt
            if (dp >= 0) lastPromptNow = dp / dt
        }
        prevGen = genTokens; prevPrompt = promptTokens; prevTime = now
        val elapsed = (now - (firstTime ?: now)) / 1000.0
        val avgGen = if (elapsed > 0.5) (genTokens - baseGen) / elapsed else null
        val avgPrompt = if (elapsed > 0.5) (promptTokens - basePrompt) / elapsed else null

        val (ctxTotal, ctxUsed) = readContext(effPort, apiKey)
        val temp = readTemperatures()

        val log = readLogTail(250)
        var pager: ServerSummary? = null
        var pagerHit: Double? = null
        var pagerReadMbPerTok: Double? = null
        var pagerHits: Long? = null
        var pagerMisses: Long? = null
        var pagerReadBytes: Long? = null
        val active = ArrayList<String>()
        for (line in log.lines()) {
            val en = Core.parsePagerEnabled(line)
            if (en != null) pager = en
            val dbg = Core.parsePagerDbgLine(line)
            if (dbg != null) {
                dbg.hits?.let { pagerHits = it }
                dbg.misses?.let { pagerMisses = it }
                dbg.readBytes?.let { pagerReadBytes = it }
            }
            Core.parsePagerSummary(line)?.let { s ->
                s.hitRate?.let { pagerHit = it }
                s.readBytes?.let { pagerReadBytes = it }
            }
            if (line.contains("[pager-ids]")) active.add(line.substringAfter("[pager-ids]").trim())
        }
        if (pagerHits != null && pagerMisses != null) {
            val h = pagerHits!!; val mi = pagerMisses!!
            val total = h + mi
            if (total > 0) pagerHit = h.toDouble() / total.toDouble()
        }
        if (pagerReadBytes != null && genTokens > 0) {
            // Debug lines count read_bytes over generation only (after the prompt).
            val dbg = Core.parsePagerDbgLine(log.lines().lastOrNull { it.contains("read_bytes_delta=") } ?: "")
            if (dbg != null) {
                // delta line spans 120 gen ops; read MB per token = delta bytes / 120
                pagerReadMbPerTok = (dbg.readBytes ?: 0L) / 120.0 / 1_000_000.0
            }
        }
        if (genTps == null) genTps = null

        val st = Stats(
            alive = true,
            pid = pid,
            genPerSecNow = lastGenNow,
            genPerSecAvg = avgGen,
            promptPerSecNow = lastPromptNow,
            promptTokens = promptTokens,
            genTokens = genTokens,
            requests = requests,
            ctxTotal = ctxTotal,
            ctxUsed = ctxUsed,
            kvCacheUsage = kvUsage,
            memUsedMb = mem?.usedMb,
            memFreeMb = mem?.availableMb,
            swapUsedMb = mem?.swapUsedMb,
            tempC = temp,
            pager = pager,
            pagerHitRate = pagerHit,
            pagerReadMbPerToken = pagerReadMbPerTok,
            pagerHits = pagerHits,
            pagerMisses = pagerMisses,
            pagerReadBytes = pagerReadBytes,
            activeExperts = active.takeLast(8),
            note = if (notes.isEmpty()) null else notes.joinToString(", ")
        )
        lastStats = st
        return st
    }
}

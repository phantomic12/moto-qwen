package com.phantomic12.motoqwen

import java.util.Locale
import kotlin.math.abs

/** Model file found on the phone. */
data class ModelFile(
    val name: String,
    val path: String,
    val sizeBytes: Long,
    val dir: String
) {
    val sizeGb: Double get() = sizeBytes / 1_000_000_000.0
    val quant: String get() = Core.quantFromName(name)
    val isQwen4: Boolean get() = name.contains("Qwen4", ignoreCase = true) && name.contains("35B", ignoreCase = true)
}

data class MemInfo(
    val totalKb: Long,
    val availableKb: Long,
    val swapTotalKb: Long,
    val swapFreeKb: Long
) {
    val totalMb: Long get() = totalKb / 1024
    val availableMb: Long get() = availableKb / 1024
    val usedMb: Long get() = (totalKb - availableKb) / 1024
    val swapUsedMb: Long get() = (swapTotalKb - swapFreeKb) / 1024
}

data class Budget(
    val denseMb: Long,
    val cacheMb: Long,
    val kvMb: Long,
    val runtimeMb: Long,
    val totalMb: Long,
    val availableMb: Long,
    val verdict: String,
    val warnings: List<String>
) {
    val fits: Boolean get() = verdict != "WILL NOT FIT" && verdict != "NO MODEL"
}

data class PagerDbg(
    val hits: Long?,
    val misses: Long?,
    val readBytes: Long?
)

data class ServerSummary(
    val cacheMb: Int?,
    val slots: Int?,
    val policy: String?,
    val workers: Int?,
    val tensors: Int?,
    val hitRate: Double?,
    val readBytes: Long?
)

data class CuratedModel(
    val title: String,
    val repo: String,
    val files: List<String>,
    val sizeText: String,
    val expectedSpeed: String,
    val license: String,
    val note: String = "",
    val tags: List<String> = emptyList()
)

data class PagerPreset(
    val name: String,
    val ctx: Int,
    val threads: Int,
    val cacheMb: Int,
    val workers: Int,
    val lfu: Boolean,
    val k8v4: Boolean,
    val pagedKv: Boolean,
    val note: String
)

data class MetricValues(
    val promptTokens: Long,
    val genTokens: Long,
    val requests: Long,
    val decodeCount: Long,
    val kvCacheUsage: Double?,
    val kvCacheTokens: Double?,
    val predictedTokensPerSec: Double?,
    val promptTokensPerSec: Double?
)

object Core {

    const val QWEN_DIR = "/data/local/tmp/qwen4"
    const val BIN_DIR = "/data/local/tmp/qwen4/bin"
    const val SERVER_PAGER = "/data/local/tmp/qwen4/bin/llama-server-pager"
    const val SERVER_PLAIN = "/data/local/tmp/qwen4/bin/llama-server"
    val MODEL_DIRS = listOf("/data/local/tmp/qwen4/models", "/data/local/tmp/models")
    const val LOG_FILE = "/data/local/tmp/qwen4/app-server.log"
    const val PID_FILE = "/data/local/tmp/qwen4/app-server.pid"

    // Blood chat server (tools/qwen4-chat): POST /chat and GET /healthz only.
    const val CHAT_DIR = "/data/local/tmp/qwen4chat"
    const val CHAT_LOG = "/data/local/tmp/qwen4chat/qwen4-chat.log"
    const val CHAT_PID_FILE = "/data/local/tmp/qwen4chat/qwen4-chat.pid"
    const val BLOOD_PORT = 8090

    const val DEFAULT_PORT = 8080
    const val DEFAULT_CTX = 8192
    const val DEFAULT_THREADS = 4
    const val DEFAULT_CACHE_MB = 2500
    const val DEFAULT_WORKERS = 8

    /** Presets based on docs/qwen4-35b-phone.md section 11 (measured and proposed settings). */
    val presets: List<PagerPreset> = listOf(
        PagerPreset("Measured 6 tok/s", 512, 4, 2500, 8, false, false, false,
            "The measured baseline: 2.5 GB LRU cache, 4 threads, 8 workers, 512 context."),
        PagerPreset("Low RAM", 2048, 4, 1200, 8, true, true, false,
            "Smaller LRU/LFU cache and K8V4 KV to leave headroom for Android."),
        PagerPreset("Long context (K8V4 + paged KV)", 16384, 4, 2000, 8, true, true, true,
            "K8V4 shrinks KV to about 10 KiB/token; block-paged KV spills cold blocks to /data/local/tmp."),
        PagerPreset("Small model", 8192, 6, 0, 4, false, false, false,
            "No expert pager cache; 6 threads and 8k context for 1-4B CPU models.")
    )

    fun presetByName(name: String): PagerPreset? = presets.firstOrNull { it.name == name }

    /** Filter the curated library by a tag ("all" or "" returns everything). */
    fun filterCurated(filter: String): List<CuratedModel> {
        val f = filter.trim().lowercase(Locale.US)
        if (f.isEmpty() || f == "all") return curated
        return curated.filter { m -> m.tags.any { it.lowercase(Locale.US) == f } }
    }

    val curated: List<CuratedModel> = listOf(
        CuratedModel(
            title = "Maple-Preview 20B-A1B (TQ1_0 + Q4_K)",
            repo = "deepgrove/maple-preview-GGUF",
            files = listOf("maple-preview-TQ1_0-head-Q4_K.gguf"),
            sizeText = "4.98 GB (4,984,016,416 B)",
            expectedSpeed = "Measured on rtwo: 55 prompt / 24 gen tok/s up to 32k (q4_0 KV); 0 kills at 98k once; output control broken",
            license = "MIT",
            note = "Best ternary MoE candidate. Mainline llama.cpp. Output rambles, repeats code and emits fake tool calls.",
            tags = listOf("ternary", "MoE")
        ),
        CuratedModel(
            title = "Tarkh Qwen4-35B-A3B Tarkh v2 (.tarkh)",
            repo = "RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2",
            files = listOf("Qwen4-35B-A3B-Tarkh-v2.tarkh", "qwen4_ple.tarkh"),
            sizeText = "8.79 GiB (9,438,519,104 B) + 5.07 GiB PLE sidecar",
            expectedSpeed = "Self-reported 17 tok/s at 128k on S24 Ultra; not measured on rtwo",
            license = "Apache-2.0 (model); AGPL-3.0 (Tarkh engine)",
            note = "Tarkh engine format, not GGUF/llama-server; needs the Tarkh app. Hot-expert RAM pool, cold experts via pread. Too big for 6 GB weights on rtwo.",
            tags = listOf("MoE", "Tarkh")
        ),
        CuratedModel(
            title = "Tarkh MiniCPM5-15B-A2.5B v2-S (.tarkh)",
            repo = "RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2",
            files = listOf("MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh"),
            sizeText = "3.66 GiB (3,927,350,144 B)",
            expectedSpeed = "Not measured on rtwo; needs Tarkh v2.1+ engine",
            license = "Apache-2.0 (model); AGPL-3.0 (Tarkh engine)",
            note = "Fits under 6 GB. Tarkh engine format, not GGUF/llama-server; for 6-8 GB phones.",
            tags = listOf("MoE", "Tarkh")
        ),
        CuratedModel(
            title = "MiniCPM5-15B-A2.5B Q4_K_M",
            repo = "openbmb/MiniCPM5-15B-A2.5B-GGUF",
            files = listOf("MiniCPM5-15B-A2.5B-Q4_K_M.gguf"),
            sizeText = "9.12 GB (9,115,883,936 B)",
            expectedSpeed = "Estimate 4-6 tok/s CPU with pager; not measured on rtwo",
            license = "Apache-2.0",
            note = "MoE 15B total / 2.5B active. 9.12 GB is above the 6 GB weights budget on rtwo; plain mmap is tight.",
            tags = listOf("MoE")
        ),
        CuratedModel(
            title = "Boole-1.7B Q1_0 (1-bit binary)",
            repo = "precision-numerics/Boole-1.7B-GGUF",
            files = listOf("Boole-1.7B-Q1_0.gguf"),
            sizeText = "292 MB (292,142,912 B)",
            expectedSpeed = "Estimate 15-30 tok/s CPU; not measured on rtwo",
            license = "Apache-2.0",
            note = "1-bit binary dense model from Qwen3-1.7B. Packed safetensors is 247 MB; GGUF is 292 MB. Fits easy.",
            tags = listOf("ternary", "dense")
        ),
        CuratedModel(
            title = "Millie-1.1-35B-A3B-Ternary",
            repo = "llmsforall/Millie-1.1-35B-A3B-Ternary",
            files = listOf("Millie-1.1-35B-A3B-Ternary.gguf"),
            sizeText = "8.31 GB (8,310,684,160 B)",
            expectedSpeed = "4-5 tok/s (estimate)",
            license = "Apache-2.0",
            note = "About 90% ternary derivative of Qwen3.6-35B-A3B; ships in the Millie iPhone app. Custom Millie runtime for its quant format; not for stock llama-server.",
            tags = listOf("ternary", "MoE")
        ),
        CuratedModel(
            title = "Qwen4-35B-A3B UD-IQ1_S (measured baseline)",
            repo = "unsloth/Qwen4-35B-A3B-GGUF",
            files = listOf(
                "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
                "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
            ),
            sizeText = "21.27 GB (2 shards)",
            expectedSpeed = "6.0 tok/s measured on rtwo (2.5 GB pager cache, 4 threads, 8 workers)",
            license = "See model card",
            note = "Needs both shards in the same folder; open shard 00001. Uses llama-server-pager.",
            tags = listOf("MoE")
        ),
        CuratedModel(
            title = "Qwen3.6-35B-A3B TQ1_0",
            repo = "mad-lab-ai/Qwen3.6-35B-A3B-tq-gguf",
            files = listOf("Qwen3.6-35B-A3B-TQ1_0.gguf"),
            sizeText = "7.90 GB (TQ2_0: 9.47 GB)",
            expectedSpeed = "4-5 tok/s (estimate)",
            license = "See model card",
            note = "Stock llama.cpp ternary quant; raw quant quality is unknown.",
            tags = listOf("ternary", "MoE")
        ),
        CuratedModel(
            title = "CAT-Q Qwen3-30B-A3B W1.58A16",
            repo = "IntelLabsChina/CAT-Q",
            files = listOf("qwen3-moe-30B-A3B/Qwen3-30B-A3B-catq-q2_0.gguf"),
            sizeText = "9.24 GB",
            expectedSpeed = "2.5-3 tok/s (estimate)",
            license = "Apache-2.0",
            note = "Packed Q2_0 GGUF; check CAT-Q deployment docs.",
            tags = listOf("MoE")
        ),
        CuratedModel(
            title = "Ternary Nemotron 3.5 Lightning 30B-A3B",
            repo = "boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF",
            files = listOf("Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf"),
            sizeText = "9.47 GB",
            expectedSpeed = "2.3-2.7 tok/s (estimate)",
            license = "OpenMDW-1.1",
            note = "Stock llama.cpp b11555+ (nemotron_h_moe).",
            tags = listOf("ternary", "MoE")
        ),
        CuratedModel(
            title = "Qwen2.5-1.5B-Instruct Q4_K_M",
            repo = "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            files = listOf("qwen2.5-1.5b-instruct-q4_k_m.gguf"),
            sizeText = "1.12 GB",
            expectedSpeed = "15-25 tok/s CPU (guess)",
            license = "Apache-2.0",
            note = "Recommended small CPU model. Fits with ~2.4 GB to spare.",
            tags = listOf("dense")
        ),
        CuratedModel(
            title = "Qwen2.5-Coder-1.5B-Instruct Q4_K_M",
            repo = "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
            files = listOf("qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
            sizeText = "1.12 GB",
            expectedSpeed = "15-25 tok/s CPU (guess)",
            license = "Apache-2.0",
            note = "Small coding model.",
            tags = listOf("dense")
        ),
        CuratedModel(
            title = "Qwen3-1.7B Q4_0",
            repo = "unsloth/Qwen3-1.7B-GGUF",
            files = listOf("Qwen3-1.7B-Q4_0.gguf"),
            sizeText = "1.06 GB",
            expectedSpeed = "20-40 tok/s NPU, 14-22 CPU (guess)",
            license = "Apache-2.0",
            note = "Prepared for the Hexagon NPU path; stock CPU works too.",
            tags = listOf("dense", "NPU-ready")
        ),
        CuratedModel(
            title = "Qwen2.5-3B-Instruct Q4_K_M",
            repo = "Qwen/Qwen2.5-3B-Instruct-GGUF",
            files = listOf("qwen2.5-3b-instruct-q4_k_m.gguf"),
            sizeText = "2.10 GB",
            expectedSpeed = "10-14 tok/s CPU (guess)",
            license = "qwen-research",
            note = "Custom license, read before commercial use. About 1.3 GB left.",
            tags = listOf("dense")
        ),
        CuratedModel(
            title = "Qwen3-4B Q4_K_M",
            repo = "unsloth/Qwen3-4B-GGUF",
            files = listOf("Qwen3-4B-Q4_K_M.gguf"),
            sizeText = "2.50 GB",
            expectedSpeed = "9-13 tok/s CPU (guess)",
            license = "Apache-2.0",
            note = "Tight/risky at 4k context (~3.4 GB).",
            tags = listOf("dense")
        )
    )

    /** Parse "size path" lines produced by stat -c '%s %n'. */
    fun parseModelList(output: String): List<ModelFile> {
        val out = ArrayList<ModelFile>()
        for (raw in output.lines()) {
            val line = raw.trim()
            if (line.isEmpty()) continue
            val sp = line.indexOf(' ')
            if (sp <= 0) continue
            val size = line.substring(0, sp).toLongOrNull() ?: continue
            val path = line.substring(sp + 1).trim()
            if (!path.endsWith(".gguf", ignoreCase = true)) continue
            val name = path.substringAfterLast('/')
            val dir = path.substringBeforeLast('/', "")
            out.add(ModelFile(name = name, path = path, sizeBytes = size, dir = dir))
        }
        return out.distinctBy { it.path }.sortedBy { it.name }
    }

    fun quantFromName(name: String): String {
        val upper = name.uppercase(Locale.US)
        val patterns = listOf(
            "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ3_XXS",
            "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ4_XS", "IQ4_NL",
            "TQ1_0", "TQ2_0", "Q2_0", "Q2_K", "Q3_K_M", "Q3_K_S", "Q4_0", "Q4_K_M", "Q4_K_S",
            "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "F16"
        )
        for (p in patterns) {
            if (upper.contains(p)) return p
        }
        return "unknown"
    }

    fun parseMeminfo(text: String): MemInfo {
        var total = 0L
        var avail = 0L
        var swapTotal = 0L
        var swapFree = 0L
        for (raw in text.lines()) {
            val line = raw.trim()
            val parts = line.split(Regex("\\s+"))
            if (parts.size < 2) continue
            val kb = parts[1].toLongOrNull() ?: continue
            when (parts[0]) {
                "MemTotal:" -> total = kb
                "MemAvailable:" -> avail = kb
                "SwapTotal:" -> swapTotal = kb
                "SwapFree:" -> swapFree = kb
            }
        }
        return MemInfo(total, avail, swapTotal, swapFree)
    }

    /**
     * Estimate memory before apply, based only on facts measured in docs/qwen-fit.md
     * and docs/qwen4-35b-phone.md. Qwen4 uses the expert pager; other models assume dense.
     */
    fun estimateBudget(
        model: ModelFile?,
        ctx: Int,
        cacheMb: Int,
        availableMb: Long,
        kvScale: Double = 1.0
    ): Budget {
        val qwen4 = model?.isQwen4 == true
        // Qwen4 dense+runtime is taken from the measured 2.5 GB run: peak RSS 3894 MiB
        // (4084 MB) minus 2500 MiB cache and 512 ctx KV leaves about 1.45 GB.
        val denseMb = if (qwen4) 1300L else (model?.sizeBytes ?: 0L) / 1_000_000L
        val cache = if (qwen4) cacheMb.toLong() else 0L
        // Qwen4: 20 KiB attention KV + 5 KiB indexer K per token = 25 KiB/token.
        // Other models: rough 36 KiB/token.
        val kvMb = (if (qwen4) (ctx.toDouble() * 25.0 / 1024.0) else (ctx.toDouble() * 36.0 / 1024.0)) * kvScale
        val kvMbLong = kvMb.toLong()
        val runtimeMb = if (qwen4) 200L else 300L
        val total = denseMb + cache + kvMbLong + runtimeMb
        val warnings = ArrayList<String>()
        if (model == null) {
            warnings.add("No model selected.")
        }
        if (qwen4 && ctx > 16384) {
            warnings.add("Context $ctx is above the measured 16384 limit. 18432 caused LMK kills and 131072 needs ~3.2 GB KV alone.")
        }
        if (total > availableMb) {
            warnings.add("WILL NOT FIT: estimate ${total} MB is above MemAvailable ${availableMb} MB.")
        } else if (total + 700 > availableMb) {
            warnings.add("Tight: estimate ${total} MB leaves less than 700 MB headroom below MemAvailable ${availableMb} MB.")
        }
        if (total > 3300) {
            warnings.add("Risky: ${total} MB is above the ~3.2 GB practical ceiling for a new process.")
        }
        val verdict = when {
            model == null -> "NO MODEL"
            total > availableMb -> "WILL NOT FIT"
            total + 700 > availableMb || total > 3300 -> "TIGHT"
            else -> "FITS"
        }
        return Budget(denseMb, cache, kvMbLong, runtimeMb, total, availableMb, verdict, warnings)
    }

    /** Parse Prometheus text from llama-server /metrics. Handles ':' or '_' names. */
    fun parseMetrics(text: String): MetricValues {
        val values = HashMap<String, Double>()
        for (raw in text.lines()) {
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith("#")) continue
            val parts = line.split(Regex("\\s+"))
            if (parts.size < 2) continue
            val name = parts[0].substringBefore('{')
            val v = parts[1].toDoubleOrNull() ?: continue
            values[name] = v
        }
        fun find(part: String): Double? {
            for ((k, v) in values) {
                if (k.contains(part)) return v
            }
            return null
        }
        return MetricValues(
            promptTokens = (find("prompt_tokens_total") ?: 0.0).toLong(),
            genTokens = (find("tokens_predicted_total") ?: 0.0).toLong(),
            requests = (find("requests_total") ?: 0.0).toLong(),
            decodeCount = (find("n_decode_total") ?: 0.0).toLong(),
            kvCacheUsage = find("kv_cache_usage_ratio"),
            kvCacheTokens = find("kv_cache_tokens"),
            predictedTokensPerSec = find("predicted_tokens_seconds"),
            promptTokensPerSec = find("prompt_tokens_seconds")
        )
    }

    /** Parse one "[pager-dbg] t=... gen_token ops=... read_bytes_delta=... misses_delta=... hits=..." line. */
    fun parsePagerDbgLine(line: String): PagerDbg? {
        if (!line.contains("[pager-dbg]")) return null
        if (!line.contains("read_bytes_delta=")) return null
        val read = Regex("read_bytes_delta=(\\d+)").find(line)?.groupValues?.get(1)?.toLongOrNull()
        val misses = Regex("misses_delta=(\\d+)").find(line)?.groupValues?.get(1)?.toLongOrNull()
        val hits = Regex("hits=(\\d+)").find(line)?.groupValues?.get(1)?.toLongOrNull()
        if (read == null && misses == null && hits == null) return null
        return PagerDbg(hits, misses, read)
    }

    /** Parse "[expert-pager] enabled cache=2500MiB slots=8648 ... policy=lru ... workers=8 ... tensors=120". */
    fun parsePagerEnabled(line: String): ServerSummary? {
        if (!line.contains("[expert-pager] enabled")) return null
        val cache = Regex("cache=(\\d+)MiB").find(line)?.groupValues?.get(1)?.toIntOrNull()
        val slots = Regex("slots=(\\d+)").find(line)?.groupValues?.get(1)?.toIntOrNull()
        val policy = Regex("policy=(\\w+)").find(line)?.groupValues?.get(1)
        val workers = Regex("workers=(\\d+)").find(line)?.groupValues?.get(1)?.toIntOrNull()
        val tensors = Regex("tensors=(\\d+)").find(line)?.groupValues?.get(1)?.toIntOrNull()
        val hit = Regex("hit_rate=([0-9.]+)").find(line)?.groupValues?.get(1)?.toDoubleOrNull()
        val read = Regex("read_bytes=(\\d+)").find(line)?.groupValues?.get(1)?.toLongOrNull()
        return ServerSummary(cache, slots, policy, workers, tensors, hit, read)
    }

    /**
     * Parse the end-of-run pager summary line:
     * "[expert-pager] cache=2500MiB slots=8648 policy=lru hits=... misses=... hit_rate=0.418 evictions=... read_bytes=..."
     * This is printed by the pager atexit handler when the server exits.
     */
    fun parsePagerSummary(line: String): ServerSummary? {
        if (!line.contains("[expert-pager] cache=") || !line.contains("hit_rate=")) return null
        val cache = Regex("cache=(\\d+)MiB").find(line)?.groupValues?.get(1)?.toIntOrNull()
        val slots = Regex("slots=(\\d+)").find(line)?.groupValues?.get(1)?.toIntOrNull()
        val policy = Regex("policy=(\\w+)").find(line)?.groupValues?.get(1)
        val hit = Regex("hit_rate=([0-9.]+)").find(line)?.groupValues?.get(1)?.toDoubleOrNull()
        val read = Regex("read_bytes=(\\d+)").find(line)?.groupValues?.get(1)?.toLongOrNull()
        if (hit == null && read == null) return null
        return ServerSummary(cache, slots, policy, null, null, hit, read)
    }

    /** Find the most useful CPU/SoC temperature from "zone_type temp_milli" lines. */
    fun pickTemperature(output: String): Double? {
        var best: Double? = null
        var bestScore = -1
        for (raw in output.lines()) {
            val line = raw.trim()
            val sp = line.lastIndexOf(' ')
            if (sp <= 0) continue
            val type = line.substring(0, sp).lowercase(Locale.US)
            val rawTemp = line.substring(sp + 1).trim().toDoubleOrNull() ?: continue
            val tempC = if (rawTemp > 1000.0) rawTemp / 1000.0 else rawTemp
            if (tempC <= 0.0 || tempC > 150.0) continue
            val score = when {
                type.contains("cpu") || type.contains("soc") || type.contains("apc") -> 3
                type.contains("gpu") -> 2
                type.contains("battery") -> 1
                else -> 0
            }
            if (score > bestScore) {
                bestScore = score
                best = tempC
            }
        }
        return best
    }

    /** Compare dotted version names. Returns >0 if a is newer than b. */
    fun compareVersions(a: String, b: String): Int {
        fun norm(s: String): List<Int> =
            s.trim().removePrefix("v").removePrefix("V")
                .split(Regex("[^0-9]+")).filter { it.isNotEmpty() }.map { it.toIntOrNull() ?: 0 }
        val pa = norm(a)
        val pb = norm(b)
        val n = maxOf(pa.size, pb.size)
        for (i in 0 until n) {
            val x = pa.getOrElse(i) { 0 }
            val y = pb.getOrElse(i) { 0 }
            if (x != y) return x.compareTo(y)
        }
        return 0
    }

    fun shellQuote(s: String): String = "'" + s.replace("'", "'\\''") + "'"

    fun formatBytes(bytes: Long): String {
        val gb = bytes / 1_000_000_000.0
        if (gb >= 1.0) return String.format(Locale.US, "%.2f GB", gb)
        val mb = bytes / 1_000_000.0
        if (mb >= 1.0) return String.format(Locale.US, "%.1f MB", mb)
        return String.format(Locale.US, "%.1f kB", bytes / 1000.0)
    }

    fun formatRate(v: Double?): String =
        if (v == null || v.isNaN() || v.isInfinite()) "n/a" else String.format(Locale.US, "%.2f", v)

    fun approxEqual(a: Double, b: Double): Boolean = abs(a - b) < 1e-9
}

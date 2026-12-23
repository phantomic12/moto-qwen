package com.phantomic12.motoqwen

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CoreTest {

    @Test
    fun parsesModelListAndQuant() {
        val out = """
            9752076384 /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
            4984016416 /data/local/tmp/models/maple-preview-TQ1_0-head-Q4_K.gguf
            1120000000 /data/local/tmp/qwen4/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
            garbage line
            123 /some/file.bin
        """.trimIndent()
        val models = Core.parseModelList(out)
        assertEquals(3, models.size)
        val qwen = models.first { it.name.contains("Qwen4") }
        assertEquals("UD-IQ1_S", qwen.quant)
        assertTrue(qwen.isQwen4)
        assertEquals(3, models.map { it }.distinctBy { it.path }.size)
        assertEquals("Q4_K_M", Core.quantFromName("qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    }

    @Test
    fun parsesMeminfo() {
        val text = """
            MemTotal:        7479660 kB
            MemFree:          123456 kB
            MemAvailable:    3944000 kB
            SwapTotal:       5609740 kB
            SwapFree:        5458976 kB
        """.trimIndent()
        val m = Core.parseMeminfo(text)
        assertEquals(7479660L, m.totalKb)
        assertEquals(3944000L, m.availableKb)
        assertEquals(7, m.totalMb / 1000)
        assertEquals(150764L / 1024, m.swapUsedMb)
    }

    @Test
    fun budgetFitsSmallModelAndRejectsBigContext() {
        val small = ModelFile("qwen2.5-1.5b-instruct-q4_k_m.gguf", "/x", 1_120_000_000L, "/x")
        val b = Core.estimateBudget(small, 2048, 0, 3850)
        assertEquals("FITS", b.verdict)
        assertTrue(b.fits)
        assertEquals(1120, b.denseMb)

        val qwen = ModelFile("Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", "/x", 9_752_076_384L, "/x")
        val ok = Core.estimateBudget(qwen, 512, 1500, 5000)
        assertEquals(1300L, ok.denseMb)
        assertEquals(1500L, ok.cacheMb)
        assertEquals("FITS", ok.verdict)
        // Any Qwen4 total above the ~3.2 GB practical ceiling is only TIGHT.
        assertEquals("TIGHT", Core.estimateBudget(qwen, 512, 2500, 5000).verdict)
        // At the trimmed-phone MemAvailable of ~4643 MB the 2.5 GB cache run is tight.
        assertEquals("TIGHT", Core.estimateBudget(qwen, 512, 2500, 4643).verdict)

        val big = Core.estimateBudget(qwen, 131072, 2500, 4643)
        assertEquals("WILL NOT FIT", big.verdict)
        assertFalse(big.fits)
        assertTrue(big.warnings.any { it.contains("16384") })
        assertTrue(big.kvMb > 3000)
    }

    @Test
    fun budgetTightAndNoModel() {
        val b = Core.estimateBudget(null, 512, 2500, 3850)
        assertTrue(b.warnings.any { it.contains("No model") })
        assertEquals("NO MODEL", b.verdict)
        assertFalse(b.fits)
        // 3250 + 300 + 72 = 3622, leaves 228 MB of 3850 -> TIGHT
        val tight = Core.estimateBudget(ModelFile("m-Q4_K_M.gguf", "/x", 3_250_000_000L, "/x"), 2048, 0, 3850)
        assertEquals("TIGHT", tight.verdict)
        // 3900 + 300 + 72 = 4272 > 3850
        val noFit = Core.estimateBudget(ModelFile("m-Q4_K_M.gguf", "/x", 3_900_000_000L, "/x"), 2048, 0, 3850)
        assertEquals("WILL NOT FIT", noFit.verdict)
    }

    @Test
    fun parsesMetricsWithColonOrUnderscoreNames() {
        val colon = """
            # HELP llama_server:prompt_tokens_total Prompt tokens
            llama_server:prompt_tokens_total 1234
            llama_server:tokens_predicted_total 567
            llama_server:requests_total 4
            llama_server:n_decode_total 4
            llama_server:kv_cache_usage_ratio 0.25
            llama_server:predicted_tokens_seconds 5.9
        """.trimIndent()
        val m = Core.parseMetrics(colon)
        assertEquals(1234L, m.promptTokens)
        assertEquals(567L, m.genTokens)
        assertEquals(4L, m.requests)
        assertEquals(0.25, m.kvCacheUsage!!, 1e-9)
        assertEquals(5.9, m.predictedTokensPerSec!!, 1e-9)

        val underscore = "llama_server_prompt_tokens_total 10\nllama_server_tokens_predicted_total 3\n"
        val m2 = Core.parseMetrics(underscore)
        assertEquals(10L, m2.promptTokens)
        assertEquals(3L, m2.genTokens)
        assertEquals(null, m2.kvCacheUsage)
    }

    @Test
    fun parsesPagerLines() {
        val enabled = "[expert-pager] enabled cache=2500MiB slots=8648 stride=303104 max_slice=303104 policy=lru workers=8 direct=1 prefetch=1 prev_prefetch=0 tensors=120"
        val e = Core.parsePagerEnabled(enabled)
        assertNotNull(e)
        assertEquals(2500, e!!.cacheMb)
        assertEquals(8648, e.slots)
        assertEquals("lru", e.policy)
        assertEquals(8, e.workers)
        assertEquals(120, e.tensors)

        val dbg = "[pager-dbg] t=12345 gen_token ops=120 read_bytes_delta=4488192000 misses_delta=14816 hits=9000"
        val d = Core.parsePagerDbgLine(dbg)
        assertNotNull(d)
        assertEquals(4488192000L, d!!.readBytes)
        assertEquals(14816L, d.misses)
        assertEquals(9000L, d.hits)
        assertNull(Core.parsePagerDbgLine("[pager-dbg] pread count=1 avg_ms=0.9"))

        val summary = "[expert-pager] cache=2500MiB slots=8648 policy=lru hits=150349 misses=209363 hit_rate=0.418 evictions=200715 read_bytes=50257256448"
        assertNull(Core.parsePagerEnabled(summary)) // summary is not the "enabled" line
        val s = Core.parsePagerSummary(summary)
        assertNotNull(s)
        assertEquals(2500, s!!.cacheMb)
        assertEquals(8648, s.slots)
        assertEquals("lru", s.policy)
        assertEquals(0.418, s.hitRate!!, 1e-9)
        assertEquals(50257256448L, s.readBytes)
        assertNull(Core.parsePagerSummary(enabled))
    }

    @Test
    fun picksCpuTemperature() {
        val out = "battery 32000\ncpu-0-0 49500\ngpu 41000\n"
        assertEquals(49.5, Core.pickTemperature(out)!!, 1e-6)
        assertEquals(47.0, Core.pickTemperature("soc 47")!!, 1e-6)
        assertNull(Core.pickTemperature(""))
        assertNull(Core.pickTemperature("cpu 999999"))
    }

    @Test
    fun comparesVersions() {
        assertTrue(Core.compareVersions("v1.2.0", "1.1.9") > 0)
        assertTrue(Core.compareVersions("1.0.0", "1.0") == 0)
        assertTrue(Core.compareVersions("1.0.0", "1.0.1") < 0)
        assertTrue(Core.compareVersions("v2.0-rc1", "v1.9") > 0)
    }

    @Test
    fun quotesShellArgs() {
        assertEquals("'abc'", Core.shellQuote("abc"))
        assertEquals("'a'\\''b'", Core.shellQuote("a'b"))
    }

    @Test
    fun curatedListHasRequiredEntries() {
        assertTrue(Core.curated.size >= 8)
        val maple = Core.curated.first { it.repo == "deepgrove/maple-preview-GGUF" }
        assertEquals("MIT", maple.license)
        assertTrue(maple.files.any { it.contains("TQ1_0") })
        assertTrue(maple.sizeText.contains("4,984,016,416"))
        val tarkh = Core.curated.first { it.repo == "RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2" }
        assertTrue(tarkh.files.any { it.endsWith(".tarkh") })
        assertTrue(Core.curated.any { it.repo == "RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2" })
        assertTrue(Core.curated.any { it.repo == "openbmb/MiniCPM5-15B-A2.5B-GGUF" })
        assertTrue(Core.curated.any { it.repo == "precision-numerics/Boole-1.7B-GGUF" })
        assertTrue(Core.curated.any { it.repo == "llmsforall/Millie-1.1-35B-A3B-Ternary" })
        val qwen = Core.curated.first { it.repo == "unsloth/Qwen4-35B-A3B-GGUF" }
        assertEquals(2, qwen.files.size)
        for (m in Core.curated) {
            assertTrue(m.repo.contains("/"))
            assertTrue(m.files.isNotEmpty())
            assertTrue(m.license.isNotBlank())
            assertTrue(m.expectedSpeed.isNotBlank())
        }
    }

    @Test
    fun filtersCuratedByTag() {
        assertEquals(Core.curated.size, Core.filterCurated("all").size)
        val ternary = Core.filterCurated("ternary")
        assertTrue(ternary.isNotEmpty())
        assertTrue(ternary.all { it.tags.contains("ternary") })
        val moe = Core.filterCurated("MoE")
        assertTrue(moe.any { it.repo == "deepgrove/maple-preview-GGUF" })
        val npu = Core.filterCurated("NPU-ready")
        assertTrue(npu.any { it.repo == "unsloth/Qwen3-1.7B-GGUF" })
        assertTrue(Core.filterCurated("Tarkh").all { it.files.any { f -> f.endsWith(".tarkh") } })
        assertTrue(Core.filterCurated("no-such-tag").isEmpty())
        for (m in Core.curated) assertTrue(m.tags.isNotEmpty())
    }

    @Test
    fun presetsExistAndCoverSettings() {
        assertTrue(Core.presets.size >= 3)
        val measured = Core.presetByName("Measured 6 tok/s")!!
        assertEquals(512, measured.ctx)
        assertEquals(2500, measured.cacheMb)
        assertFalse(measured.k8v4)
        val long = Core.presets.first { it.k8v4 && it.pagedKv }
        assertTrue(long.ctx >= 8192)
        assertNull(Core.presetByName("nope"))
        for (p in Core.presets) {
            assertTrue(p.name.isNotBlank())
            assertTrue(p.threads in 1..8)
            assertTrue(p.ctx >= 128)
        }
    }

    @Test
    fun k8v4ScalesKvEstimate() {
        val small = ModelFile("qwen2.5-1.5b-instruct-q4_k_m.gguf", "/x", 1_120_000_000L, "/x")
        val full = Core.estimateBudget(small, 8192, 0, 3850)
        val compact = Core.estimateBudget(small, 8192, 0, 3850, 0.39)
        assertTrue(compact.kvMb < full.kvMb)
        assertTrue(compact.kvMb > 0)
    }
}

package com.phantomic12.motoqwen

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import java.io.File
import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val io = Executors.newSingleThreadExecutor()
    private val net = Executors.newCachedThreadPool()
    private val ui = Handler(Looper.getMainLooper())
    private var logHandler: Handler? = null
    private var logRunnable: Runnable? = null
    private var chatMessages = ArrayList<ChatMessage>()
    private var chatBusy = false
    @Volatile private var destroyed = false
    private var chatLiveRun = false
    private val prefs by lazy { getSharedPreferences("server", MODE_PRIVATE) }
    private val tabButtons = ArrayList<Button>()
    private val content by lazy { findViewById<ViewGroup>(R.id.content) }
    private var currentTab = 0
    private var statsHandler: Handler? = null
    private var statsRunnable: Runnable? = null
    private var statsViews: StatsViews? = null

    private var models: List<ModelFile> = emptyList()
    private var selectedModel: ModelFile? = null
    private var rootTextView: TextView? = null

    // Library state
    private var hfRepo: String? = null
    private var hfFiles: List<HfFile> = emptyList()
    private var libraryStatus: TextView? = null
    private var libraryProgress: ProgressBar? = null

    // Updates state
    private var latestRelease: ReleaseInfo? = null
    private var downloadedApk: File? = null
    private var updateStatus: TextView? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ensureApiKey()
        setContentView(R.layout.activity_main)
        val tabs = listOf("Model", "Library", "Chat", "Server", "Stats", "Updates")
        val tabRow = findViewById<LinearLayout>(R.id.tabs)
        for ((i, name) in tabs.withIndex()) {
            val b = Button(this)
            b.text = name
            b.textSize = 12f
            b.setPadding(4, 4, 4, 4)
            b.isAllCaps = false
            b.setOnClickListener { showTab(i) }
            tabRow.addView(b, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            tabButtons.add(b)
        }
        rootTextView = findViewById(R.id.root_status)
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 10)
        }
        runIo {
            val ok = Root.rootOk()
            val pid = ServerManager.runningPid()
            ui.post {
                rootTextView?.text = if (ok) "Root: ok (Magisk su)" else "Root: NOT available. Grant Shell root in Magisk (Superuser tab)."
                rootTextView?.setTextColor(if (ok) Color.rgb(20, 120, 40) else Color.RED)
                if (pid != null) {
                    startServerService()
                }
            }
        }
        showTab(0)
    }

    override fun onDestroy() {
        stopStatsRefresh()
        stopLogRefresh()
        chatLiveRun = false
        destroyed = true
        io.shutdownNow()
        net.shutdownNow()
        super.onDestroy()
    }

    /** Run a background task, unless this activity is already destroyed. */
    private fun runIo(task: () -> Unit) {
        if (destroyed) return
        try { io.execute(task) } catch (_: java.util.concurrent.RejectedExecutionException) {}
    }

    private fun runNet(task: () -> Unit) {
        if (destroyed) return
        try { net.execute(task) } catch (_: java.util.concurrent.RejectedExecutionException) {}
    }

    private fun ensureApiKey() {
        if (!prefs.contains("api_key")) {
            val key = (1..32).map { "0123456789abcdef"[ (Math.random() * 16).toInt() ] }.joinToString("")
            prefs.edit().putString("api_key", key).apply()
        }
        if (!prefs.contains("port")) prefs.edit().putInt("port", Core.DEFAULT_PORT).apply()
        if (!prefs.contains("ctx")) prefs.edit().putInt("ctx", Core.DEFAULT_CTX).apply()
        if (!prefs.contains("threads")) prefs.edit().putInt("threads", Core.DEFAULT_THREADS).apply()
        if (!prefs.contains("cache")) prefs.edit().putInt("cache", Core.DEFAULT_CACHE_MB).apply()
        if (!prefs.contains("workers")) prefs.edit().putInt("workers", Core.DEFAULT_WORKERS).apply()
        if (!prefs.contains("lfu")) prefs.edit().putBoolean("lfu", false).apply()
        if (!prefs.contains("k8v4")) prefs.edit().putBoolean("k8v4", false).apply()
        if (!prefs.contains("paged_kv")) prefs.edit().putBoolean("paged_kv", false).apply()
    }

    private fun savedOptions(): PagerOptions = PagerOptions(
        lfu = prefs.getBoolean("lfu", false),
        k8v4 = prefs.getBoolean("k8v4", false),
        pagedKv = prefs.getBoolean("paged_kv", false)
    )

    private fun budgetFor(model: ModelFile?, ctx: Int, cache: Int, options: PagerOptions): Budget {
        val avail = ServerManager.readMeminfo()?.availableMb ?: 3850L
        val scale = if (options.k8v4) 0.39 else 1.0
        return Core.estimateBudget(model, ctx, cache, avail, scale)
    }

    /** Stop the running server (if any) and start it with the saved settings for this model. */
    private fun swapToModel(model: ModelFile, status: TextView, onDone: (Boolean) -> Unit = {}) {
        val ctx = prefs.getInt("ctx", Core.DEFAULT_CTX)
        val threads = prefs.getInt("threads", Core.DEFAULT_THREADS)
        val cache = prefs.getInt("cache", Core.DEFAULT_CACHE_MB)
        val workers = prefs.getInt("workers", Core.DEFAULT_WORKERS)
        val port = prefs.getInt("port", Core.DEFAULT_PORT)
        val options = savedOptions()
        if (ctx < 128 || threads !in 1..8 || port !in 1024..65535) {
            toast("Check context, threads (1-8) and port on the Model tab")
            onDone(false)
            return
        }
        status.text = "Stopping old server and starting ${model.name}..."
        runIo {
            var resolved = model
            if (resolved.sizeBytes <= 0) {
                val sz = Root.run("stat -c '%s' ${Core.shellQuote(model.path)} 2>/dev/null").out.trim().toLongOrNull() ?: 0L
                resolved = ModelFile(model.name, model.path, sz, model.dir)
            }
            val b = budgetFor(resolved, ctx, cache, options)
            if (!b.fits) {
                ui.post {
                    status.text = "Using ${resolved.name}"
                    toast("Will not fit: ${b.totalMb} MB > ${b.availableMb} MB available")
                    onDone(false)
                }
                return@runIo
            }
            prefs.edit().putString("model_path", resolved.path).apply()
            selectedModel = resolved
            ServerManager.stop()
            val r = ServerManager.start(resolved, ctx, threads, cache, workers, port, prefs.getString("api_key", "") ?: "", options)
            val model = resolved
            val summary = if (r.ok) "Started ${model.name}: ${r.out.trim().lines().lastOrNull()}" else "Start failed (${r.code}): ${r.err.trim().take(200)}"
            ui.post {
                status.text = summary
                if (r.ok) startServerService()
                else toast(summary)
                onDone(r.ok)
            }
        }
    }

    /** Start the stats service. Android blocks this while the app is in the background, so ignore that case. */
    private fun startServerService() {
        try {
            startService(Intent(this, ServerService::class.java).setAction(ServerService.ACTION_POLL))
        } catch (e: Exception) {
            // Background start is not allowed. The service starts the next time the app is in front.
        }
    }

    private fun stopLogRefresh() {
        logRunnable?.let { logHandler?.removeCallbacks(it) }
        logRunnable = null
        logHandler = null
    }

    private fun showTab(index: Int) {
        stopStatsRefresh()
        stopLogRefresh()
        chatLiveRun = false
        currentTab = index
        for (i in tabButtons.indices) {
            tabButtons[i].setBackgroundColor(if (i == index) Color.rgb(33, 110, 200) else Color.rgb(225, 225, 225))
            tabButtons[i].setTextColor(if (i == index) Color.WHITE else Color.BLACK)
        }
        content.removeAllViews()
        when (index) {
            0 -> buildModelScreen()
            1 -> buildLibraryScreen()
            2 -> buildChatScreen()
            3 -> buildServerScreen()
            4 -> buildStatsScreen()
            5 -> buildUpdatesScreen()
        }
    }

    // ---------- helpers ----------

    private fun container(): LinearLayout {
        val root = LinearLayout(this)
        root.orientation = LinearLayout.VERTICAL
        root.setPadding(dp(12), dp(8), dp(12), dp(24))
        val scroll = ScrollView(this)
        scroll.addView(root)
        content.addView(scroll, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))
        return root
    }

    private fun header(parent: LinearLayout, text: String) {
        val tv = TextView(this)
        tv.text = text
        tv.textSize = 17f
        tv.setTypeface(Typeface.DEFAULT_BOLD)
        tv.setPadding(0, dp(10), 0, dp(4))
        parent.addView(tv)
    }

    private fun label(parent: LinearLayout, text: String): TextView {
        val tv = TextView(this)
        tv.text = text
        tv.textSize = 13f
        tv.setPadding(0, dp(4), 0, dp(2))
        parent.addView(tv)
        return tv
    }

    private fun button(parent: LinearLayout, text: String, onClick: () -> Unit): Button {
        val b = Button(this)
        b.text = text
        b.isAllCaps = false
        b.setOnClickListener { onClick() }
        parent.addView(b)
        return b
    }

    private fun buttonRow(parent: LinearLayout, vararg buttons: Button) {
        val row = LinearLayout(this)
        row.orientation = LinearLayout.HORIZONTAL
        for (b in buttons) {
            (b.parent as? ViewGroup)?.removeView(b)
            row.addView(b, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        }
        parent.addView(row)
    }

    private fun field(parent: LinearLayout, labelText: String, value: String, numeric: Boolean = true): EditText {
        label(parent, labelText)
        val e = EditText(this)
        e.setText(value)
        if (numeric) e.inputType = InputType.TYPE_CLASS_NUMBER
        parent.addView(e)
        return e
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun toast(msg: String) = android.widget.Toast.makeText(this, msg, android.widget.Toast.LENGTH_LONG).show()

    private fun copy(text: String, what: String) {
        val cm = getSystemService(ClipboardManager::class.java)
        cm.setPrimaryClip(ClipData.newPlainText(what, text))
        toast("Copied $what")
    }

    private fun lanIp(): String {
        try {
            val ifaces = NetworkInterface.getNetworkInterfaces()
            for (iface in java.util.Collections.list(ifaces)) {
                if (!iface.isUp || iface.isLoopback) continue
                for (addr in java.util.Collections.list(iface.inetAddresses)) {
                    if (addr is Inet4Address && !addr.isLoopbackAddress) return addr.hostAddress ?: ""
                }
            }
        } catch (_: Exception) {}
        return "127.0.0.1"
    }

    // ---------- Model screen ----------

    private fun buildModelScreen() {
        val root = container()
        header(root, "Model and server settings")
        val status = label(root, "Server: checking...")
        val listLabel = label(root, "Installed models")
        val spinner = Spinner(this)
        root.addView(spinner)
        val budgetView = TextView(this)
        budgetView.textSize = 13f
        budgetView.setPadding(0, dp(6), 0, dp(6))

        val ctxField = field(root, "Context size (-c)", prefs.getInt("ctx", Core.DEFAULT_CTX).toString())
        val threadsField = field(root, "Compute threads (-t)", prefs.getInt("threads", Core.DEFAULT_THREADS).toString())
        val cacheField = field(root, "Pager cache MB (Qwen4 only)", prefs.getInt("cache", Core.DEFAULT_CACHE_MB).toString())
        val workersField = field(root, "Pager read workers", prefs.getInt("workers", Core.DEFAULT_WORKERS).toString())
        val portField = field(root, "Server port", prefs.getInt("port", Core.DEFAULT_PORT).toString())

        header(root, "Presets and pager options")
        val presetSpinner = Spinner(this)
        val presetNames = listOf("Custom") + Core.presets.map { it.name }
        val presetAdapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, ArrayList(presetNames))
        presetAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        presetSpinner.adapter = presetAdapter
        root.addView(presetSpinner)
        val presetNote = label(root, "Pick a preset to fill the fields below, then adjust as needed.")
        val lfuBox = CheckBox(this)
        lfuBox.text = "LFU whole-expert hot pool (LLAMA_PAGER_LFU=1, Qwen4 only)"
        lfuBox.isChecked = prefs.getBoolean("lfu", false)
        root.addView(lfuBox)
        val k8v4Box = CheckBox(this)
        k8v4Box.text = "K8V4 compact KV cache (LLAMA_KV_K8V4=1, q8_0 K + q4_0 V)"
        k8v4Box.isChecked = prefs.getBoolean("k8v4", false)
        root.addView(k8v4Box)
        val pagedBox = CheckBox(this)
        pagedBox.text = "Block-paged KV cache (LLAMA_KV_PAGED=1, hot blocks in RAM)"
        pagedBox.isChecked = prefs.getBoolean("paged_kv", false)
        root.addView(pagedBox)
        root.addView(budgetView)

        val logView = TextView(this)
        logView.textSize = 11f
        logView.typeface = Typeface.MONOSPACE
        logView.setPadding(0, dp(8), 0, 0)

        fun refreshBudget() {
            val ctx = ctxField.text.toString().toIntOrNull() ?: Core.DEFAULT_CTX
            val cache = cacheField.text.toString().toIntOrNull() ?: Core.DEFAULT_CACHE_MB
            val opts = PagerOptions(lfuBox.isChecked, k8v4Box.isChecked, pagedBox.isChecked)
            val b = budgetFor(selectedModel, ctx, cache, opts)
            val sb = StringBuilder()
            sb.append("Memory budget before apply:\n")
            sb.append("  dense/model ${b.denseMb} MB + cache ${b.cacheMb} MB + KV ${b.kvMb} MB + runtime ${b.runtimeMb} MB = ${b.totalMb} MB\n")
            sb.append("  MemAvailable ${b.availableMb} MB -> ${b.verdict}\n")
            for (w in b.warnings) sb.append("  ! $w\n")
            budgetView.text = sb.toString()
            budgetView.setTextColor(if (b.verdict == "FITS") Color.rgb(20, 110, 40) else Color.rgb(190, 60, 0))
        }

        val watcher = object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) { refreshBudget() }
        }
        ctxField.addTextChangedListener(watcher)
        cacheField.addTextChangedListener(watcher)
        lfuBox.setOnCheckedChangeListener { _, _ -> refreshBudget() }
        k8v4Box.setOnCheckedChangeListener { _, _ -> refreshBudget() }
        pagedBox.setOnCheckedChangeListener { _, _ -> refreshBudget() }

        presetSpinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (position == 0) return
                val p = Core.presets.getOrNull(position - 1) ?: return
                ctxField.setText(p.ctx.toString())
                threadsField.setText(p.threads.toString())
                cacheField.setText(p.cacheMb.toString())
                workersField.setText(p.workers.toString())
                lfuBox.isChecked = p.lfu
                k8v4Box.isChecked = p.k8v4
                pagedBox.isChecked = p.pagedKv
                presetNote.text = "${p.name}: ${p.note}"
                refreshBudget()
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
        }

        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, arrayListOf("Scanning..."))
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        spinner.adapter = adapter
        spinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) {
                selectedModel = models.getOrNull(position)
                selectedModel?.let { prefs.edit().putString("model_path", it.path).apply() }
                refreshBudget()
            }
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
        }

        fun scanModels() {
            runIo {
                val cmd = Core.MODEL_DIRS.joinToString("; ") { d ->
                    "for f in \"$d\"/*.gguf \"$d\"/*/*.gguf; do [ -f \"\$f\" ] && stat -c '%s %n' \"\$f\"; done 2>/dev/null"
                }
                val r = Root.run(cmd, 20)
                val list = Core.parseModelList(r.out)
                val saved = prefs.getString("model_path", null)
                ui.post {
                    models = list
                    adapter.clear()
                    if (list.isEmpty()) {
                        adapter.add("No .gguf files in ${Core.MODEL_DIRS.joinToString(", ")}")
                    } else {
                        for (m in list) adapter.add("${m.name}\n${Core.formatBytes(m.sizeBytes)} | ${m.quant}")
                    }
                    adapter.notifyDataSetChanged()
                    val idx = list.indexOfFirst { it.path == saved }.takeIf { it >= 0 } ?: 0
                    if (list.isNotEmpty()) spinner.setSelection(idx)
                    selectedModel = list.getOrNull(idx)
                    refreshBudget()
                }
            }
        }

        val refreshBtn = button(root, "Rescan model folders") { scanModels() }
        val startBtn = button(root, "Start server with these settings") {
            val model = selectedModel
            if (model == null) {
                toast("Select a model first")
                return@button
            }
            val ctx = ctxField.text.toString().toIntOrNull() ?: 0
            val threads = threadsField.text.toString().toIntOrNull() ?: 0
            val cache = cacheField.text.toString().toIntOrNull() ?: 2500
            val workers = workersField.text.toString().toIntOrNull() ?: 8
            val port = portField.text.toString().toIntOrNull() ?: 8080
            if (ctx < 128 || threads !in 1..8 || port !in 1024..65535) {
                toast("Check context, threads (1-8) and port")
                return@button
            }
            val opts = PagerOptions(lfuBox.isChecked, k8v4Box.isChecked, pagedBox.isChecked)
            val b = budgetFor(model, ctx, cache, opts)
            if (!b.fits) {
                toast("Will not fit: ${b.totalMb} MB > ${b.availableMb} MB available. Lower context or cache.")
                return@button
            }
            prefs.edit().putInt("ctx", ctx).putInt("threads", threads)
                .putInt("cache", cache).putInt("workers", workers).putInt("port", port)
                .putBoolean("lfu", opts.lfu).putBoolean("k8v4", opts.k8v4).putBoolean("paged_kv", opts.pagedKv).apply()
            status.text = "Starting server..."
            runIo {
                val r = ServerManager.start(model, ctx, threads, cache, workers, port, prefs.getString("api_key", "") ?: "", opts)
                val summary = if (r.ok) "Started: ${r.out.trim().lines().lastOrNull()}" else "Start failed (${r.code}): ${r.err.trim().take(200)} ${r.out.trim().take(100)}"
                val log = ServerManager.readLogTail(3).trim()
                ui.post {
                    status.text = summary
                    logView.text = log
                    if (r.ok) {
                        startServerService()
                    } else {
                        toast(summary)
                    }
                }
            }
        }
        val stopBtn = button(root, "Stop server") {
            status.text = "Stopping..."
            runIo {
                val r = ServerManager.stop()
                ui.post {
                    status.text = "Stopped: ${r.out.trim().take(100)}"
                    startService(Intent(this@MainActivity, ServerService::class.java).setAction(ServerService.ACTION_STOP))
                }
            }
        }
        buttonRow(root, startBtn, stopBtn)
        root.addView(logView)

        fun refreshStatus() {
            runIo {
                val pid = ServerManager.runningPid()
                val bin = ServerManager.serverBinary()
                val mem = ServerManager.readMeminfo()
                val p = ServerManager.resolvePort(prefs.getInt("port", Core.DEFAULT_PORT))
                val blood = ServerManager.bloodHealthy(p)
                ui.post {
                    val sb = StringBuilder()
                    sb.append(if (pid != null) "Server: RUNNING pid $pid" else "Server: stopped")
                    sb.append(if (blood) "\nEngine: Blood chat server on port $p (use tools/qwen4-chat/start.sh and stop.sh to manage it)" else "\nBinary: $bin")
                    if (mem != null) sb.append("\nRAM: ${mem.usedMb} MB used / ${mem.availableMb} MB available, swap ${mem.swapUsedMb} MB")
                    status.text = sb.toString()
                }
            }
        }
        refreshStatus()
        scanModels()
        refreshBudget()

        // When returning to this tab after start, refresh server state on a timer once.
        val h = Handler(Looper.getMainLooper())
        h.postDelayed({ if (currentTab == 0) refreshStatus() }, 1200)
    }

    // ---------- Library screen ----------

    private fun buildLibraryScreen() {
        val root = container()
        header(root, "Recommended models for rtwo")
        val status = TextView(this)
        status.textSize = 12f
        status.setPadding(0, dp(4), 0, dp(4))
        libraryStatus = status
        root.addView(status)
        val progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal)
        progress.max = 1000
        progress.visibility = View.GONE
        libraryProgress = progress
        root.addView(progress)

        header(root, "Server quick state")
        val quickStatus = label(root, "Server: checking...")
        val quickStart = button(root, "Start last model") {
            val saved = prefs.getString("model_path", null)
            if (saved == null) {
                status.text = "No model selected. Pick one on the Model tab first."
                return@button
            }
            swapToModel(ModelFile(saved.substringAfterLast('/'), saved, 0L, saved.substringBeforeLast('/')), quickStatus) { ok ->
                if (ok) quickStatus.text = "Running ${saved.substringAfterLast('/')} (pid ${ServerManager.lastStats.pid ?: "?"})"
            }
        }
        val quickStop = button(root, "Stop server") {
            quickStatus.text = "Stopping..."
            runIo {
                val r = ServerManager.stop()
                ui.post {
                    quickStatus.text = "Stopped: ${r.out.trim().take(100)}"
                    startService(Intent(this@MainActivity, ServerService::class.java).setAction(ServerService.ACTION_STOP))
                }
            }
        }
        buttonRow(root, quickStart, quickStop)
        val quickRefresh = button(root, "Refresh server state") {
            runIo {
                val pid = ServerManager.runningPid()
                val p = ServerManager.resolvePort(prefs.getInt("port", Core.DEFAULT_PORT))
                val blood = ServerManager.bloodHealthy(p)
                ui.post {
                    quickStatus.text = when {
                        pid != null && blood -> "Server: RUNNING pid $pid (Blood chat server, port $p)"
                        pid != null -> "Server: RUNNING pid $pid (model: ${prefs.getString("model_path", "?")?.substringAfterLast('/')})"
                        else -> "Server: stopped"
                    }
                }
            }
        }
        quickRefresh.textSize = 12f

        header(root, "Model cards")
        val filterRow = LinearLayout(this)
        filterRow.orientation = LinearLayout.HORIZONTAL
        root.addView(filterRow)
        val curatedBox = LinearLayout(this)
        curatedBox.orientation = LinearLayout.VERTICAL
        root.addView(curatedBox)

        fun buildCards(filter: String) {
            curatedBox.removeAllViews()
            status.text = "${Core.filterCurated(filter).size} model(s) shown" + (if (filter == "all") "" else " with tag $filter")
            for (m in Core.filterCurated(filter)) {
                val box = LinearLayout(this)
                box.orientation = LinearLayout.VERTICAL
                box.setPadding(dp(8), dp(8), dp(8), dp(8))
                box.setBackgroundColor(Color.rgb(242, 244, 248))
                val lp = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                lp.setMargins(0, 0, 0, dp(8))
                curatedBox.addView(box, lp)
                val title = TextView(this)
                title.text = m.title
                title.setTypeface(Typeface.DEFAULT_BOLD)
                box.addView(title)
                val info = TextView(this)
                info.textSize = 12f
                info.text = "Repo: ${m.repo}\nFile: ${m.files.joinToString(", ")}\nSize: ${m.sizeText}\nSpeed: ${m.expectedSpeed}\nLicense: ${m.license}" +
                    (if (m.tags.isNotEmpty()) "\nTags: ${m.tags.joinToString(", ")}" else "") +
                    (if (m.note.isNotEmpty()) "\nNote: ${m.note}" else "")
                box.addView(info)
                val link = TextView(this)
                link.textSize = 11f
                link.text = "https://huggingface.co/${m.repo}"
                link.setTextColor(Color.rgb(20, 80, 200))
                link.setOnClickListener { copy("https://huggingface.co/${m.repo}", "link") }
                box.addView(link)
                val dl = button(box, "Download into ${Core.QWEN_DIR}/models") {
                val files = ArrayList<HfFile>()
                status.text = "Checking repo ${m.repo}..."
                runIo {
                    val (listed, err) = HuggingFace.listGguf(m.repo)
                    if (listed.isEmpty()) {
                        ui.post { status.text = "Repo lookup failed: $err" }
                        return@runIo
                    }
                    val wanted = m.files.map { it.substringAfterLast('/') }
                    val chosen = listed.filter { f -> wanted.any { w -> f.path.endsWith(w) } }
                    val todo = if (chosen.isNotEmpty()) chosen else listed
                    ui.post {
                        status.text = "Downloading ${todo.size} file(s) from ${m.repo}..."
                        progress.visibility = View.VISIBLE
                        progress.progress = 0
                    }
                    for (f in todo) {
                        val (ok, msg) = HuggingFace.download(this, m.repo, f.path, f.sha256, Core.QWEN_DIR + "/models") { done, total, sha ->
                            ui.post {
                                if (total > 0) progress.progress = ((done * 1000) / total).toInt()
                                status.text = "${f.path}: ${Core.formatBytes(done)} / ${Core.formatBytes(total)}" +
                                    (if (sha != null) "\n$sha" else "")
                            }
                        }
                        if (!ok) {
                            ui.post { status.text = "Download failed: $msg"; progress.visibility = View.GONE }
                            return@runIo
                        }
                    }
                    ui.post {
                        status.text = "Download finished: ${todo.joinToString(", ") { it.path }}"
                        progress.visibility = View.GONE
                    }
                }
            }
            }
        }
        for (tag in listOf("all", "ternary", "MoE", "NPU-ready", "Tarkh", "dense")) {
            val fb = Button(this)
            fb.text = tag
            fb.textSize = 10f
            fb.isAllCaps = false
            fb.setPadding(2, 2, 2, 2)
            fb.setOnClickListener { buildCards(tag) }
            filterRow.addView(fb, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        }
        buildCards("all")
        quickRefresh.performClick()

        header(root, "Search Hugging Face")
        label(root, "Repo name (owner/name) or search words")
        val query = EditText(this)
        query.hint = "e.g. unsloth/Qwen4-35B-A3B-GGUF or maple"
        root.addView(query)
        val resultsBox = LinearLayout(this)
        resultsBox.orientation = LinearLayout.VERTICAL
        root.addView(resultsBox)

        fun showRepo(repo: String) {
            status.text = "Loading $repo ..."
            resultsBox.removeAllViews()
            runIo {
                val (files, err) = HuggingFace.listGguf(repo)
                ui.post {
                    if (files.isEmpty()) {
                        status.text = "No .gguf/.tarkh files: $err"
                        return@post
                    }
                    hfRepo = repo
                    hfFiles = files
                    status.text = "${files.size} model file(s) in $repo"
                    for (f in files) {
                        val row = LinearLayout(this@MainActivity)
                        row.orientation = LinearLayout.VERTICAL
                        row.setPadding(0, dp(4), 0, dp(4))
                        val t = TextView(this@MainActivity)
                        t.textSize = 12f
                        t.text = "${f.path.substringAfterLast('/')}\n${Core.formatBytes(f.sizeBytes)} | " +
                            (if (f.sha256 != null) "sha256 ${f.sha256.take(12)}..." else "no sha256 from HF")
                        row.addView(t)
                        val b = button(row, "Download") {
                            status.text = "Downloading ${f.path} ..."
                            progress.visibility = View.VISIBLE
                            progress.progress = 0
                            runIo {
                                val (ok, msg) = HuggingFace.download(this@MainActivity, repo, f.path, f.sha256, Core.QWEN_DIR + "/models") { done, total, sha ->
                                    ui.post {
                                        if (total > 0) progress.progress = ((done * 1000) / total).toInt()
                                        status.text = "${f.path}: ${Core.formatBytes(done)} / ${Core.formatBytes(total)}" +
                                            (if (sha != null) "\n$sha" else "")
                                    }
                                }
                                ui.post {
                                    status.text = msg
                                    progress.visibility = View.GONE
                                }
                            }
                        }
                        resultsBox.addView(row)
                    }
                }
            }
        }

        button(root, "Search / open repo") {
            val text = query.text.toString().trim()
            if (text.isEmpty()) return@button
            if (text.contains('/')) {
                showRepo(text)
            } else {
                status.text = "Searching..."
                runIo {
                    val (repos, err) = HuggingFace.searchRepos(text)
                    ui.post {
                        resultsBox.removeAllViews()
                        if (repos.isEmpty()) {
                            status.text = "No repos: $err"
                        } else {
                            status.text = "${repos.size} repo(s); tap one to list GGUF files"
                            for (r in repos) {
                                val b = button(resultsBox, r) { showRepo(r) }
                                b.textSize = 12f
                            }
                        }
                    }
                }
            }
        }

        header(root, "Installed models")
        val installedBox = LinearLayout(this)
        installedBox.orientation = LinearLayout.VERTICAL
        root.addView(installedBox)

        fun refreshInstalled() {
            runIo {
                val cmd = Core.MODEL_DIRS.joinToString("; ") { d ->
                    "for f in \"$d\"/*.gguf \"$d\"/*/*.gguf; do [ -f \"\$f\" ] && stat -c '%s %n' \"\$f\"; done 2>/dev/null"
                }
                val list = Core.parseModelList(Root.run(cmd, 20).out)
                ui.post {
                    installedBox.removeAllViews()
                    if (list.isEmpty()) {
                        val t = TextView(this@MainActivity)
                        t.text = "No models installed."
                        installedBox.addView(t)
                    }
                    for (m in list) {
                        val row = LinearLayout(this@MainActivity)
                        row.orientation = LinearLayout.HORIZONTAL
                        val t = TextView(this@MainActivity)
                        t.textSize = 12f
                        t.text = "${m.name}\n${Core.formatBytes(m.sizeBytes)} | ${m.path}"
                        row.addView(t, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
                        val use = button(row, "Use") {
                            swapToModel(m, quickStatus) { ok -> if (ok) refreshInstalled() }
                        }
                        use.textSize = 11f
                        val del = button(row, "Delete") {
                            runIo {
                                val r = HuggingFace.deleteModel(m.path)
                                ui.post {
                                    toast(if (r.ok) "Deleted ${m.name}" else "Delete failed: ${r.err.take(120)}")
                                    refreshInstalled()
                                }
                            }
                        }
                        installedBox.addView(row)
                    }
                }
            }
        }
        refreshInstalled()
    }

    // ---------- Chat screen ----------

    private fun buildChatScreen() {
        val root = container()
        header(root, "Chat with the local server")
        val live = label(root, "Server: checking...")
        val transcript = TextView(this)
        transcript.textSize = 13f
        transcript.typeface = Typeface.MONOSPACE
        transcript.setPadding(0, dp(6), 0, dp(6))
        root.addView(transcript)

        fun render() {
            val sb = StringBuilder()
            if (chatMessages.isEmpty()) {
                sb.append("No messages yet. Start the server on the Model tab, then type a prompt below.")
            } else {
                for (m in chatMessages) {
                    sb.append(if (m.role == "assistant") "Assistant:" else "You:").append("\n")
                    sb.append(m.text).append("\n\n")
                }
            }
            transcript.text = sb.toString()
        }

        if (chatMessages.isEmpty()) {
            chatMessages = ArrayList(ChatStore.load(this))
        }
        render()

        val input = EditText(this)
        input.hint = "Type a message"
        input.setMinLines(2)
        root.addView(input)

        var liveHandler: Handler? = null
        var liveRunnable: Runnable? = null
        val livePoll = object {
            var prevGen = -1L
            var prevPrompt = -1L
            var prevTime = 0L
        }

        fun stopLive() {
            chatLiveRun = false
            liveRunnable?.let { liveHandler?.removeCallbacks(it) }
            liveRunnable = null
            liveHandler = null
        }

        fun startLive(port: Int, key: String, label: TextView) {
            stopLive()
            chatLiveRun = true
            livePoll.prevGen = -1L
            livePoll.prevPrompt = -1L
            livePoll.prevTime = 0L
            val h = Handler(Looper.getMainLooper())
            liveHandler = h
            val r = object : Runnable {
                override fun run() {
                    if (!chatLiveRun || currentTab != 2) return
                    runIo {
                        val c = ServerManager.readCounters(port, key)
                        ui.post {
                            if (!chatLiveRun) return@post
                            if (c != null) {
                                val now = System.currentTimeMillis()
                                if (livePoll.prevTime > 0) {
                                    val dt = (now - livePoll.prevTime) / 1000.0
                                    val dg = c.genTokens - livePoll.prevGen
                                    val dp = c.promptTokens - livePoll.prevPrompt
                                    if (dt > 0.2 && dg >= 0 && dp >= 0) {
                                        label.text = "Live: prompt ${String.format(Locale.US, "%.1f", dp / dt)} tok/s | generation ${String.format(Locale.US, "%.1f", dg / dt)} tok/s"
                                    }
                                }
                                livePoll.prevGen = c.genTokens
                                livePoll.prevPrompt = c.promptTokens
                                livePoll.prevTime = now
                            }
                        }
                    }
                    h.postDelayed(this, 1000)
                }
            }
            liveRunnable = r
            h.post(r)
        }

        fun send() {
            val text = input.text.toString().trim()
            if (text.isEmpty()) return
            if (chatBusy) {
                toast("Wait for the current reply")
                return
            }
            chatMessages.add(ChatMessage("user", text))
            input.setText("")
            render()
            ChatStore.save(this, chatMessages)
            val payload = chatMessages.map { it.role to it.text }
            val port = ServerManager.resolvePort(prefs.getInt("port", Core.DEFAULT_PORT))
            val key = prefs.getString("api_key", "") ?: ""
            chatBusy = true
            if (ServerManager.bloodHealthy(port)) {
                live.text = "Waiting for Blood chat server on port $port..."
            } else {
                live.text = "Waiting for server (prompt processing)..."
                startLive(port, key, live)
            }
            runNet {
                val modelId = ServerManager.modelId(port, key)
                val res = ServerManager.chatComplete(port, key, modelId, payload)
                ui.post {
                    chatBusy = false
                    stopLive()
                    if (res.ok) {
                        chatMessages.add(ChatMessage("assistant", res.reply.ifBlank { "(empty reply)" }))
                        ChatStore.save(this, chatMessages)
                        render()
                        val parts = ArrayList<String>()
                        parts.add("Last reply: prompt ${Core.formatRate(res.promptPerSec)} tok/s (${res.promptTokens} tok)")
                        parts.add("generation ${Core.formatRate(res.genPerSec)} tok/s (${res.genTokens} tok)")
                        parts.add("wall ${String.format(Locale.US, "%.1f", res.wallSec)} s")
                        live.text = parts.joinToString(" | ")
                    } else {
                        live.text = "Request failed: ${res.error}"
                    }
                }
            }
        }

        val sendBtn = button(root, "Send") { send() }
        val newBtn = button(root, "New chat") {
            chatMessages.clear()
            ChatStore.clear(this)
            render()
            live.text = "Cleared chat history."
        }
        buttonRow(root, sendBtn, newBtn)
        val copyBtn = button(root, "Copy last reply") {
            val last = chatMessages.lastOrNull { it.role == "assistant" } ?: chatMessages.lastOrNull()
            if (last == null) toast("No reply to copy") else copy(last.text, "reply")
        }
        val shareBtn = button(root, "Share last reply") {
            val last = chatMessages.lastOrNull { it.role == "assistant" } ?: chatMessages.lastOrNull()
            if (last == null) {
                toast("No reply to share")
            } else {
                val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, last.text)
                startActivity(Intent.createChooser(send, "Share reply"))
            }
        }
        buttonRow(root, copyBtn, shareBtn)
        val loadBtn = button(root, "Reload saved chat") {
            chatMessages = ArrayList(ChatStore.load(this))
            render()
            live.text = "Loaded ${chatMessages.size} message(s) from saved chat."
        }
        loadBtn.textSize = 12f
        runIo {
            val pid = ServerManager.runningPid()
            val p = ServerManager.resolvePort(prefs.getInt("port", Core.DEFAULT_PORT))
            val engine = if (ServerManager.bloodHealthy(p)) "Blood chat server" else "llama-server"
            ui.post {
                if (currentTab == 2) {
                    live.text = if (pid != null) "Server: RUNNING pid $pid ($engine, port $p)" else "Server: not running. Start it on the Model tab or Library tab."
                }
            }
        }
    }

    // ---------- Server screen ----------

    private fun buildServerScreen() {
        val root = container()
        header(root, "OpenAI-compatible server")
        val ip = lanIp()
        val port = prefs.getInt("port", Core.DEFAULT_PORT)
        val baseUrl = "http://$ip:$port"
        val apiUrl = "$baseUrl/v1"
        val info = TextView(this)
        info.textSize = 14f
        info.text = "API URL: $apiUrl\nLocal check URL: http://127.0.0.1:$port/v1\nBind address: 0.0.0.0 (reachable on the home LAN)\nEndpoint for clients: ${baseUrl}/v1/chat/completions"
        root.addView(info)
        val engineLine = label(root, "Engine: checking...")
        runIo {
            val p = ServerManager.resolvePort(prefs.getInt("port", Core.DEFAULT_PORT))
            val blood = ServerManager.bloodHealthy(p)
            val pid = ServerManager.runningPid()
            ui.post {
                if (currentTab == 3) {
                    engineLine.text = when {
                        blood -> "Engine: Blood chat server on port $p (pid ${pid ?: "?"}). Endpoint: POST /chat with {\"prompt\":\"...\",\"max_tokens\":N}. It has no /v1 API and no /metrics."
                        pid != null -> "Engine: llama-server-style server on port $p (pid $pid)."
                        else -> "Engine: no server found on port $p or port ${Core.BLOOD_PORT}."
                    }
                }
            }
        }

        val key = prefs.getString("api_key", "") ?: ""
        val keyField = field(root, "API key (sent to llama-server as --api-key)", key, numeric = false)
        label(root, "The server starts with this key when the field is not empty. Clients send 'Authorization: Bearer <key>'. Clear the field to serve without a key on the home network.")
        val saveBtn = button(root, "Save key") {
            val v = keyField.text.toString().trim()
            val safe = v.filter { it.isLetterOrDigit() || it == '-' || it == '_' }
            prefs.edit().putString("api_key", safe).apply()
            keyField.setText(safe)
            toast("Key saved. Restart the server to apply.")
        }
        val genBtn = button(root, "Generate new key") {
            val k = (1..32).map { "0123456789abcdef"[(Math.random() * 16).toInt()] }.joinToString("")
            keyField.setText(k)
            prefs.edit().putString("api_key", k).apply()
            toast("New key saved. Restart the server to apply.")
        }
        buttonRow(root, saveBtn, genBtn)

        val copyUrl = button(root, "Copy API base URL") { copy(apiUrl, "API URL") }
        val copyKey = button(root, "Copy API key") { copy(keyField.text.toString(), "API key") }
        buttonRow(root, copyUrl, copyKey)

        val result = label(root, "Quick check: not run")
        button(root, "Check /v1/models") {
            val k = keyField.text.toString().trim()
            val p = prefs.getInt("port", Core.DEFAULT_PORT)
            result.text = "Checking http://127.0.0.1:$p/v1/models ..."
            runIo {
                val (ok, body) = ServerManager.checkModels(p, k)
                ui.post { result.text = if (ok) "OK /v1/models answered:\n${body.take(300)}" else "FAILED: $body" }
            }
        }
        button(root, "Show status and log") {
            runIo {
                val pid = ServerManager.runningPid()
                val log = ServerManager.readLogTail(120)
                ui.post {
                    result.text = (if (pid != null) "Running pid $pid" else "Not running") + "\n--- log tail ---\n" + log.takeLast(6000)
                }
            }
        }

        header(root, "Server log")
        val autoLog = CheckBox(this)
        autoLog.text = "Auto-refresh log every 2 s while on this tab"
        root.addView(autoLog)
        val logView = TextView(this)
        logView.textSize = 11f
        logView.typeface = Typeface.MONOSPACE
        logView.setPadding(0, dp(6), 0, 0)
        root.addView(logView)

        fun loadLog() {
            runIo {
                val log = ServerManager.readLogTail(120)
                ui.post {
                    if (currentTab == 3) {
                        logView.text = if (log.isBlank()) "(log is empty or missing: ${Core.LOG_FILE} or ${Core.CHAT_LOG})" else log.takeLast(8000)
                    }
                }
            }
        }
        autoLog.setOnCheckedChangeListener { _, checked ->
            stopLogRefresh()
            if (!checked) return@setOnCheckedChangeListener
            loadLog()
            val h = Handler(Looper.getMainLooper())
            logHandler = h
            val r = object : Runnable {
                override fun run() {
                    if (currentTab == 3 && autoLog.isChecked) {
                        loadLog()
                        h.postDelayed(this, 2000)
                    }
                }
            }
            logRunnable = r
            h.postDelayed(r, 2000)
        }
        button(root, "Refresh log now") { loadLog() }
    }

    // ---------- Stats screen ----------

    private class StatsViews(val body: TextView, val experts: TextView)

    private fun buildStatsScreen() {
        val root = container()
        header(root, "Live stats (while a model runs)")
        val body = TextView(this)
        body.textSize = 13f
        body.typeface = Typeface.MONOSPACE
        root.addView(body)
        val experts = TextView(this)
        experts.textSize = 12f
        experts.setPadding(0, dp(8), 0, 0)
        root.addView(experts)
        statsViews = StatsViews(body, experts)

        header(root, "Benchmark")
        label(root, "Runs a fixed prompt (64 max tokens, temp 0) and records prompt and generation tokens/s from the server timings.")
        val benchStatus = TextView(this)
        benchStatus.textSize = 12f
        val benchResults = TextView(this)
        benchResults.textSize = 12f
        benchResults.typeface = Typeface.MONOSPACE
        benchResults.setPadding(0, dp(4), 0, dp(4))
        root.addView(benchStatus)
        root.addView(benchResults)
        fun renderBench() {
            val saved = prefs.getString("bench_results", "") ?: ""
            benchResults.text = if (saved.isBlank()) "No benchmark runs recorded yet." else saved
        }
        renderBench()
        button(root, "Run benchmark now") {
            if (benchStatus.text == "Running benchmark...") return@button
            benchStatus.text = "Running benchmark..."
            val port = ServerManager.resolvePort(prefs.getInt("port", Core.DEFAULT_PORT))
            val key = prefs.getString("api_key", "") ?: ""
            val prompt = "Explain in three short sentences why the sky is blue."
            runNet {
                val modelId = ServerManager.modelId(port, key)
                val res = ServerManager.chatComplete(port, key, modelId, listOf("user" to prompt), maxTokens = 64)
                ui.post {
                    if (!res.ok) {
                        benchStatus.text = "Benchmark failed: ${res.error}"
                    } else {
                        val stamp = java.text.SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(java.util.Date())
                        val line = "$stamp | $modelId | prompt ${Core.formatRate(res.promptPerSec)} tok/s (${res.promptTokens} tok) | gen ${Core.formatRate(res.genPerSec)} tok/s (${res.genTokens} tok) | wall ${String.format(Locale.US, "%.1f", res.wallSec)} s"
                        benchStatus.text = "Done: $line"
                        val old = prefs.getString("bench_results", "") ?: ""
                        prefs.edit().putString("bench_results", (line + "\n" + old).lines().filter { it.isNotBlank() }.take(10).joinToString("\n")).apply()
                        renderBench()
                    }
                }
            }
        }
        startStatsRefresh()
    }

    private fun startStatsRefresh() {
        stopStatsRefresh()
        val h = Handler(Looper.getMainLooper())
        statsHandler = h
        val r = object : Runnable {
            override fun run() {
                renderStats()
                if (currentTab == 4) h.postDelayed(this, 1200)
            }
        }
        statsRunnable = r
        h.post(r)
    }

    private fun stopStatsRefresh() {
        statsRunnable?.let { statsHandler?.removeCallbacks(it) }
        statsRunnable = null
        statsHandler = null
    }

    private fun renderStats() {
        val views = statsViews ?: return
        val st = ServerManager.lastStats
        val sb = StringBuilder()
        if (!st.alive) {
            sb.append("Server not running (pid ${st.pid ?: "-"}).\n")
            sb.append(st.note ?: "Start a model on the Model tab. Stats poll every 2 s while it runs.")
            sb.append("\n")
            val p = st.pager
            if (p != null) {
                sb.append("End-of-run pager totals (from the log, printed when the server stopped):\n")
                sb.append("  cache=${p.cacheMb ?: "?"} MB slots=${p.slots ?: "?"} policy=${p.policy ?: "?"}\n")
                sb.append("  hit rate: ${p.hitRate?.let { String.format(java.util.Locale.US, "%.3f", it) } ?: "n/a"}\n")
                sb.append("  total pager read: ${p.readBytes?.let { Core.formatBytes(it) } ?: "n/a"}\n")
            }
            sb.append("Live hit rate, read MB/token and active experts need the server running.\n")
            sb.append("The unpatched pager prints only these end-of-run totals; no live numbers are shown instead of guesses.")
            views.body.text = sb.toString()
        } else {
            sb.append("Server pid: ${st.pid}\n")
            sb.append("Generation now: ${Core.formatRate(st.genPerSecNow)} tok/s\n")
            sb.append("Generation average since poll start: ${Core.formatRate(st.genPerSecAvg)} tok/s\n")
            sb.append("Prompt now: ${Core.formatRate(st.promptPerSecNow)} tok/s\n")
            val reqText = if (st.requests > 0) st.requests.toString() else "n/a"
            sb.append("Generation tokens: ${st.genTokens} | Prompt tokens: ${st.promptTokens} | Requests: $reqText\n")
            sb.append("Context used: ${st.ctxUsed ?: "n/a"} / ${st.ctxTotal ?: "n/a"}" +
                (if (st.kvCacheUsage != null) " (KV ${String.format(java.util.Locale.US, "%.1f", st.kvCacheUsage * 100)}%%)" else "") + "\n")
            sb.append("Memory used: ${st.memUsedMb ?: "?"} MB | free/available: ${st.memFreeMb ?: "?"} MB | swap used: ${st.swapUsedMb ?: "?"} MB\n")
            sb.append("Temperature: ${st.tempC?.let { String.format(java.util.Locale.US, "%.1f C", it) } ?: "n/a"}\n")
            sb.append("Pager cache hit rate (live): ${st.pagerHitRate?.let { String.format(java.util.Locale.US, "%.3f", it) } ?: "n/a until the run ends with the current pager"}\n")
            sb.append("Pager read MB/token (live): ${st.pagerReadMbPerToken?.let { String.format(java.util.Locale.US, "%.1f", it) } ?: "n/a until the run ends with the current pager"}\n")
            sb.append("Pager hits: ${st.pagerHits ?: "n/a"} | misses: ${st.pagerMisses ?: "n/a"} | read bytes: ${st.pagerReadBytes?.let { Core.formatBytes(it) } ?: "n/a"}\n")
            sb.append("Pager end-of-run totals appear in the log after the server stops. Live pager deltas need LLAMA_EXPERT_PAGER_DEBUG=1 (the app sets it for Qwen4). With the pager-ids patch off, active experts are not reported.\n")
            st.pager?.let { p ->
                sb.append("Pager: cache=${p.cacheMb ?: "?"} MB slots=${p.slots ?: "?"} policy=${p.policy ?: "?"} workers=${p.workers ?: "?"} tensors=${p.tensors ?: "?"}\n")
            }
            st.note?.let { sb.append("Note: $it\n") }
            views.body.text = sb.toString()
        }
        val ex = StringBuilder()
        ex.append("Active experts per layer\n")
        if (st.activeExperts.isNotEmpty()) {
            ex.append(st.activeExperts.joinToString("\n"))
        } else {
            ex.append("Not reported by the current pager binary.\n")
            ex.append("Without the patch the pager logs only an end-of-run summary ([expert-pager] cache=... hit_rate=... read_bytes=...), printed after the server stops, plus periodic [pager-dbg] totals with debug on. LLAMA_EXPERT_PAGER_TRACE=file logs every routing call to a file, not live per-layer stats.\n")
            ex.append("Patch in the repo: patches/qwen4-pager-ids.patch adds env LLAMA_PAGER_IDS=1 in ggml/src/ggml-cpu/expert-pager.c. It prints one stderr line per layer per generated token:\n")
            ex.append("[pager-ids] layer=%d n=%d ids=%d,%d,...\n when LLAMA_PAGER_IDS=1 (off by default). Rebuild with the existing cmake command, then start the server with that env set. This app shows any [pager-ids] line it finds in the server log.")
        }
        views.experts.text = ex.toString()
    }

    // ---------- Updates screen ----------

    private fun buildUpdatesScreen() {
        val root = container()
        header(root, "App updates")
        val info = TextView(this)
        info.textSize = 13f
        info.text = "Source: GitHub repo ${Updater.REPO}\nRelease API: ${Updater.API_LATEST}\nAsset: the latest release APK (*.apk) asset.\nCurrent version: ${BuildConfig.VERSION_NAME} (code ${BuildConfig.VERSION_CODE})\nFlow: check release -> download APK -> check SHA256 against the GitHub asset digest when present -> Android package installer."
        root.addView(info)
        val status = TextView(this)
        status.textSize = 12f
        status.setPadding(0, dp(8), 0, dp(8))
        updateStatus = status
        root.addView(status)
        val progress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal)
        progress.max = 1000
        progress.visibility = View.GONE
        root.addView(progress)

        button(root, "Check GitHub releases") {
            status.text = "Checking ${Updater.API_LATEST} ..."
            runIo {
                val (infoRel, err) = Updater.latest()
                ui.post {
                    if (infoRel == null) {
                        status.text = err
                        latestRelease = null
                        return@post
                    }
                    latestRelease = infoRel
                    val newer = Updater.isNewer(infoRel.tag, BuildConfig.VERSION_NAME)
                    val sb = StringBuilder()
                    sb.append("Latest release: ${infoRel.tag}\n")
                    sb.append(if (newer) "Newer than installed ${BuildConfig.VERSION_NAME}.\n" else "Same or older than installed ${BuildConfig.VERSION_NAME}.\n")
                    sb.append("APK asset: ${infoRel.apkName ?: "NONE (release has no .apk asset)"}\n")
                    if (infoRel.apkSize > 0) sb.append("Size: ${Core.formatBytes(infoRel.apkSize)}\n")
                    sb.append("Tag digest: ${infoRel.apkDigest ?: "GitHub gave no digest"}\n")
                    if (infoRel.notes.isNotEmpty()) sb.append("Notes: ${infoRel.notes.take(400)}\n")
                    status.text = sb.toString()
                }
            }
        }
        button(root, "Download and verify APK") {
            val rel = latestRelease
            if (rel == null) {
                toast("Check releases first")
                return@button
            }
            if (rel.apkUrl == null) {
                toast("This release has no APK asset")
                return@button
            }
            status.text = "Downloading ${rel.apkName} ..."
            progress.visibility = View.VISIBLE
            progress.progress = 0
            runIo {
                val (file, msg) = Updater.download(this, rel) { done, total ->
                    ui.post {
                        if (total > 0) progress.progress = ((done * 1000) / total).toInt()
                        status.text = "Downloading: ${Core.formatBytes(done)} / ${Core.formatBytes(total)}"
                    }
                }
                ui.post {
                    progress.visibility = View.GONE
                    status.text = msg
                    downloadedApk = file
                }
            }
        }
        button(root, "Install downloaded APK") {
            val f = downloadedApk
            if (f == null || !f.exists()) {
                toast("Download an APK first")
                return@button
            }
            val (ok, msg) = Updater.install(this, f)
            status.text = msg
            toast(msg)
        }
    }
}


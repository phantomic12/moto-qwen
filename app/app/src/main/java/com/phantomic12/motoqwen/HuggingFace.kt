package com.phantomic12.motoqwen

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

data class HfFile(val path: String, val sizeBytes: Long, val sha256: String?)

object HuggingFace {
    private const val API = "https://huggingface.co"

    private fun getJson(url: String): Pair<Int, String> = ServerManager.httpGet(url, "", 15000)

    fun searchRepos(query: String): Pair<List<String>, String> {
        val q = java.net.URLEncoder.encode(query.trim(), "UTF-8")
        val (code, body) = getJson("$API/api/models?search=$q&limit=20&sort=downloads&direction=-1")
        if (code != 200) return emptyList<String>() to "HTTP $code: ${body.take(200)}"
        return try {
            val arr = JSONArray(body)
            val out = ArrayList<String>()
            for (i in 0 until arr.length()) {
                val id = arr.getJSONObject(i).optString("id", "")
                if (id.isNotEmpty()) out.add(id)
            }
            out to ""
        } catch (e: Exception) {
            emptyList<String>() to "Bad JSON: ${e.message}"
        }
    }

    /** List .gguf and .tarkh files in a repo (recursive), with size and LFS sha256 when available. */
    fun listGguf(repo: String): Pair<List<HfFile>, String> {
        val clean = repo.trim().trim('/')
        if (!clean.contains('/')) return emptyList<HfFile>() to "Repo must be owner/name"
        val (code, body) = getJson("$API/api/models/$clean/tree/main?recursive=true")
        if (code != 200) return emptyList<HfFile>() to "HTTP $code: ${body.take(200)}"
        return try {
            val arr = JSONArray(body)
            val out = ArrayList<HfFile>()
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                if (o.optString("type", "file") != "file") continue
                val path = o.optString("path", "")
                if (!path.endsWith(".gguf", ignoreCase = true) && !path.endsWith(".tarkh", ignoreCase = true)) continue
                val lfs = o.optJSONObject("lfs")
                val size = lfs?.optLong("size", 0L)?.takeIf { it > 0 } ?: o.optLong("size", 0L)
                val sha = lfs?.optString("oid", "")?.takeIf { it.length == 64 }
                out.add(HfFile(path, size, sha))
            }
            out.sortedBy { it.path } to ""
        } catch (e: Exception) {
            emptyList<HfFile>() to "Bad JSON: ${e.message}"
        }
    }

    fun fileUrl(repo: String, path: String): String =
        "$API/${repo.trim().trim('/')}/resolve/main/$path?download=true"

    fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { ins ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = ins.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    /**
     * Download one GGUF file into a model folder. The file streams to app cache first,
     * SHA256 is checked against Hugging Face's LFS oid when present, then root moves it
     * to the model folder.
     */
    fun download(
        context: Context,
        repo: String,
        path: String,
        expectedSha256: String?,
        destDir: String,
        onProgress: (doneBytes: Long, totalBytes: Long, shaOk: String?) -> Unit
    ): Pair<Boolean, String> {
        val name = path.substringAfterLast('/')
        val tmp = File(context.filesDir, "dl-" + name + ".part")
        val conn = URL(fileUrl(repo, path)).openConnection() as HttpURLConnection
        conn.instanceFollowRedirects = true
        conn.connectTimeout = 15000
        conn.readTimeout = 30000
        conn.setRequestProperty("User-Agent", "motoqwen-app/1.0")
        val code = conn.responseCode
        if (code != 200) {
            conn.disconnect()
            return false to "HTTP $code for $path"
        }
        val total = conn.contentLengthLong
        val md = MessageDigest.getInstance("SHA-256")
        var done = 0L
        var lastReport = 0L
        try {
            conn.inputStream.use { ins ->
                tmp.outputStream().use { outs ->
                    val buf = ByteArray(1 shl 20)
                    while (true) {
                        val n = ins.read(buf)
                        if (n <= 0) break
                        outs.write(buf, 0, n)
                        md.update(buf, 0, n)
                        done += n
                        val now = System.currentTimeMillis()
                        if (now - lastReport > 400) {
                            onProgress(done, total, null)
                            lastReport = now
                        }
                    }
                }
            }
        } catch (e: Exception) {
            tmp.delete()
            conn.disconnect()
            return false to "Download failed: ${e.message}"
        }
        conn.disconnect()
        val sha = md.digest().joinToString("") { "%02x".format(it) }
        if (!expectedSha256.isNullOrEmpty() && !sha.equals(expectedSha256, ignoreCase = true)) {
            tmp.delete()
            return false to "SHA256 mismatch: got $sha expected $expectedSha256"
        }
        val verify = if (expectedSha256.isNullOrEmpty()) "no HF sha256, computed $sha" else "sha256 ok"
        val q: (String) -> String = { Core.shellQuote(it) }
        val mv = Root.run("mkdir -p ${q(destDir)} && mv -f ${q(tmp.absolutePath)} ${q(destDir + "/" + name)} && chmod 644 ${q(destDir + "/" + name)}", 120)
        if (!mv.ok) {
            tmp.delete()
            return false to "Could not move file to $destDir: ${mv.err.take(200)}"
        }
        onProgress(done, total, verify)
        return true to "Saved ${destDir}/$name ($verify)"
    }

    fun deleteModel(path: String): ShellResult = Root.run("rm -f ${Core.shellQuote(path)}")
}

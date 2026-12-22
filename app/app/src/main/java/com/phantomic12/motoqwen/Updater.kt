package com.phantomic12.motoqwen

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.widget.Toast
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

data class ReleaseInfo(
    val tag: String,
    val htmlUrl: String,
    val notes: String,
    val apkName: String?,
    val apkUrl: String?,
    val apkSize: Long,
    val apkDigest: String?
)

object Updater {
    const val REPO = "phantomic12/moto-qwen"
    const val API_LATEST = "https://api.github.com/repos/$REPO/releases/latest"

    fun latest(): Pair<ReleaseInfo?, String> {
        val (code, body) = ServerManager.httpGet(API_LATEST, "", 15000)
        if (code == 404) return null to "No release found for $REPO (HTTP 404). Publish a release with an .apk asset."
        if (code != 200) return null to "HTTP $code: ${body.take(200)}"
        return try {
            val o = JSONObject(body)
            val tag = o.optString("tag_name", "")
            val html = o.optString("html_url", "")
            val notes = o.optString("body", "")
            val assets = o.optJSONArray("assets")
            var bestName: String? = null
            var bestUrl: String? = null
            var bestSize = 0L
            var bestDigest: String? = null
            if (assets != null) {
                for (i in 0 until assets.length()) {
                    val a = assets.getJSONObject(i)
                    val name = a.optString("name", "")
                    if (!name.endsWith(".apk", ignoreCase = true)) continue
                    val prefer = name.contains("motoqwen", ignoreCase = true) || name.contains("release", ignoreCase = true)
                    if (bestName == null || prefer) {
                        bestName = name
                        bestUrl = a.optString("browser_download_url", "")
                        bestSize = a.optLong("size", 0L)
                        val d = a.optString("digest", "")
                        bestDigest = if (d.startsWith("sha256:")) d.removePrefix("sha256:") else null
                    }
                }
            }
            val info = ReleaseInfo(tag, html, notes, bestName, bestUrl, bestSize, bestDigest)
            info to ""
        } catch (e: Exception) {
            null to "Bad JSON: ${e.message}"
        }
    }

    fun isNewer(tag: String, current: String): Boolean = Core.compareVersions(tag, current) > 0

    /** Download the APK asset to app files and verify the GitHub digest when present. */
    fun download(
        context: Context,
        release: ReleaseInfo,
        onProgress: (done: Long, total: Long) -> Unit
    ): Pair<File?, String> {
        val url = release.apkUrl ?: return null to "Release has no APK asset"
        val out = File(context.filesDir, "update.apk")
        val conn = URL(url).openConnection() as HttpURLConnection
        conn.instanceFollowRedirects = true
        conn.connectTimeout = 15000
        conn.readTimeout = 30000
        conn.setRequestProperty("User-Agent", "motoqwen-app/1.0")
        val code = conn.responseCode
        if (code != 200) {
            conn.disconnect()
            return null to "HTTP $code for ${release.apkName}"
        }
        val total = conn.contentLengthLong.takeIf { it > 0 } ?: release.apkSize
        val md = java.security.MessageDigest.getInstance("SHA-256")
        var done = 0L
        var last = 0L
        try {
            conn.inputStream.use { ins ->
                out.outputStream().use { outs ->
                    val buf = ByteArray(1 shl 16)
                    while (true) {
                        val n = ins.read(buf)
                        if (n <= 0) break
                        outs.write(buf, 0, n)
                        md.update(buf, 0, n)
                        done += n
                        val now = System.currentTimeMillis()
                        if (now - last > 300) { onProgress(done, total); last = now }
                    }
                }
            }
        } catch (e: Exception) {
            out.delete()
            conn.disconnect()
            return null to "Download failed: ${e.message}"
        }
        conn.disconnect()
        val sha = md.digest().joinToString("") { "%02x".format(it) }
        onProgress(done, total)
        if (!release.apkDigest.isNullOrEmpty()) {
            if (!sha.equals(release.apkDigest, ignoreCase = true)) {
                out.delete()
                return null to "SHA256 mismatch: got $sha, GitHub digest ${release.apkDigest}"
            }
            return out to "Downloaded ${release.apkName} (${Core.formatBytes(done)}), sha256 matches GitHub digest $sha"
        }
        return out to "Downloaded ${release.apkName} (${Core.formatBytes(done)}). GitHub gave no digest; computed sha256 $sha (not compared to a published value)."
    }

    /** Install the APK with the Android package installer. */
    fun install(context: Context, apk: File): Pair<Boolean, String> {
        return try {
            val pm = context.packageManager
            if (!pm.canRequestPackageInstalls()) {
                return false to "Allow 'Install unknown apps' for MotoQwen in Android settings, then try again."
            }
            val pi = pm.packageInstaller
            val params = PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL)
            params.setSize(apk.length())
            val sessionId = pi.createSession(params)
            pi.openSession(sessionId).use { session ->
                session.openWrite("base.apk", 0, apk.length()).use { out ->
                    apk.inputStream().use { it.copyTo(out) }
                    out.flush()
                    (out as? java.io.FileOutputStream)?.fd?.sync()
                }
                val intent = Intent(context, InstallReceiver::class.java)
                    .setAction(InstallReceiver.ACTION_RESULT)
                val pending = PendingIntent.getBroadcast(
                    context, sessionId, intent,
                    PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_MUTABLE
                )
                session.commit(pending.intentSender)
            }
            true to "Installer opened; confirm the update on screen."
        } catch (e: Exception) {
            false to "Install failed: ${e.message}"
        }
    }
}

class InstallReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val status = intent.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE)
        val msg = if (status == PackageInstaller.STATUS_SUCCESS) {
            "Update installed."
        } else {
            "Install status $status: " + (intent.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE) ?: "")
        }
        Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
    }

    companion object {
        const val ACTION_RESULT = "com.phantomic12.motoqwen.INSTALL_RESULT"
    }
}

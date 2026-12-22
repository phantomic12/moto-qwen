package com.phantomic12.motoqwen

import java.io.File
import java.util.concurrent.TimeUnit

data class ShellResult(val code: Int, val out: String, val err: String) {
    val ok: Boolean get() = code == 0
}

/** Runs commands as root through Magisk's su. */
object Root {
    fun run(cmd: String, timeoutSec: Long = 30): ShellResult {
        return try {
            val pb = ProcessBuilder("su", "-c", cmd)
            pb.redirectErrorStream(false)
            val p = pb.start()
            val out = StringBuilder()
            val err = StringBuilder()
            val tOut = Thread { p.inputStream.use { out.append(it.readBytes().toString(Charsets.UTF_8)) } }
            val tErr = Thread { p.errorStream.use { err.append(it.readBytes().toString(Charsets.UTF_8)) } }
            tOut.start(); tErr.start()
            val done = p.waitFor(timeoutSec, TimeUnit.SECONDS)
            if (!done) {
                p.destroy()
                return ShellResult(124, out.toString(), "timeout after ${timeoutSec}s")
            }
            tOut.join(2000); tErr.join(2000)
            ShellResult(p.exitValue(), out.toString(), err.toString())
        } catch (e: Exception) {
            ShellResult(-1, "", e.javaClass.simpleName + ": " + (e.message ?: ""))
        }
    }

    fun rootOk(): Boolean {
        val r = run("id")
        return r.ok && r.out.contains("uid=0")
    }
}

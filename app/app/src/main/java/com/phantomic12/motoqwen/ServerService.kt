package com.phantomic12.motoqwen

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import java.util.Locale

/** Foreground service that only runs while llama-server runs. It polls stats. */
class ServerService : Service() {
    private var worker: Thread? = null
    @Volatile private var stop = false

    override fun onCreate() {
        super.onCreate()
        val nm = getSystemService(NotificationManager::class.java)
        val ch = NotificationChannel(CHANNEL, "Local model server", NotificationManager.IMPORTANCE_LOW)
        nm.createNotificationChannel(ch)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val action = intent?.action ?: ACTION_POLL
        val prefs = getSharedPreferences("server", MODE_PRIVATE)
        val port = prefs.getInt("port", Core.DEFAULT_PORT)
        val key = prefs.getString("api_key", "") ?: ""
        if (action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        val notif = buildNotification("Serving on port $port", "Starting...")
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIF_ID, notif)
        }
        if (worker == null) {
            stop = false
            worker = Thread {
                while (!stop) {
                    val st = try {
                        ServerManager.poll(port, key)
                    } catch (e: Exception) {
                        ServerManager.lastStats = Stats(alive = false, note = e.message)
                        ServerManager.lastStats
                    }
                    val nm = getSystemService(NotificationManager::class.java)
                    if (st.alive) {
                        val txt = "pid ${st.pid} | gen ${Core.formatRate(st.genPerSecNow)} tok/s | free ${st.memFreeMb ?: "?"} MB"
                        nm.notify(NOTIF_ID, buildNotification("Serving on port $port", txt))
                        try { Thread.sleep(2000) } catch (_: InterruptedException) { break }
                    } else {
                        nm.cancel(NOTIF_ID)
                        stopSelf()
                        break
                    }
                }
            }.also { it.isDaemon = true; it.start() }
        } else if (action == ACTION_POLL) {
            // Wake the poller if it is sleeping.
            worker?.interrupt()
        }
        return START_STICKY
    }

    override fun onDestroy() {
        stop = true
        worker?.interrupt()
        worker = null
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun buildNotification(title: String, text: String): Notification {
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentTitle(title)
            .setContentText(text)
            .setContentIntent(open)
            .setOngoing(true)
            .build()
    }

    companion object {
        const val CHANNEL = "motoqwen_server"
        const val NOTIF_ID = 41
        const val ACTION_POLL = "com.phantomic12.motoqwen.POLL"
        const val ACTION_STOP = "com.phantomic12.motoqwen.STOP"
    }
}

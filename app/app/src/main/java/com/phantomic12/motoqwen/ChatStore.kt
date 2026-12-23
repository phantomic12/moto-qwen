package com.phantomic12.motoqwen

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class ChatMessage(val role: String, val text: String)

/** Saves and loads the chat transcript as a small JSON file in app storage. */
object ChatStore {
    private const val FILE_NAME = "chat-history.json"

    private fun file(context: Context): File = File(context.filesDir, FILE_NAME)

    fun save(context: Context, messages: List<ChatMessage>): Boolean {
        return try {
            val arr = JSONArray()
            for (m in messages) {
                arr.put(JSONObject().put("role", m.role).put("text", m.text))
            }
            file(context).writeText(arr.toString())
            true
        } catch (_: Exception) {
            false
        }
    }

    fun load(context: Context): List<ChatMessage> {
        val out = ArrayList<ChatMessage>()
        try {
            val f = file(context)
            if (!f.exists()) return out
            val arr = JSONArray(f.readText())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val role = o.optString("role", "user")
                val text = o.optString("text", "")
                if (text.isNotEmpty()) out.add(ChatMessage(role, text))
            }
        } catch (_: Exception) {
        }
        return out
    }

    fun clear(context: Context) {
        try {
            file(context).delete()
        } catch (_: Exception) {
        }
    }
}

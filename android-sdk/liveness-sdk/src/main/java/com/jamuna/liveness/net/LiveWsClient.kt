package com.jamuna.liveness.net

import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Client for Decision API `WS /ws/live` protocol.
 *
 * Connection is decoupled from starting a session: call [connect] as early as
 * possible (e.g. right when the liveness screen opens, in parallel with the
 * user aligning their face), then call [startSession] once the reference
 * photo is ready. If the socket is already open by then, the start payload is
 * sent immediately; if not, it's queued and sent the instant the connection
 * completes. This removes the handshake latency (TCP + TLS + WS upgrade) from
 * the critical path the user actually waits on.
 */
internal class LiveWsClient(
    private val baseUrl: String,
    private val apiKey: String,
    private val listener: Listener,
) {
    interface Listener {
        fun onReady(sessionId: String, nonce: String, earlySeconds: Double, maxSeconds: Double)
        fun onProgress(frames: Int, canFinish: Boolean, elapsedMs: Long)
        fun onStatus(message: String)
        fun onResult(json: JSONObject)
        fun onError(message: String)
    }

    private var socket: WebSocket? = null
    private val closed = AtomicBoolean(false)
    private val isOpen = AtomicBoolean(false)
    private var nonce: String? = null

    @Volatile
    private var pendingStartPayload: String? = null

    /**
     * Opens the WebSocket connection only — does not send `start` yet. Safe to
     * call as early as you like (e.g. as soon as the camera/guidance UI is
     * shown), well before a reference photo exists.
     */
    fun connect() {
        val wsUrl = toWsUrl(baseUrl) + "/ws/live?access_token=" + apiKey
        val request = Request.Builder()
            .url(wsUrl)
            .header("Authorization", "Bearer $apiKey")
            .build()

        socket = sharedClient.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                isOpen.set(true)
                // If startSession() was called before the handshake finished,
                // its payload was queued — send it now, right on connect.
                pendingStartPayload?.let { payload ->
                    pendingStartPayload = null
                    webSocket.send(payload)
                }
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                if (closed.get()) return
                val msg = try {
                    JSONObject(text)
                } catch (_: Exception) {
                    return
                }
                when (msg.optString("type")) {
                    "ready" -> {
                        nonce = msg.optString("nonce")
                        listener.onReady(
                            sessionId = msg.optString("session_id"),
                            nonce = nonce.orEmpty(),
                            earlySeconds = msg.optDouble("early_seconds", 4.0),
                            maxSeconds = msg.optDouble("max_seconds", 10.0),
                        )
                    }
                    "progress" -> listener.onProgress(
                        frames = msg.optInt("frames"),
                        canFinish = msg.optBoolean("can_finish"),
                        elapsedMs = msg.optLong("elapsed_ms"),
                    )
                    "status" -> listener.onStatus(msg.optString("message", "Checking…"))
                    "result" -> {
                        closed.set(true)
                        listener.onResult(msg)
                        closeQuietly()
                    }
                    "error" -> {
                        closed.set(true)
                        listener.onError(msg.optString("message", "Unknown error"))
                        closeQuietly()
                    }
                    "pong" -> Unit
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                if (closed.getAndSet(true)) return
                listener.onError(t.message ?: "WebSocket failure")
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                if (closed.getAndSet(true)) return
                listener.onError(reason.ifBlank { "WebSocket closed ($code)" })
            }
        })
    }

    /**
     * Sends the `start` payload for a session. If [connect] hasn't finished
     * its handshake yet, this is queued and sent automatically the instant
     * the socket opens — call this the moment the reference photo is ready,
     * regardless of whether connect() has completed.
     */
    fun startSession(
        accountNumber: String,
        photoJpegBase64: String,
        transactionAmount: Double? = null,
        transactionId: String? = null,
    ) {
        val start = JSONObject()
            .put("type", "start")
            .put("account_number", accountNumber)
            // Backward-compatible field for older API builds
            .put("account_id", accountNumber)
            .put("photo_base64", photoJpegBase64)
            .put("access_token", apiKey)
            .put("sdk_version", com.jamuna.liveness.BuildConfig.SDK_VERSION)
            .put("platform", "android")
        if (transactionAmount != null) start.put("transaction_amount", transactionAmount)
        if (!transactionId.isNullOrBlank()) start.put("transaction_id", transactionId)
        val payload = start.toString()

        val currentSocket = socket
        if (isOpen.get() && currentSocket != null) {
            currentSocket.send(payload)
        } else {
            // connect() hasn't completed (or wasn't called) yet — queue it.
            // If connect() was never called at all, call it now as a fallback
            // so startSession() alone still works (backward compatible).
            pendingStartPayload = payload
            if (socket == null) connect()
        }
    }

    /**
     * Convenience for callers that don't want to manage connect()/startSession()
     * separately — same behavior as the old API, no pre-connect benefit.
     * Prefer calling [connect] early and [startSession] once the photo is ready.
     */
    fun connectAndStart(
        accountNumber: String,
        photoJpegBase64: String,
        transactionAmount: Double? = null,
        transactionId: String? = null,
    ) {
        connect()
        startSession(accountNumber, photoJpegBase64, transactionAmount, transactionId)
    }

    fun sendFrame(jpegBase64DataUrlOrRaw: String, ts: Long = System.currentTimeMillis()) {
        val n = nonce ?: return
        val payload = JSONObject()
            .put("type", "frame")
            .put("image_base64", jpegBase64DataUrlOrRaw)
            .put("ts", ts)
            .put("nonce", n)
        socket?.send(payload.toString())
    }

    fun sendEnd() {
        val n = nonce ?: return
        val payload = JSONObject()
            .put("type", "end")
            .put("nonce", n)
        socket?.send(payload.toString())
    }

    fun closeQuietly() {
        closed.set(true)
        isOpen.set(false)
        pendingStartPayload = null
        try {
            socket?.close(1000, "done")
        } catch (_: Exception) {
        }
        socket = null
    }

    companion object {
        /**
         * Shared across all LiveWsClient instances in the process. Reusing one
         * OkHttpClient (and therefore its connection pool + TLS session cache)
         * lets a second liveness session in the same app run reuse a warm
         * connection/TLS session to the same host instead of paying the full
         * handshake cost again.
         */
        fun http(): OkHttpClient = sharedClient

        private val sharedClient: OkHttpClient by lazy {
            OkHttpClient.Builder()
                .connectTimeout(8, TimeUnit.SECONDS)
                .readTimeout(0, TimeUnit.MILLISECONDS)
                .pingInterval(20, TimeUnit.SECONDS)
                .retryOnConnectionFailure(true)
                .build()
        }

        fun toWsUrl(httpBase: String): String {
            val trimmed = httpBase.trim().trimEnd('/')
            return when {
                trimmed.startsWith("https://") -> "wss://" + trimmed.removePrefix("https://")
                trimmed.startsWith("http://") -> "ws://" + trimmed.removePrefix("http://")
                else -> trimmed
            }
        }
    }
}
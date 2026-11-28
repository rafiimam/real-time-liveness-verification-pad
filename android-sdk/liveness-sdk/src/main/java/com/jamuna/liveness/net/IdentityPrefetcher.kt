package com.jamuna.liveness.net

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject

/**
 * Prefetch NID/CBS + face templates via POST /v1/prepare-identity
 * so the live socket hits a warm cache (same idea as the web app).
 */
internal object IdentityPrefetcher {
    private val json = "application/json; charset=utf-8".toMediaType()

    fun prefetchAsync(baseUrl: String, apiKey: String, accountNumber: String) {
        val acct = accountNumber.trim()
        if (acct.isEmpty() || baseUrl.isBlank()) return
        val root = baseUrl.trim().trimEnd('/')
        val body = JSONObject().put("account_number", acct).toString()
            .toRequestBody(json)
        val request = Request.Builder()
            .url("$root/v1/prepare-identity")
            .header("Authorization", "Bearer $apiKey")
            .post(body)
            .build()
        LiveWsClient.http().newCall(request).enqueue(object : okhttp3.Callback {
            override fun onFailure(call: okhttp3.Call, e: java.io.IOException) = Unit
            override fun onResponse(call: okhttp3.Call, response: okhttp3.Response) {
                response.close()
            }
        })
    }
}

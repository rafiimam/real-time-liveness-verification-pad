import Foundation

/// Prefetch NID/CBS + face templates via `POST /v1/prepare-identity`
/// so WS `start` hits the server cache (mirrors Android `IdentityPrefetcher`).
final class IdentityPrefetcher {
    private let baseUrl: String
    private let apiKey: String
    private var started = false
    private let lock = NSLock()

    init(baseUrl: String, apiKey: String) {
        self.baseUrl = baseUrl
        self.apiKey = apiKey
    }

    /// Fire-and-forget; safe to call once per account session.
    func prefetchAsync(accountNumber: String) {
        let acct = accountNumber.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !acct.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        guard !started else { return }
        started = true

        let root = baseUrl.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: root + "/v1/prepare-identity") else { return }

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 30
        request.httpBody = try? JSONSerialization.data(withJSONObject: [
            "account_number": acct,
        ])

        URLSession.shared.dataTask(with: request) { _, _, _ in
            // Best-effort; live WS will still resolve identity on miss
        }.resume()
    }
}

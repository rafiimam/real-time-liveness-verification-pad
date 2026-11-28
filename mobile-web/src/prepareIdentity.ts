/** Prefetch NID/CBS + face templates before the live WS start. */
import { apiBaseFrom, authHeaders } from "./types";

export async function prepareIdentity(opts: {
  apiUrl: string;
  accountNumber: string;
  accessToken?: string;
  force?: boolean;
}): Promise<{ ok: boolean; prep_ms?: number; cache_hit?: boolean; error?: string }> {
  const acct = opts.accountNumber.trim();
  if (!acct) return { ok: false, error: "empty account" };
  const base = apiBaseFrom(opts.apiUrl);
  const token = opts.accessToken || localStorage.getItem("liveness_api_key") || "";
  try {
    const resp = await fetch(`${base}/v1/prepare-identity`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...authHeaders(token),
      },
      body: JSON.stringify({ account_number: acct, force: !!opts.force }),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      return { ok: false, error: text || `HTTP ${resp.status}` };
    }
    const data = (await resp.json()) as { ok?: boolean; prep_ms?: number; cache_hit?: boolean };
    return { ok: !!data.ok, prep_ms: data.prep_ms, cache_hit: data.cache_hit };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

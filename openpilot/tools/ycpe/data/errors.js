// why a download failed, in words, for the status panel: the HTTP status with what the server said (the daemon and the
// p2p service worker answer {error}, Azure's blob storage an XML <Code> and <Message>), else what that status usually
// means; fetch's TypeError as the network it is. Imported by the page and the workers.
export const HTTP_HINTS = {
  400: "bad request", 401: "not signed in, or the token expired", 403: "no access, or the signed URL expired",
  404: "not on the server (not uploaded yet?)", 410: "deleted", 416: "range past the end of the file",
  429: "rate limited", 500: "server error", 502: "bad gateway", 503: "unavailable", 504: "gateway timeout",
};

// what the body says, if it's short and says anything
async function said(resp) {
  try {
    const text = (await resp.text()).slice(0, 4000).trim();
    if (!text) return "";
    if (text.startsWith("{")) return String(JSON.parse(text).error ?? "");
    const code = text.match(/<Code>([^<]*)<\/Code>/)?.[1], msg = text.match(/<Message>([^<]*)<\/Message>/)?.[1]?.split("\n")[0];
    if (code || msg) return [code, msg].filter(Boolean).join(": ");
    return text.startsWith("<") ? "" : text.split("\n")[0].slice(0, 200);
  } catch {
    return "";
  }
}

// the Error for a response that isn't ok: {status, transient} (5xx and 429 are worth retrying)
export async function httpError(resp) {
  const why = await said(resp) || HTTP_HINTS[resp.status] || resp.statusText;
  return Object.assign(new Error(`HTTP ${resp.status}${why ? ` · ${why}` : ""}`), {status: resp.status, transient: resp.status >= 500 || resp.status === 429});
}

// any failure as a line of text
export function describeError(e) {
  if (e instanceof TypeError && /fetch|network|load failed/i.test(e.message)) return `network error: ${e.message} (offline, blocked, or the connection dropped)`;
  if (e?.name === "TimeoutError") return "timed out";
  return String(e?.message ?? e ?? "failed");
}

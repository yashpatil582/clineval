import { NextRequest, NextResponse } from "next/server";
import { rateLimit } from "@/lib/ratelimit";
import { extractClaims, judgeClaims, GroqError, LlmBudget, MAX_CLAIMS } from "@/lib/groq";

export const runtime = "nodejs";
export const maxDuration = 60;

const MAX_CHARS = 6000;

function clientIp(req: NextRequest): string {
  // Do NOT key on the LEFT-most x-forwarded-for entry: clients fully control
  // that header, so a spoofed left value would let an attacker rotate the
  // rate-limit key at will. Prefer req.ip, which Vercel/Next populate from the
  // trusted platform connection. As a fallback, use the RIGHT-most forwarded
  // entry — that one is appended by the trusted edge proxy; everything to its
  // left is attacker-supplied.
  if (req.ip) return req.ip;
  const fwd = req.headers.get("x-forwarded-for");
  if (fwd) {
    const parts = fwd.split(",").map((s) => s.trim()).filter(Boolean);
    if (parts.length > 0) return parts[parts.length - 1];
  }
  return "local";
}

export async function POST(req: NextRequest) {
  // Layer 4: per-IP rate limit.
  const rl = rateLimit(clientIp(req));
  if (!rl.ok) {
    return NextResponse.json(
      { error: `Rate limit exceeded. Try again in ${rl.retryAfter}s.` },
      { status: 429, headers: { "Retry-After": String(rl.retryAfter) } },
    );
  }

  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ error: "Request body must be JSON." }, { status: 400 });
  }

  const { transcript, note } = (body ?? {}) as { transcript?: unknown; note?: unknown };
  const t = typeof transcript === "string" ? transcript.trim() : "";
  const n = typeof note === "string" ? note.trim() : "";

  if (!t || !n) {
    return NextResponse.json(
      { error: "Both a transcript and a note are required." },
      { status: 400 },
    );
  }
  // Layer 1: input length cap.
  if (t.length > MAX_CHARS || n.length > MAX_CHARS) {
    return NextResponse.json(
      { error: `Each field is capped at ${MAX_CHARS} characters.` },
      { status: 413 },
    );
  }

  try {
    // One budget shared across both stages bounds worst-case spend to
    // MAX_GROQ_CALLS completions for THIS request, regardless of retries.
    const budget = new LlmBudget();

    // Layer 3: claim-count cap is enforced inside the prompt AND in
    // extractClaims (sliced to MAX_CLAIMS); we only report the truncation here.
    const { claims: judged, totalExtracted } = await extractClaims(n, budget);
    const truncated = totalExtracted > MAX_CLAIMS;

    const verdicts = await judgeClaims(
      t,
      judged.map((c) => c.text),
      budget,
    );

    const claims = judged.map((c, i) => ({
      section: c.section,
      text: c.text,
      verdict: verdicts[i].verdict,
      rationale: verdicts[i].rationale,
    }));

    const supported = claims.filter((c) => c.verdict === "supported").length;

    return NextResponse.json({
      claims,
      summary: {
        total_extracted: totalExtracted,
        judged: claims.length,
        truncated,
        max_claims: MAX_CLAIMS,
        supported,
        flagged: claims.length - supported,
      },
    });
  } catch (e) {
    if (e instanceof GroqError) {
      // GroqError messages are already client-safe (generic upstream message or
      // the no-key 503); raw detail was logged server-side at the throw site.
      return NextResponse.json({ error: e.message }, { status: e.status });
    }
    console.error("[api/check] unexpected error:", e);
    return NextResponse.json(
      { error: "Unexpected error while running the check." },
      { status: 500 },
    );
  }
}

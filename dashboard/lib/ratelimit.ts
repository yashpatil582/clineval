// Simple in-memory fixed-window per-IP rate limiter for the /api/check route.
//
// DELIBERATE TRADE-OFF: this map lives per serverless instance, so the limit
// leaks across instances (N instances => up to N x the limit) and resets on
// cold start. We accept that because it is NOT the real spend ceiling — the
// hard ceiling is the per-request LLM budget (MAX_GROQ_CALLS, bounded
// completions per request) plus the provider-side max_tokens and claim cap in
// lib/groq.ts. The limiter only smooths burst abuse from a single source; it is
// not relied on for cost control. Swap for Upstash if durable, exact,
// cross-instance limits are ever needed.

interface Bucket {
  count: number;
  resetAt: number;
}

const WINDOW_MS = 60_000;
const MAX_REQUESTS = 5;

const buckets = new Map<string, Bucket>();

export interface RateLimitResult {
  ok: boolean;
  retryAfter: number; // seconds
}

export function rateLimit(ip: string): RateLimitResult {
  const now = Date.now();
  const bucket = buckets.get(ip);

  if (!bucket || now >= bucket.resetAt) {
    buckets.set(ip, { count: 1, resetAt: now + WINDOW_MS });
    return { ok: true, retryAfter: 0 };
  }

  if (bucket.count >= MAX_REQUESTS) {
    return { ok: false, retryAfter: Math.ceil((bucket.resetAt - now) / 1000) };
  }

  bucket.count += 1;
  return { ok: true, retryAfter: 0 };
}

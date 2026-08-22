import { NextResponse } from "next/server";

const API_URL =
  process.env.BACKEND_API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Json = Record<string, unknown>;

async function forward(method: string, path: string, body?: unknown) {
  try {
    const response = await fetch(`${API_URL}${path}`, {
      method,
      headers: body ? { "content-type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      cache: "no-store",
    });
    const text = await response.text();
    try {
      return NextResponse.json(JSON.parse(text) as Json, { status: response.status });
    } catch {
      return NextResponse.json({ detail: text }, { status: response.status });
    }
  } catch {
    return NextResponse.json({ detail: "The backend is not reachable." }, { status: 503 });
  }
}

/** What the parser has learned so far. */
export async function GET() {
  return forward("GET", "/learned-guidance");
}

/** Teach the parser a standing convention for future briefs. */
export async function POST(request: Request) {
  const body = (await request.json()) as { lessons?: string[] };
  const lessons = (body.lessons ?? []).map((item) => String(item).trim()).filter(Boolean);
  if (lessons.length === 0) {
    return NextResponse.json({ detail: "Write at least one instruction." }, { status: 400 });
  }
  return forward("POST", "/learned-guidance", { lessons });
}

/** Withdraw a directive that turned out to be wrong. */
export async function DELETE(request: Request) {
  const match = new URL(request.url).searchParams.get("match") ?? "";
  if (match.length < 2) {
    return NextResponse.json({ detail: "Say which directive to retire." }, { status: 400 });
  }
  return forward("DELETE", `/learned-guidance?match=${encodeURIComponent(match)}`);
}

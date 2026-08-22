import { NextResponse } from "next/server";

const API_URL =
  process.env.BACKEND_API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Json = Record<string, unknown>;

/** Proxy for POST /plan/{layout_id}/refine. */
export async function POST(request: Request) {
  const body = (await request.json()) as Json & { layout_id?: string };
  const layoutId = typeof body.layout_id === "string" ? body.layout_id : "";
  if (!layoutId) {
    return NextResponse.json(
      { detail: "No plan to refine. Generate one first." },
      { status: 400 },
    );
  }

  const { layout_id: _ignored, ...rest } = body;

  let response: Response;
  try {
    response = await fetch(`${API_URL}/plan/${encodeURIComponent(layoutId)}/refine`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(rest),
      cache: "no-store",
    });
  } catch {
    return NextResponse.json(
      { detail: "The backend is not reachable. Start it and retry." },
      { status: 503 },
    );
  }

  const text = await response.text();
  try {
    return NextResponse.json(JSON.parse(text) as Json, { status: response.status });
  } catch {
    return NextResponse.json({ detail: text || "Unreadable response" }, { status: response.status });
  }
}

import { NextResponse } from "next/server";

const API_URL =
  process.env.BACKEND_API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Json = Record<string, unknown>;

function parseJson(text: string): Json {
  try {
    return JSON.parse(text) as Json;
  } catch {
    return { detail: text || "invalid_json_response" };
  }
}

export async function POST(request: Request) {
  const body = (await request.json()) as { brief?: string };
  const brief = typeof body.brief === "string" ? body.brief.trim() : "";

  if (!brief) {
    return NextResponse.json({ detail: "brief_required" }, { status: 400 });
  }

  const requirementsResponse = await fetch(`${API_URL}/requirements`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text: brief }),
    cache: "no-store",
  });

  const requirementsText = await requirementsResponse.text();
  const requirementsPayload = parseJson(requirementsText);

  if (!requirementsResponse.ok) {
    return NextResponse.json(
      {
        stage: "requirements",
        ...requirementsPayload,
      },
      { status: requirementsResponse.status },
    );
  }

  const preflightResponse = await fetch(`${API_URL}/generate/preflight`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(requirementsPayload),
    cache: "no-store",
  });

  const preflightText = await preflightResponse.text();
  const preflightPayload = parseJson(preflightText);

  return NextResponse.json(
    {
      stage: "preflight",
      requirement_spec: requirementsPayload,
      ...preflightPayload,
    },
    { status: preflightResponse.status },
  );
}

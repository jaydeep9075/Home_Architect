import { NextResponse } from "next/server";

const API_URL =
  process.env.BACKEND_API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Json = Record<string, unknown>;

/**
 * Proxy for POST /plan.
 *
 * Thin on purpose. The old parse-generate proxy ran the three-call pipeline
 * itself -- requirements, preflight, generate -- and had to reimplement the
 * backend's error taxonomy in TypeScript to describe what went wrong. The
 * backend owns that pipeline now, so all this does is forward and pass the
 * status through. The only thing it adds is the friendlier framing of a
 * knowledge-base gap, which is a UI concern rather than an API one.
 */

function parseJson(text: string): Json {
  try {
    return JSON.parse(text) as Json;
  } catch {
    return { detail: text || "The backend returned a response that could not be read." };
  }
}

const KB_FILE_BY_DOMAIN: Record<string, string> = {
  room_minimums: "knowledge-base/standards/room_minimums.yaml",
  ventilation: "knowledge-base/standards/ventilation.yaml",
  circulation: "knowledge-base/standards/circulation.yaml",
  setback: "knowledge-base/standards/setback_rules.yaml",
};

function kbGap(detail: string): Json {
  const match = detail.match(/no standard found for\s+([a-z_]+\.[a-z_]+)/i);
  const subject = match ? match[1] : null;
  const domain = subject?.split(".")[0] ?? null;

  return {
    code: "kb_transcription_required",
    title: "A rule this brief needs is not in the knowledge base yet",
    detail:
      "The plan was not generated because a standard it depends on has never been " +
      "transcribed. That is the system refusing to guess a code value rather than a bug.",
    missing_standard_subject: subject,
    kb_file: domain && domain in KB_FILE_BY_DOMAIN ? KB_FILE_BY_DOMAIN[domain] : "knowledge-base/standards/",
    actions: [
      "Open the file below and transcribe the clause value.",
      "Set `source` to a real citation and `last_verified` to today's date.",
      "Generate again.",
    ],
    backend_detail: detail,
  };
}

export async function POST(request: Request) {
  const body = (await request.json()) as Json;

  let response: Response;
  try {
    response = await fetch(`${API_URL}/plan`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    return NextResponse.json(
      { detail: "The backend is not reachable. Start it with `docker compose up` and retry." },
      { status: 503 },
    );
  }

  const payload = parseJson(await response.text());

  if (response.status === 503) {
    const detail = typeof payload.detail === "string" ? payload.detail : "";
    if (detail.includes("not been transcribed")) {
      return NextResponse.json(kbGap(detail), { status: 503 });
    }
  }

  return NextResponse.json(payload, { status: response.status });
}

import { NextResponse } from "next/server";

const API_URL =
  process.env.BACKEND_API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Json = Record<string, unknown>;

function asString(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function kbTranscriptionError(detail: string): Json {
  const match = detail.match(/no standard found for\s+([a-z_]+\.[a-z_]+)/i);
  const missingSubject = match ? match[1] : null;
  const domain = missingSubject?.split(".")[0] ?? null;

  const fileByDomain: Record<string, string> = {
    room_minimums: "knowledge-base/standards/room_minimums.yaml",
    ventilation: "knowledge-base/standards/ventilation.yaml",
    circulation: "knowledge-base/standards/circulation.yaml",
    setback: "knowledge-base/standards/setback_rules.yaml",
  };

  const kbFile = domain && domain in fileByDomain ? fileByDomain[domain] : "knowledge-base/standards/";

  return {
    code: "kb_transcription_required",
    title: "Standards Knowledge Base Is Not Authored Yet",
    message:
      "Generation is blocked because one or more required standards entries are still placeholders. This is expected until the corresponding clause values are transcribed.",
    missing_standard_subject: missingSubject,
    kb_file: kbFile,
    actions: [
      "Transcribe the missing standard value into the indicated standards YAML file.",
      "Set source to a real clause citation and fill last_verified as YYYY-MM-DD.",
      "Retry Parse + Generate after saving the authored entry.",
    ],
    backend_detail: detail,
  };
}

function kbPreflightError(payload: Json): Json {
  return {
    code: "kb_transcription_required",
    title: "Standards Knowledge Base Is Not Authored Yet",
    message:
      "Generation is blocked because one or more required standards entries are still placeholders. This is expected until those clauses are transcribed.",
    missing_standards: Array.isArray(payload.missing_standards) ? payload.missing_standards : [],
    actions: [
      "Open each listed standards YAML file and transcribe the cited clause values.",
      "Set source to a real citation and fill last_verified as YYYY-MM-DD.",
      "Run Check KB Readiness again, then Parse + Generate.",
    ],
  };
}

function parseJson(text: string): Json {
  try {
    return JSON.parse(text) as Json;
  } catch {
    return { detail: text || "invalid_json_response" };
  }
}

export async function POST(request: Request) {
  const body = (await request.json()) as { brief?: string; max_candidates?: number };
  const brief = typeof body.brief === "string" ? body.brief.trim() : "";
  const maxCandidates =
    typeof body.max_candidates === "number" && body.max_candidates >= 1 && body.max_candidates <= 5
      ? body.max_candidates
      : 3;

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

  if (!preflightResponse.ok) {
    return NextResponse.json(
      {
        stage: "preflight",
        ...preflightPayload,
      },
      { status: preflightResponse.status },
    );
  }

  if ((preflightPayload.ready as boolean | undefined) === false) {
    return NextResponse.json(
      {
        stage: "generate",
        ...kbPreflightError(preflightPayload),
      },
      { status: 503 },
    );
  }

  const generateResponse = await fetch(
    `${API_URL}/generate?max_candidates=${encodeURIComponent(String(maxCandidates))}`,
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(requirementsPayload),
      cache: "no-store",
    },
  );

  const generateText = await generateResponse.text();
  const generatePayload = parseJson(generateText);

  if (!generateResponse.ok) {
    const detail = asString((generatePayload as Json).detail);
    if (generateResponse.status === 503 && detail && detail.includes("not been transcribed")) {
      return NextResponse.json(
        {
          stage: "generate",
          ...kbTranscriptionError(detail),
        },
        { status: generateResponse.status },
      );
    }

    return NextResponse.json(
      {
        stage: "generate",
        ...generatePayload,
      },
      { status: generateResponse.status },
    );
  }

  return NextResponse.json({
    requirement_spec: requirementsPayload,
    generation: generatePayload,
  });
}

import { NextResponse } from "next/server";

const API_URL =
  process.env.BACKEND_API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type ExportFormat = "pdf" | "dxf";

function isFormat(value: unknown): value is ExportFormat {
  return value === "pdf" || value === "dxf";
}

export async function POST(request: Request) {
  const payload = (await request.json()) as {
    layout_id?: string;
    candidate_id?: number;
    project_name?: string;
    format?: string;
  };

  if (typeof payload.layout_id !== "string" || payload.layout_id.trim() === "") {
    return NextResponse.json({ detail: "layout_id_required" }, { status: 400 });
  }
  if (typeof payload.candidate_id !== "number") {
    return NextResponse.json({ detail: "candidate_id_required" }, { status: 400 });
  }
  if (!isFormat(payload.format)) {
    return NextResponse.json({ detail: "format_must_be_pdf_or_dxf" }, { status: 400 });
  }

  const projectName =
    typeof payload.project_name === "string" && payload.project_name.trim() !== ""
      ? payload.project_name.trim()
      : "GeneratedPlan";

  const response = await fetch(`${API_URL}/layouts/${payload.layout_id}/export/${payload.format}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ candidate_id: payload.candidate_id, project_name: projectName }),
    cache: "no-store",
  });

  if (!response.ok) {
    const text = await response.text();
    try {
      return NextResponse.json(JSON.parse(text), { status: response.status });
    } catch {
      return NextResponse.json({ detail: text || "export_failed" }, { status: response.status });
    }
  }

  const bytes = await response.arrayBuffer();
  return new NextResponse(bytes, {
    status: 200,
    headers: {
      "content-type": response.headers.get("content-type") ?? "application/octet-stream",
      "content-disposition": response.headers.get("content-disposition") ?? "attachment",
    },
  });
}

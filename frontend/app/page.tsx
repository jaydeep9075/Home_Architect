"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import ArchitectSheet from "./_components/ArchitectSheet";

type Json = Record<string, unknown>;

interface UiError {
  message: string;
  title?: string;
  code?: string;
  missingStandardSubject?: string;
  kbFile?: string;
  actions?: string[];
  backendDetail?: string;
  missingStandards?: Array<{ subject?: string; kb_file?: string; detail?: string }>;
}

interface Candidate {
  candidate_id: number;
  rank: number;
  objective_score: number | null;
  svg: string;
  plot_width_ft?: number;
  plot_depth_ft?: number;
  rooms?: Array<{
    room_type: string;
    width_ft: number;
    height_ft: number;
  }>;
  report: {
    vaastu_score: number;
    code_compliance_pass: boolean;
  };
  plain_language_summary: string | null;
}

interface GeneratePayload {
  layout_id: string;
  candidates: Candidate[];
}

interface ParseGenerateResponse {
  requirement_spec: Json;
  generation: GeneratePayload;
}

interface BackendStatus {
  ok: boolean;
  detail: string;
}

function downloadText(filename: string, content: string, type: string): void {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function Home() {
  const [brief, setBrief] = useState("");
  const [backend, setBackend] = useState<BackendStatus>({ ok: false, detail: "Checking backend..." });
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isPreflighting, setIsPreflighting] = useState(false);
  const [error, setError] = useState<UiError | null>(null);
  const [result, setResult] = useState<ParseGenerateResponse | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState<number | null>(null);
  const [projectName, setProjectName] = useState("GeneratedPlan");

  useEffect(() => {
    const loadStatus = async () => {
      try {
        const response = await fetch("/api/backend/health", { cache: "no-store" });
        if (!response.ok) {
          setBackend({ ok: false, detail: `Backend responded ${response.status}` });
          return;
        }
        setBackend({ ok: true, detail: "Connected to backend" });
      } catch {
        setBackend({ ok: false, detail: "Backend is not reachable" });
      }
    };
    void loadStatus();
  }, []);

  const selectedCandidate = useMemo(() => {
    if (!result || selectedCandidateId === null) {
      return null;
    }
    return result.generation.candidates.find((item) => item.candidate_id === selectedCandidateId) ?? null;
  }, [result, selectedCandidateId]);

  const onSubmit = async () => {
    const cleaned = brief.trim();
    if (!cleaned) {
      setError({ message: "Please write your requirement brief before generating." });
      return;
    }

    setIsSubmitting(true);
    setError(null);
    setResult(null);
    setSelectedCandidateId(null);

    try {
      const response = await fetch("/api/floorplan/parse-generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ brief: cleaned, max_candidates: 3 }),
      });
      const payload = (await response.json()) as Json;

      if (!response.ok) {
        const detail =
          typeof payload.detail === "string"
            ? payload.detail
            : typeof payload.message === "string"
              ? payload.message
              : "Unable to generate layout for this brief.";

        const actions = Array.isArray(payload.actions)
          ? payload.actions.filter((item): item is string => typeof item === "string")
          : undefined;
        const missingStandards = Array.isArray(payload.missing_standards)
          ? payload.missing_standards.filter(
              (item): item is { subject?: string; kb_file?: string; detail?: string } =>
                typeof item === "object" && item !== null,
            )
          : undefined;

        setError({
          message: detail,
          title: typeof payload.title === "string" ? payload.title : undefined,
          code: typeof payload.code === "string" ? payload.code : undefined,
          missingStandardSubject:
            typeof payload.missing_standard_subject === "string"
              ? payload.missing_standard_subject
              : undefined,
          kbFile: typeof payload.kb_file === "string" ? payload.kb_file : undefined,
          actions,
          backendDetail:
            typeof payload.backend_detail === "string" ? payload.backend_detail : undefined,
          missingStandards,
        });
        return;
      }

      const typed = payload as unknown as ParseGenerateResponse;
      setResult(typed);
      if (typed.generation.candidates.length > 0) {
        setSelectedCandidateId(typed.generation.candidates[0].candidate_id);
      }
    } catch {
      setError({ message: "Request failed. Please check backend connectivity and try again." });
    } finally {
      setIsSubmitting(false);
    }
  };

  const onPreflight = async () => {
    const cleaned = brief.trim();
    if (!cleaned) {
      setError({ message: "Please write your requirement brief before checking readiness." });
      return;
    }

    setIsPreflighting(true);
    setError(null);
    try {
      const response = await fetch("/api/floorplan/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ brief: cleaned }),
      });
      const payload = (await response.json()) as Json;

      if (!response.ok) {
        const detail =
          typeof payload.detail === "string"
            ? payload.detail
            : "Preflight failed before generation. Please verify parser/provider setup.";
        setError({ message: detail });
        return;
      }

      if ((payload.ready as boolean | undefined) === false) {
        const missing = Array.isArray(payload.missing_standards)
          ? payload.missing_standards.filter(
              (item): item is { subject?: string; kb_file?: string; detail?: string } =>
                typeof item === "object" && item !== null,
            )
          : [];

        setError({
          code: "kb_transcription_required",
          title: "Standards KB Readiness Check",
          message:
            "Generation would fail because required standards entries are still placeholders.",
          actions: [
            "Transcribe values for the listed subjects in their YAML files.",
            "Set source and last_verified for each authored entry.",
            "Run readiness check again before generating.",
          ],
          missingStandards: missing,
        });
        return;
      }

      setError({
        code: "kb_ready",
        title: "KB Ready For This Brief",
        message: "Required hard standards for this brief are present. You can generate now.",
      });
    } catch {
      setError({ message: "Preflight request failed. Please check backend connectivity." });
    } finally {
      setIsPreflighting(false);
    }
  };

  const exportFromBackend = async (format: "pdf" | "dxf") => {
    if (!result || selectedCandidateId === null) {
      return;
    }
    const response = await fetch("/api/floorplan/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        layout_id: result.generation.layout_id,
        candidate_id: selectedCandidateId,
        format,
        project_name: projectName.trim() || "GeneratedPlan",
      }),
    });

    if (!response.ok) {
      const payload = (await response.json()) as Json;
      const detail = typeof payload.detail === "string" ? payload.detail : `Export failed (${response.status})`;
      setError({ message: detail });
      return;
    }

    const blob = await response.blob();
    downloadBlob(
      `${projectName || "GeneratedPlan"}-candidate-${selectedCandidateId}.${format}`,
      blob,
    );
  };

  return (
    <main className="min-h-screen bg-[linear-gradient(180deg,#f5f4ef_0%,#ece9df_100%)] p-6 md:p-10">
      <div className="mx-auto flex w-full max-w-7xl flex-col gap-6">
        <section className="rounded-2xl border border-[#d9d2bf] bg-[#fffdf7] p-6 shadow-sm md:p-8">
          <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
            <div>
              <h1 className="font-display text-3xl font-bold tracking-tight text-[#272017]">Floor-plan Generator</h1>
              <p className="mt-2 max-w-3xl text-[#554a37]">
                The LLM parses requirements once. Layout geometry, validation, and scoring are deterministic Python.
              </p>
            </div>
            <div
              className={`rounded-xl border px-4 py-3 text-sm font-medium ${
                backend.ok
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : "border-amber-200 bg-amber-50 text-amber-700"
              }`}
            >
              {backend.detail}
            </div>
          </div>
          <div className="mt-5 flex flex-wrap gap-3 text-sm">
            <Link href="http://localhost:8000/docs" className="rounded-lg bg-slate-900 px-4 py-2 font-semibold text-white hover:bg-slate-800">
              Open Backend API Docs
            </Link>
            <Link href="http://localhost:8000/health" className="rounded-lg border border-slate-300 px-4 py-2 font-semibold text-slate-700 hover:bg-slate-50">
              Check Health Endpoint
            </Link>
          </div>
        </section>

        <section className="rounded-2xl border border-[#d9d2bf] bg-[#fffdf7] p-6 shadow-sm md:p-8">
          <h2 className="font-display text-2xl font-semibold text-[#272017]">Requirement Query</h2>
          <p className="mt-2 text-sm text-[#6c5f48]">Write your own brief. No default plan is shown until you generate.</p>
          <textarea
            value={brief}
            onChange={(event) => setBrief(event.target.value)}
            rows={6}
            placeholder="Example: 2 bedroom north-facing ground floor on 30x50 ft plot with kitchen near dining and one attached toilet."
            className="mt-4 w-full rounded-xl border border-[#cdbfa1] bg-[#fffcf5] p-3 text-sm text-[#32291c] outline-none ring-amber-200 transition focus:ring"
          />
          <div className="mt-4 flex items-center gap-3">
            <button
              type="button"
              onClick={onSubmit}
              disabled={isSubmitting}
              className="rounded-lg bg-sky-700 px-5 py-2.5 text-sm font-semibold text-white hover:bg-sky-600 disabled:cursor-not-allowed disabled:bg-slate-400"
            >
              {isSubmitting ? "Generating..." : "Parse + Generate"}
            </button>
            <button
              type="button"
              onClick={onPreflight}
              disabled={isPreflighting}
              className="rounded-lg border border-[#b7a88b] bg-[#fffaf0] px-5 py-2.5 text-sm font-semibold text-[#4f432f] hover:bg-[#f5eddd] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isPreflighting ? "Checking..." : "Check KB Readiness"}
            </button>
            {error ? <span className="text-sm text-rose-600">{error.message}</span> : null}
          </div>

          {error?.code === "kb_transcription_required" ? (
            <div className="mt-4 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900">
              <p className="font-semibold">{error.title ?? "Standards KB update required"}</p>
              <p className="mt-1">{error.message}</p>
              {error.missingStandardSubject ? (
                <p className="mt-2">
                  Missing subject: <span className="font-mono">{error.missingStandardSubject}</span>
                </p>
              ) : null}
              {error.kbFile ? (
                <p className="mt-1">
                  Update file: <span className="font-mono">{error.kbFile}</span>
                </p>
              ) : null}
              {error.actions && error.actions.length > 0 ? (
                <ul className="mt-2 list-disc pl-5">
                  {error.actions.map((action) => (
                    <li key={action}>{action}</li>
                  ))}
                </ul>
              ) : null}
              {error.missingStandards && error.missingStandards.length > 0 ? (
                <div className="mt-3 overflow-auto rounded-lg border border-amber-200 bg-white">
                  <table className="min-w-full text-left text-xs">
                    <thead className="bg-amber-100 text-amber-900">
                      <tr>
                        <th className="px-3 py-2">Missing Subject</th>
                        <th className="px-3 py-2">YAML File</th>
                      </tr>
                    </thead>
                    <tbody>
                      {error.missingStandards.map((item, index) => (
                        <tr key={`${item.subject ?? "subject"}-${index}`} className="border-t border-amber-100">
                          <td className="px-3 py-2 font-mono">{item.subject ?? "(unknown)"}</td>
                          <td className="px-3 py-2 font-mono">{item.kb_file ?? "knowledge-base/standards/"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          ) : null}

          {error?.code === "kb_ready" ? (
            <div className="mt-4 rounded-xl border border-emerald-300 bg-emerald-50 p-4 text-sm text-emerald-900">
              <p className="font-semibold">{error.title}</p>
              <p className="mt-1">{error.message}</p>
            </div>
          ) : null}
        </section>

        {result ? (
          <section className="grid gap-6 lg:grid-cols-[320px_1fr]">
            <aside className="rounded-2xl border border-[#d9d2bf] bg-[#fffdf7] p-5 shadow-sm">
              <h3 className="font-display text-xl font-semibold text-[#272017]">Generated Candidates</h3>
              <div className="mt-4 space-y-3">
                {result.generation.candidates.map((candidate) => {
                  const selected = selectedCandidateId === candidate.candidate_id;
                  return (
                    <button
                      type="button"
                      key={candidate.candidate_id}
                      onClick={() => setSelectedCandidateId(candidate.candidate_id)}
                      className={`w-full rounded-xl border p-3 text-left transition ${
                        selected
                          ? "border-[#0e6f72] bg-[#e7f7f7]"
                          : "border-[#d9d2bf] bg-white hover:border-[#baa98b]"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-semibold text-[#3b2f1f]">Candidate #{candidate.rank}</span>
                        <span className="text-xs text-[#6f6148]">ID {candidate.candidate_id}</span>
                      </div>
                      <p className="mt-2 text-xs text-[#5a4e3a]">
                        Vaastu {candidate.report.vaastu_score.toFixed(2)} | Code {candidate.report.code_compliance_pass ? "Pass" : "Issues"}
                      </p>
                    </button>
                  );
                })}
              </div>

              <div className="mt-5 space-y-2">
                <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">Project name</label>
                <input
                  value={projectName}
                  onChange={(event) => setProjectName(event.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2">
                <button
                  type="button"
                  onClick={() => {
                    if (!selectedCandidate) {
                      return;
                    }
                    downloadText(
                      `${projectName || "GeneratedPlan"}-candidate-${selectedCandidate.candidate_id}.svg`,
                      selectedCandidate.svg,
                      "image/svg+xml",
                    );
                  }}
                  className="rounded-lg border border-[#b7a88b] px-2 py-2 text-xs font-semibold text-[#4b3f2e] hover:bg-[#f4eee1]"
                >
                  SVG
                </button>
                <button
                  type="button"
                  onClick={() => void exportFromBackend("pdf")}
                  className="rounded-lg border border-[#b7a88b] px-2 py-2 text-xs font-semibold text-[#4b3f2e] hover:bg-[#f4eee1]"
                >
                  PDF
                </button>
                <button
                  type="button"
                  onClick={() => void exportFromBackend("dxf")}
                  className="rounded-lg border border-[#b7a88b] px-2 py-2 text-xs font-semibold text-[#4b3f2e] hover:bg-[#f4eee1]"
                >
                  DXF
                </button>
              </div>
            </aside>

            <div className="rounded-2xl border border-[#d9d2bf] bg-[#fffdf7] p-4 shadow-sm md:p-6">
              <h3 className="font-display text-xl font-semibold text-[#272017]">Generated Plan Preview</h3>
              {selectedCandidate ? (
                <>
                  <div className="mt-4 overflow-auto rounded-xl border border-[#cabd9f] bg-[#f6f0e2] p-3">
                    <ArchitectSheet
                      candidate={selectedCandidate}
                      projectName={projectName.trim() || "GeneratedPlan"}
                      candidateId={selectedCandidate.candidate_id}
                    />
                  </div>
                  {selectedCandidate.plain_language_summary ? (
                    <p className="mt-4 rounded-lg bg-[#f4eee1] p-3 text-sm text-[#5d513d]">
                      {selectedCandidate.plain_language_summary}
                    </p>
                  ) : null}
                </>
              ) : (
                <p className="mt-3 text-sm text-slate-500">No candidate selected.</p>
              )}
            </div>
          </section>
        ) : null}
      </div>
    </main>
  );
}

"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PlanSheet from "./_components/PlanSheet";
import FeedbackPanel from "./_components/FeedbackPanel";
import GuidancePanel from "./_components/GuidancePanel";
import PlanFindings from "./_components/PlanFindings";
import type { PlanResponse, UiError } from "./_components/types";

const EXAMPLE_BRIEF =
  "3BHK on a 30 x 40 ft north-facing plot. Kitchen next to the dining, a pooja room, " +
  "two attached toilets and a balcony off the living room. Small plot, so use the " +
  "space well. Follow Vaastu where it does not cost us a workable house.";

function download(filename: string, content: string, type: string): void {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function readError(payload: Record<string, unknown>, fallback: string): UiError {
  const detail =
    typeof payload.detail === "string"
      ? payload.detail
      : typeof payload.message === "string"
        ? payload.message
        : fallback;

  return {
    detail,
    title: typeof payload.title === "string" ? payload.title : undefined,
    code: typeof payload.code === "string" ? payload.code : undefined,
    kbFile: typeof payload.kb_file === "string" ? payload.kb_file : undefined,
    actions: Array.isArray(payload.actions)
      ? payload.actions.filter((item): item is string => typeof item === "string")
      : undefined,
    infeasible: payload.infeasible === true,
    timedOut: payload.timed_out === true,
    report: (payload.infeasibility_report as Record<string, unknown> | undefined) ?? undefined,
    appliedChanges: Array.isArray(payload.applied_changes)
      ? payload.applied_changes.filter((item): item is string => typeof item === "string")
      : undefined,
  };
}

export default function Home() {
  const [brief, setBrief] = useState("");
  const [projectName, setProjectName] = useState("My House");
  const [plan, setPlan] = useState<PlanResponse | null>(null);
  const [history, setHistory] = useState<PlanResponse[]>([]);
  const [busy, setBusy] = useState<"idle" | "planning" | "refining">("idle");
  const [error, setError] = useState<UiError | null>(null);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const [guidanceOpen, setGuidanceOpen] = useState(false);
  const sheetRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    void fetch("/api/backend/health", { cache: "no-store" })
      .then((response) => setBackendOk(response.ok))
      .catch(() => setBackendOk(false));
  }, []);

  const generate = useCallback(async () => {
    const text = brief.trim();
    if (!text) {
      setError({ detail: "Describe what you want built before generating." });
      return;
    }

    setBusy("planning");
    setError(null);
    setPlan(null);
    setHistory([]);

    try {
      const response = await fetch("/api/floorplan/plan", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          brief: text,
          project_name: projectName.trim() || "My House",
          max_solve_time_seconds: 45,
        }),
      });
      const payload = (await response.json()) as Record<string, unknown>;

      if (!response.ok) {
        setError(readError(payload, "The plan could not be generated."));
        return;
      }
      const typed = payload as unknown as PlanResponse;
      setPlan(typed);
      setHistory([typed]);
    } catch {
      setError({ detail: "The request failed. Check that the backend is running." });
    } finally {
      setBusy("idle");
    }
  }, [brief, projectName]);

  const refine = useCallback(
    async (feedback: string, learn: boolean) => {
      if (!plan) return;
      setBusy("refining");
      setError(null);

      try {
        const response = await fetch("/api/floorplan/refine", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            layout_id: plan.layout_id,
            feedback,
            learn,
            max_solve_time_seconds: 45,
          }),
        });
        const payload = (await response.json()) as Record<string, unknown>;

        if (!response.ok) {
          // The previous plan deliberately stays on screen. A refinement that
          // cannot be satisfied should not cost the client the plan they had.
          setError(readError(payload, "The plan could not be revised."));
          return;
        }
        const typed = payload as unknown as PlanResponse;
        setPlan(typed);
        setHistory((previous) => [...previous, typed]);
        sheetRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      } catch {
        setError({ detail: "The revision request failed. Check the backend and try again." });
      } finally {
        setBusy("idle");
      }
    },
    [plan],
  );

  const exportFile = useCallback(
    async (format: "pdf" | "dxf") => {
      if (!plan) return;
      const response = await fetch("/api/floorplan/export", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          layout_id: plan.layout_id,
          candidate_id: plan.candidate_id,
          format,
          project_name: projectName.trim() || "My House",
        }),
      });
      if (!response.ok) {
        const payload = (await response.json()) as Record<string, unknown>;
        setError(readError(payload, `The ${format.toUpperCase()} export failed.`));
        return;
      }
      downloadBlob(`${projectName.trim() || "plan"}-rev${plan.revision}.${format}`, await response.blob());
    },
    [plan, projectName],
  );

  const stats = useMemo(() => {
    if (!plan) return null;
    const built = plan.rooms.reduce((total, room) => total + room.width_ft * room.height_ft, 0);
    return {
      built,
      plot: plan.plot_width_ft * plan.plot_depth_ft,
      rooms: plan.rooms.length,
    };
  }, [plan]);

  const working = busy !== "idle";

  return (
    <main className="min-h-screen bg-[#f4f2ec] pb-24">
      <header className="border-b border-[#ded8c8] bg-[#fffdf8]">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center justify-between gap-4 px-6 py-5">
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-[#221c14]">
              Home Architect
            </h1>
            <p className="mt-1 text-sm text-[#6b5f49]">
              One brief in, one drawn and dimensioned plan out. Say what is wrong with it and it
              redraws.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setGuidanceOpen((open) => !open)}
              className="rounded-lg border border-[#c9bb9c] px-3 py-2 text-xs font-semibold text-[#4f432f] hover:bg-[#f6efe1]"
            >
              What it has learned
            </button>
            <span
              className={`rounded-full px-3 py-1.5 text-xs font-semibold ${
                backendOk === null
                  ? "bg-slate-100 text-slate-600"
                  : backendOk
                    ? "bg-emerald-50 text-emerald-700"
                    : "bg-amber-50 text-amber-700"
              }`}
            >
              {backendOk === null ? "Checking…" : backendOk ? "Engine online" : "Engine offline"}
            </span>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-[1500px] px-6 py-6">
        {guidanceOpen ? <GuidancePanel onClose={() => setGuidanceOpen(false)} /> : null}

        <section className="rounded-2xl border border-[#ded8c8] bg-[#fffdf8] p-6 shadow-sm">
          <div className="flex flex-wrap items-end gap-4">
            <label className="flex-1 min-w-[280px]">
              <span className="text-xs font-semibold uppercase tracking-wide text-[#8a7c62]">
                Your requirement
              </span>
              <textarea
                value={brief}
                onChange={(event) => setBrief(event.target.value)}
                rows={4}
                placeholder={EXAMPLE_BRIEF}
                className="mt-2 w-full rounded-xl border border-[#cdbfa1] bg-white p-3 text-sm text-[#2c241a] outline-none ring-amber-200 transition focus:ring"
              />
            </label>
            <label className="w-[200px]">
              <span className="text-xs font-semibold uppercase tracking-wide text-[#8a7c62]">
                Project name
              </span>
              <input
                value={projectName}
                onChange={(event) => setProjectName(event.target.value)}
                className="mt-2 w-full rounded-lg border border-[#cdbfa1] bg-white px-3 py-2 text-sm"
              />
            </label>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => void generate()}
              disabled={working}
              className="rounded-lg bg-[#0e6f72] px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-[#0b5f61] disabled:cursor-not-allowed disabled:bg-slate-400"
            >
              {busy === "planning" ? "Drawing your plan…" : "Generate the plan"}
            </button>
            <button
              type="button"
              onClick={() => setBrief(EXAMPLE_BRIEF)}
              disabled={working}
              className="text-xs font-semibold text-[#0e6f72] underline underline-offset-2 disabled:opacity-50"
            >
              Use the example brief
            </button>
            {busy === "planning" ? (
              <span className="text-xs text-[#8a7c62]">
                Solving the layout, scoring it and drawing the sheet — this takes a few seconds.
              </span>
            ) : null}
          </div>
        </section>

        {error ? (
          <section className="mt-5 rounded-2xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-900">
            <p className="font-semibold">
              {error.title ??
                (error.timedOut
                  ? "The search ran out of time"
                  : error.infeasible
                    ? "This brief does not fit on this plot"
                    : "Something went wrong")}
            </p>
            <p className="mt-1">{error.detail}</p>

            {error.appliedChanges && error.appliedChanges.length > 0 ? (
              <div className="mt-3">
                <p className="text-xs font-semibold uppercase tracking-wide">
                  Changes that were understood
                </p>
                <ul className="mt-1 list-disc pl-5">
                  {error.appliedChanges.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            ) : null}

            {error.kbFile ? (
              <p className="mt-2">
                File to update: <span className="font-mono text-xs">{error.kbFile}</span>
              </p>
            ) : null}

            {error.actions && error.actions.length > 0 ? (
              <ul className="mt-2 list-disc pl-5">
                {error.actions.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            ) : null}

            {error.report ? (
              <details className="mt-3">
                <summary className="cursor-pointer text-xs font-semibold">
                  What the solver reported
                </summary>
                <pre className="mt-2 overflow-auto rounded bg-white/70 p-3 text-[11px] leading-relaxed">
                  {JSON.stringify(error.report, null, 2)}
                </pre>
              </details>
            ) : null}
          </section>
        ) : null}

        {plan ? (
          <div ref={sheetRef} className="mt-6 grid gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
            <div className="space-y-5">
              <section className="rounded-2xl border border-[#ded8c8] bg-[#fffdf8] p-4 shadow-sm">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-4 text-sm">
                    <span className="rounded-full bg-[#e7f4f4] px-3 py-1 text-xs font-semibold text-[#0e6f72]">
                      Revision {plan.revision}
                    </span>
                    <span className="text-[#5c5040]">
                      Vaastu <strong>{plan.vaastu_score.toFixed(0)}/100</strong>
                    </span>
                    <span className="text-[#5c5040]">
                      Code{" "}
                      <strong className={plan.code_compliance_pass ? "text-emerald-700" : "text-amber-700"}>
                        {plan.code_compliance_pass ? "passes" : "not certified"}
                      </strong>
                    </span>
                    {stats ? (
                      <span className="text-[#5c5040]">
                        <strong>{stats.built.toFixed(0)}</strong> sq ft built ·{" "}
                        <strong>{stats.rooms}</strong> spaces
                      </span>
                    ) : null}
                    <span className="text-xs text-[#8a7c62]">
                      best of {plan.considered} layouts explored
                    </span>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        download(
                          `${projectName.trim() || "plan"}-rev${plan.revision}.svg`,
                          plan.sheet_svg,
                          "image/svg+xml",
                        )
                      }
                      className="rounded-lg border border-[#b7a88b] px-3 py-1.5 text-xs font-semibold text-[#4b3f2e] hover:bg-[#f4eee1]"
                    >
                      Download drawing (SVG)
                    </button>
                    <button
                      type="button"
                      onClick={() => void exportFile("pdf")}
                      className="rounded-lg border border-[#b7a88b] px-3 py-1.5 text-xs font-semibold text-[#4b3f2e] hover:bg-[#f4eee1]"
                    >
                      PDF
                    </button>
                    <button
                      type="button"
                      onClick={() => void exportFile("dxf")}
                      className="rounded-lg border border-[#b7a88b] px-3 py-1.5 text-xs font-semibold text-[#4b3f2e] hover:bg-[#f4eee1]"
                    >
                      DXF (CAD)
                    </button>
                  </div>
                </div>

                <PlanSheet svg={plan.sheet_svg} />
              </section>

              <PlanFindings plan={plan} />
            </div>

            <div className="space-y-5">
              <FeedbackPanel busy={busy === "refining"} onSubmit={refine} plan={plan} />

              {history.length > 1 ? (
                <section className="rounded-2xl border border-[#ded8c8] bg-[#fffdf8] p-5 shadow-sm">
                  <h3 className="text-sm font-semibold text-[#221c14]">Revisions</h3>
                  <ol className="mt-3 space-y-2 text-xs text-[#5c5040]">
                    {history.map((entry, index) => (
                      <li
                        key={`${entry.layout_id}-${index}`}
                        className={`rounded-lg border p-2.5 ${
                          entry.layout_id === plan.layout_id
                            ? "border-[#0e6f72] bg-[#e7f4f4]"
                            : "border-[#e3ddcd] bg-white"
                        }`}
                      >
                        <button
                          type="button"
                          onClick={() => setPlan(entry)}
                          className="w-full text-left"
                        >
                          <span className="font-semibold">Revision {index + 1}</span>
                          <span className="ml-2">Vaastu {entry.vaastu_score.toFixed(0)}</span>
                          {entry.applied_changes.length > 0 ? (
                            <span className="mt-1 block text-[#8a7c62]">
                              {entry.applied_changes.join("; ")}
                            </span>
                          ) : null}
                        </button>
                      </li>
                    ))}
                  </ol>
                </section>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>
    </main>
  );
}

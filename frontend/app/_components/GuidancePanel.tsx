"use client";

import { useCallback, useEffect, useState } from "react";

interface Directive {
  text: string;
  origin: string;
  evidence_count: number;
  created_at: string;
}

interface Guidance {
  corrections_seen: number;
  active: Directive[];
  retired: Array<{ text: string; reason: string }>;
}

/**
 * What the parser has learned, shown and editable.
 *
 * This exists because the alternative is a system whose reading of a brief
 * drifts over months with no way to see why. Every directive here is injected
 * into the prompt that interprets the next brief, so it has to be inspectable,
 * attributable, and removable by the person it is supposedly learning from.
 */
export default function GuidancePanel({ onClose }: { onClose: () => void }) {
  const [guidance, setGuidance] = useState<Guidance | null>(null);
  const [lesson, setLesson] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const response = await fetch("/api/floorplan/guidance", { cache: "no-store" });
      if (response.ok) setGuidance((await response.json()) as Guidance);
    } catch {
      setMessage("Could not read the learned guidance.");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const teach = async () => {
    const text = lesson.trim();
    if (!text) return;
    setBusy(true);
    setMessage(null);
    try {
      const response = await fetch("/api/floorplan/guidance", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ lessons: [text] }),
      });
      if (response.ok) {
        setGuidance((await response.json()) as Guidance);
        setLesson("");
        setMessage("Saved. Future briefs will be read with this in mind.");
      } else {
        setMessage("That could not be saved.");
      }
    } finally {
      setBusy(false);
    }
  };

  const retire = async (text: string) => {
    setBusy(true);
    try {
      const response = await fetch(
        `/api/floorplan/guidance?match=${encodeURIComponent(text.slice(0, 40))}`,
        { method: "DELETE" },
      );
      if (response.ok) {
        setGuidance((await response.json()) as Guidance);
        setMessage("Withdrawn. It will not be applied to new briefs.");
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="mb-5 rounded-2xl border border-[#0e6f72]/30 bg-[#f2f9f9] p-5 shadow-sm">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="font-display text-lg font-semibold text-[#0b4d4f]">
            What this system has learned from you
          </h3>
          <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[#3f6b6b]">
            Every correction you make is distilled into a standing note and added to the prompt that
            reads your next brief. These resolve ambiguity only — none of them can override a
            building rule, and none can supply a plot size or facing you did not state.
            {guidance ? ` ${guidance.corrections_seen} correction(s) recorded so far.` : ""}
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg px-2 py-1 text-lg leading-none text-[#3f6b6b] hover:bg-white"
          aria-label="Close"
        >
          ×
        </button>
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        <input
          value={lesson}
          onChange={(event) => setLesson(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") void teach();
          }}
          placeholder="e.g. We always work in metres — read plot sizes as metres unless it says feet."
          className="min-w-[280px] flex-1 rounded-lg border border-[#a9cdcd] bg-white px-3 py-2 text-sm"
        />
        <button
          type="button"
          onClick={() => void teach()}
          disabled={busy || lesson.trim().length === 0}
          className="rounded-lg bg-[#0e6f72] px-4 py-2 text-sm font-semibold text-white hover:bg-[#0b5f61] disabled:bg-slate-300"
        >
          Teach it
        </button>
      </div>

      {message ? <p className="mt-2 text-xs text-[#0b4d4f]">{message}</p> : null}

      {guidance && guidance.active.length > 0 ? (
        <ul className="mt-4 space-y-1.5">
          {guidance.active.map((item) => (
            <li
              key={item.text}
              className="flex items-start justify-between gap-3 rounded-lg bg-white px-3 py-2 text-xs text-[#33514f]"
            >
              <span className="leading-relaxed">
                {item.text}
                {item.evidence_count > 1 ? (
                  <span className="ml-2 rounded-full bg-[#e0efef] px-2 py-0.5 text-[10px] font-semibold text-[#0e6f72]">
                    seen {item.evidence_count}×
                  </span>
                ) : null}
              </span>
              <button
                type="button"
                onClick={() => void retire(item.text)}
                disabled={busy}
                className="shrink-0 text-[11px] font-semibold text-rose-600 hover:underline disabled:opacity-50"
              >
                Withdraw
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-4 text-xs text-[#3f6b6b]">
          Nothing learned yet. Refine a plan, or type a convention above.
        </p>
      )}

      {guidance && guidance.retired.length > 0 ? (
        <details className="mt-3">
          <summary className="cursor-pointer text-[11px] font-semibold uppercase tracking-wide text-[#3f6b6b]">
            Withdrawn ({guidance.retired.length})
          </summary>
          <ul className="mt-2 space-y-1 text-[11px] text-[#7a9494]">
            {guidance.retired.map((item, index) => (
              <li key={index} className="line-through">
                {item.text}
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </section>
  );
}

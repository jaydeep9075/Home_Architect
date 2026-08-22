"use client";

import { useState } from "react";
import type { PlanResponse } from "./types";

const SUGGESTIONS = [
  "Make the master bedroom bigger",
  "Add a study",
  "Drop the balcony",
  "Move the kitchen towards the south-east",
  "The toilets are too small",
  "I need a car porch",
];

interface Props {
  plan: PlanResponse;
  busy: boolean;
  onSubmit: (feedback: string, learn: boolean) => void | Promise<void>;
}

/**
 * Where the client says what is wrong with the plan.
 *
 * Free text, because a fixed set of controls can only express the changes
 * somebody thought of in advance, and "the kitchen and dining should not be so
 * far apart" is not one of them. The suggestion chips are a prompt for what
 * kinds of thing can be said, not the vocabulary.
 *
 * `learn` is surfaced rather than hidden because it has an effect beyond this
 * plan: it changes how future briefs are read. A setting that quietly alters
 * later behaviour should be one the person can see and switch off.
 */
export default function FeedbackPanel({ plan, busy, onSubmit }: Props) {
  const [feedback, setFeedback] = useState("");
  const [learn, setLearn] = useState(true);

  const submit = async () => {
    const text = feedback.trim();
    if (!text || busy) return;
    await onSubmit(text, learn);
    setFeedback("");
  };

  return (
    <section className="rounded-2xl border border-[#ded8c8] bg-[#fffdf8] p-5 shadow-sm">
      <h3 className="font-display text-lg font-semibold text-[#221c14]">Not quite right?</h3>
      <p className="mt-1 text-xs leading-relaxed text-[#6b5f49]">
        Say what you want changed, in your own words. The requirement is updated and the plan is
        solved again from scratch — nothing is nudged by hand, so the new drawing still holds every
        rule the first one did.
      </p>

      <textarea
        value={feedback}
        onChange={(event) => setFeedback(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) void submit();
        }}
        rows={4}
        placeholder="e.g. The second bedroom is too small, make it at least 140 sq ft. And put the pooja room next to the living room."
        disabled={busy}
        className="mt-3 w-full rounded-xl border border-[#cdbfa1] bg-white p-3 text-sm text-[#2c241a] outline-none ring-amber-200 transition focus:ring disabled:bg-slate-50"
      />

      <div className="mt-2 flex flex-wrap gap-1.5">
        {SUGGESTIONS.map((item) => (
          <button
            key={item}
            type="button"
            disabled={busy}
            onClick={() => setFeedback((current) => (current ? `${current} ${item}.` : `${item}.`))}
            className="rounded-full border border-[#ded8c8] bg-white px-2.5 py-1 text-[11px] text-[#6b5f49] transition hover:border-[#0e6f72] hover:text-[#0e6f72] disabled:opacity-50"
          >
            {item}
          </button>
        ))}
      </div>

      <label className="mt-3 flex items-start gap-2 text-xs text-[#6b5f49]">
        <input
          type="checkbox"
          checked={learn}
          onChange={(event) => setLearn(event.target.checked)}
          className="mt-0.5"
        />
        <span>
          Remember this for next time — future briefs will be read with this correction in mind.
        </span>
      </label>

      <button
        type="button"
        onClick={() => void submit()}
        disabled={busy || feedback.trim().length === 0}
        className="mt-3 w-full rounded-lg bg-[#0e6f72] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[#0b5f61] disabled:cursor-not-allowed disabled:bg-slate-300"
      >
        {busy ? "Redrawing…" : "Update the plan"}
      </button>

      {plan.applied_changes.length > 0 ? (
        <div className="mt-4 rounded-lg bg-[#eef6f6] p-3">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-[#0e6f72]">
            Last revision changed
          </p>
          <ul className="mt-1 list-disc pl-4 text-xs text-[#3f5c5c]">
            {plan.applied_changes.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {plan.unhandled_feedback.length > 0 ? (
        <div className="mt-3 rounded-lg bg-amber-50 p-3">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-amber-800">
            Could not be applied
          </p>
          <ul className="mt-1 list-disc pl-4 text-xs text-amber-900">
            {plan.unhandled_feedback.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {plan.learned.length > 0 ? (
        <div className="mt-3 rounded-lg border border-[#ded8c8] bg-white p-3">
          <p className="text-[11px] font-semibold uppercase tracking-wide text-[#8a7c62]">
            Learned from that
          </p>
          <ul className="mt-1 list-disc pl-4 text-xs text-[#6b5f49]">
            {plan.learned.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}

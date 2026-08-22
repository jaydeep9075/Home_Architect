"use client";

import type { PlanResponse } from "./types";

function title(value: string): string {
  return value.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Everything the plan is honest about: what it gave up, what Vaastu it misses
 * and what to do instead, and where its numbers came from.
 *
 * Deliberately below the drawing rather than tucked behind a tab. A generated
 * plan that reads as finished while quietly sitting outside its setbacks is the
 * failure mode worth designing against, and the way you design against it is by
 * making the caveats as easy to find as the picture.
 */
export default function PlanFindings({ plan }: { plan: PlanResponse }) {
  const hard = plan.vaastu_findings.filter((item) => item.severity === "hard");
  const minor = plan.vaastu_findings.filter((item) => item.severity !== "hard");
  const clean = plan.compromises.length === 0;

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      <section className="rounded-2xl border border-[#ded8c8] bg-[#fffdf8] p-5 shadow-sm">
        <h3 className="font-display text-lg font-semibold text-[#221c14]">
          Vaastu — {plan.vaastu_score.toFixed(0)}/100
        </h3>

        {hard.length === 0 && minor.length === 0 ? (
          <p className="mt-2 text-sm text-emerald-700">
            Every placed room sits in a zone its rule allows.
          </p>
        ) : (
          <>
            <p className="mt-1 text-xs text-[#6b5f49]">
              Zone placement is weighed against a workable house, not above it. Where the two could
              not both be had, the plan keeps the house and the remedy goes here.
            </p>

            {hard.length > 0 ? (
              <div className="mt-3">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-rose-700">
                  Significant
                </p>
                <ul className="mt-1 space-y-1 text-sm text-[#4a3f30]">
                  {hard.map((item, index) => (
                    <li key={`${item.room_type}-${index}`} className="text-[#4a3f30]">
                      <strong>{title(item.room_type)}</strong> in the {item.zone || "centre"}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {minor.length > 0 ? (
              <div className="mt-3">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-amber-700">
                  Minor
                </p>
                <ul className="mt-1 space-y-1 text-sm text-[#4a3f30]">
                  {minor.map((item, index) => (
                    <li key={`${item.room_type}-${index}`}>
                      <strong>{title(item.room_type)}</strong> in the {item.zone || "centre"}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </>
        )}

        {plan.vaastu_remedies.length > 0 ? (
          <div className="mt-4 rounded-lg bg-[#fbf4f6] p-3">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-[#8a5a68]">
              Remedies you can apply inside the house
            </p>
            <ul className="mt-2 space-y-2 text-xs leading-relaxed text-[#5a4650]">
              {plan.vaastu_remedies.map((item, index) => (
                <li key={`${item.room_type}-${index}`}>
                  <strong>{title(item.room_type)}:</strong> {item.suggestion}
                </li>
              ))}
            </ul>
          </div>
        ) : null}
      </section>

      <section className="rounded-2xl border border-[#ded8c8] bg-[#fffdf8] p-5 shadow-sm">
        <h3 className="font-display text-lg font-semibold text-[#221c14]">
          What this plan gave up
        </h3>

        {clean ? (
          <p className="mt-2 text-sm text-emerald-700">
            Nothing. Setbacks held, every room is a usable shape, and the footprint has no dead
            pockets.
          </p>
        ) : (
          <ul className="mt-2 space-y-2 text-sm leading-relaxed text-[#4a3f30]">
            {plan.compromises.map((item, index) => {
              const serious = item.includes("NO SETBACK") || item.includes("NO PROPORTION");
              return (
                <li
                  key={index}
                  className={`rounded-lg p-2.5 ${
                    serious ? "bg-rose-50 text-rose-900" : "bg-[#f6f1e6]"
                  }`}
                >
                  {item}
                </li>
              );
            })}
          </ul>
        )}

        {plan.plain_language_summary ? (
          <p className="mt-4 rounded-lg bg-[#f4eee1] p-3 text-sm leading-relaxed text-[#5d513d]">
            {plan.plain_language_summary}
          </p>
        ) : null}

        {plan.provenance_notes.length > 0 ? (
          <details className="mt-4">
            <summary className="cursor-pointer text-[11px] font-semibold uppercase tracking-wide text-[#8a7c62]">
              Where these numbers came from
            </summary>
            <ul className="mt-2 space-y-2 text-[11px] leading-relaxed text-[#7a6e58]">
              {plan.provenance_notes.map((item, index) => (
                <li key={index}>{item}</li>
              ))}
            </ul>
          </details>
        ) : null}

        <p className="mt-4 border-t border-[#e8e1d0] pt-3 text-[11px] leading-relaxed text-[#8a7c62]">
          This is a computer-generated planning drawing. Structural, plumbing and electrical design
          and municipal sanction remain with a licensed professional.
        </p>
      </section>
    </div>
  );
}

export interface RoomPlacement {
  room_type: string;
  x_ft: number;
  y_ft: number;
  width_ft: number;
  height_ft: number;
  door_positions?: Array<Record<string, unknown>>;
  window_positions?: Array<Record<string, unknown>>;
}

export interface VaastuFinding {
  room_type: string;
  zone: string;
  severity: string;
  points_lost?: number | null;
}

export interface VaastuRemedy {
  room_type: string;
  severity: string;
  suggestion: string;
}

export interface PlanResponse {
  layout_id: string;
  candidate_id: number;
  revision: number;
  requirement_spec: Record<string, unknown>;

  sheet_svg: string;
  plan_svg: string;
  rooms: RoomPlacement[];
  plot_width_ft: number;
  plot_depth_ft: number;
  envelope: Record<string, unknown> | null;

  vaastu_score: number;
  vaastu_findings: VaastuFinding[];
  vaastu_remedies: VaastuRemedy[];
  code_compliance_pass: boolean;

  quality_tier: string | null;
  /** Everything the plan gave up to exist. Empty means nothing was compromised. */
  compromises: string[];
  provenance_notes: string[];
  considered: number;

  plain_language_summary: string | null;
  summary_unavailable_reason: string | null;
  applied_changes: string[];
  unhandled_feedback: string[];
  learned: string[];
}

export interface UiError {
  detail: string;
  title?: string;
  code?: string;
  kbFile?: string;
  actions?: string[];
  /** True when no layout satisfies the brief, as opposed to a transport failure. */
  infeasible?: boolean;
  /** True when the search ran out of time — the brief may be fine. */
  timedOut?: boolean;
  report?: Record<string, unknown>;
  appliedChanges?: string[];
}

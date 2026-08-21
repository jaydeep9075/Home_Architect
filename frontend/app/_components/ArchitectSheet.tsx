"use client";

interface RoomPlacement {
  room_type: string;
  width_ft: number;
  height_ft: number;
}

interface CandidateLike {
  svg: string;
  rooms?: RoomPlacement[];
  plot_width_ft?: number;
  plot_depth_ft?: number;
}

interface ArchitectSheetProps {
  candidate: CandidateLike;
  projectName: string;
  candidateId: number;
}

function titleCase(value: string): string {
  return value
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(" ");
}

function roomAreaSqft(room: RoomPlacement): number {
  return room.width_ft * room.height_ft;
}

export default function ArchitectSheet({ candidate, projectName, candidateId }: ArchitectSheetProps) {
  const rooms = Array.isArray(candidate.rooms) ? candidate.rooms : [];
  const totalArea = rooms.reduce((acc, room) => acc + roomAreaSqft(room), 0);
  const stamp = new Date().toLocaleDateString();

  return (
    <div className="architect-shell">
      <div className="architect-canvas">
        <div className="architect-dimension-top">
          Plot Width {candidate.plot_width_ft ? `${candidate.plot_width_ft.toFixed(1)}'` : "--"}
        </div>
        <div className="architect-dimension-right">
          Plot Depth {candidate.plot_depth_ft ? `${candidate.plot_depth_ft.toFixed(1)}'` : "--"}
        </div>

        <div className="architect-svg-stage">
          <div className="architect-svg-wrap" dangerouslySetInnerHTML={{ __html: candidate.svg }} />
        </div>

        <div className="architect-title-block">
          <div className="architect-title-main">PROPOSED G.F. PLAN</div>
          <div className="architect-title-meta">
            <span>{projectName || "GeneratedPlan"}</span>
            <span>Candidate {candidateId}</span>
            <span>{stamp}</span>
          </div>
        </div>
      </div>

      <aside className="architect-annotation">
        <h4>Annotation Panel</h4>
        <div className="architect-meta-grid">
          <div>
            <label>Rooms</label>
            <strong>{rooms.length}</strong>
          </div>
          <div>
            <label>Built Area</label>
            <strong>{totalArea.toFixed(1)} sqft</strong>
          </div>
          <div>
            <label>Lineweight</label>
            <strong>Monoline + Bold Wall</strong>
          </div>
          <div>
            <label>Scale</label>
            <strong>NTS</strong>
          </div>
        </div>

        <div className="architect-room-table">
          <div className="architect-room-header">
            <span>Room</span>
            <span>Size</span>
            <span>Area</span>
          </div>
          {rooms.slice(0, 12).map((room, idx) => (
            <div className="architect-room-row" key={`${room.room_type}-${idx}`}>
              <span>{titleCase(room.room_type)}</span>
              <span>{room.width_ft.toFixed(1)} ft x {room.height_ft.toFixed(1)} ft</span>
              <span>{roomAreaSqft(room).toFixed(1)}</span>
            </div>
          ))}
        </div>
      </aside>
    </div>
  );
}

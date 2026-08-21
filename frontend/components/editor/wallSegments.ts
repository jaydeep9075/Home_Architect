import type { RoomPlacement, WallSegment } from "./types";

const EPS = 1e-6;

interface RawSegment {
  orientation: "H" | "V";
  coord_ft: number;
  start_ft: number;
  end_ft: number;
}

function overlap(startA: number, endA: number, startB: number, endB: number): [number, number] | null {
  const start = Math.max(startA, startB);
  const end = Math.min(endA, endB);
  return end - start > EPS ? [start, end] : null;
}

export function deriveWallSegments(rooms: RoomPlacement[]): WallSegment[] {
  const internals: RawSegment[] = [];

  for (let i = 0; i < rooms.length; i += 1) {
    for (let j = i + 1; j < rooms.length; j += 1) {
      const a = rooms[i];
      const b = rooms[j];

      const aX2 = a.x_ft + a.width_ft;
      const aY2 = a.y_ft + a.height_ft;
      const bX2 = b.x_ft + b.width_ft;
      const bY2 = b.y_ft + b.height_ft;

      if (Math.abs(aX2 - b.x_ft) < EPS || Math.abs(bX2 - a.x_ft) < EPS) {
        const x = Math.abs(aX2 - b.x_ft) < EPS ? aX2 : a.x_ft;
        const o = overlap(a.y_ft, aY2, b.y_ft, bY2);
        if (o) {
          internals.push({ orientation: "V", coord_ft: x, start_ft: o[0], end_ft: o[1] });
        }
      }

      if (Math.abs(aY2 - b.y_ft) < EPS || Math.abs(bY2 - a.y_ft) < EPS) {
        const y = Math.abs(aY2 - b.y_ft) < EPS ? aY2 : a.y_ft;
        const o = overlap(a.x_ft, aX2, b.x_ft, bX2);
        if (o) {
          internals.push({ orientation: "H", coord_ft: y, start_ft: o[0], end_ft: o[1] });
        }
      }
    }
  }

  const external: RawSegment[] = [];
  for (const room of rooms) {
    const x1 = room.x_ft;
    const y1 = room.y_ft;
    const x2 = room.x_ft + room.width_ft;
    const y2 = room.y_ft + room.height_ft;

    external.push({ orientation: "H", coord_ft: y1, start_ft: x1, end_ft: x2 });
    external.push({ orientation: "H", coord_ft: y2, start_ft: x1, end_ft: x2 });
    external.push({ orientation: "V", coord_ft: x1, start_ft: y1, end_ft: y2 });
    external.push({ orientation: "V", coord_ft: x2, start_ft: y1, end_ft: y2 });
  }

  const internalKeys = new Set(
    internals.map((seg) => `${seg.orientation}:${seg.coord_ft}:${seg.start_ft}:${seg.end_ft}`),
  );
  const filteredExternal = external.filter(
    (seg) => !internalKeys.has(`${seg.orientation}:${seg.coord_ft}:${seg.start_ft}:${seg.end_ft}`),
  );

  return [
    ...internals.map(toWall("internal")),
    ...filteredExternal.map(toWall("external")),
  ];
}

function toWall(wallType: "external" | "internal") {
  return (segment: RawSegment): WallSegment => {
    if (segment.orientation === "H") {
      return {
        x1_ft: segment.start_ft,
        y1_ft: segment.coord_ft,
        x2_ft: segment.end_ft,
        y2_ft: segment.coord_ft,
        wallType,
      };
    }
    return {
      x1_ft: segment.coord_ft,
      y1_ft: segment.start_ft,
      x2_ft: segment.coord_ft,
      y2_ft: segment.end_ft,
      wallType,
    };
  };
}

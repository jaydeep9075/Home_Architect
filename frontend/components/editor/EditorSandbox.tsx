"use client";

import dynamic from "next/dynamic";
import { useMemo, useState } from "react";

import type { LayoutData, MinAreaByRoomType } from "./types";

const PlanCanvas = dynamic(() => import("./PlanCanvas"), {
  ssr: false,
  loading: () => (
    <div className="rounded-lg border border-slate-200 bg-white p-6 text-sm text-slate-500">
      Loading canvas...
    </div>
  ),
});

const DEMO_LAYOUT: LayoutData = {
  plot_width_ft: 35,
  plot_depth_ft: 55,
  rooms: [
    { room_type: "master_bedroom", x_ft: 0, y_ft: 0, width_ft: 15, height_ft: 14, rotation_deg: 0 },
    { room_type: "bedroom", x_ft: 0, y_ft: 14, width_ft: 15, height_ft: 14, rotation_deg: 0 },
    { room_type: "toilet", x_ft: 0, y_ft: 28, width_ft: 15, height_ft: 4.5, rotation_deg: 0 },
    { room_type: "pooja_room", x_ft: 0, y_ft: 32.5, width_ft: 15, height_ft: 4, rotation_deg: 0 },
    { room_type: "living_room", x_ft: 0, y_ft: 36.5, width_ft: 15, height_ft: 18.5, rotation_deg: 0 },
    { room_type: "corridor", x_ft: 15, y_ft: 5, width_ft: 5, height_ft: 45, rotation_deg: 0 },
    { room_type: "kitchen", x_ft: 20, y_ft: 0, width_ft: 15, height_ft: 12, rotation_deg: 0 },
    { room_type: "toilet", x_ft: 20, y_ft: 12, width_ft: 15, height_ft: 5, rotation_deg: 0 },
    { room_type: "bedroom", x_ft: 20, y_ft: 17, width_ft: 15, height_ft: 20, rotation_deg: 0 },
  ],
};

const MIN_AREA_BY_ROOM: MinAreaByRoomType = {
  master_bedroom: 96.9,
  bedroom: 70,
  kitchen: 48.4,
  living_room: 96.9,
  toilet: 19.4,
  pooja_room: 16.1,
  corridor: 32.3,
};

export default function EditorSandbox() {
  const [layout, setLayout] = useState<LayoutData>(DEMO_LAYOUT);
  const [lastEditAt, setLastEditAt] = useState<string>("Never");

  const totalArea = useMemo(
    () => layout.rooms.reduce((sum, room) => sum + room.width_ft * room.height_ft, 0),
    [layout.rooms],
  );

  return (
    <div className="grid gap-5 lg:grid-cols-[1fr_320px]">
      <div className="overflow-auto rounded-xl border border-slate-200 bg-slate-50 p-3">
        <PlanCanvas
          initialLayout={layout}
          minAreaByRoomType={MIN_AREA_BY_ROOM}
          onEditComplete={(updatedLayout) => {
            setLayout(updatedLayout);
            setLastEditAt(new Date().toLocaleTimeString());
          }}
        />
      </div>

      <aside className="rounded-xl border border-slate-200 bg-white p-4">
        <h3 className="text-base font-semibold text-slate-900">Session Snapshot</h3>
        <dl className="mt-3 space-y-2 text-sm">
          <div className="flex items-center justify-between">
            <dt className="text-slate-500">Rooms</dt>
            <dd className="font-semibold text-slate-800">{layout.rooms.length}</dd>
          </div>
          <div className="flex items-center justify-between">
            <dt className="text-slate-500">Planned Area</dt>
            <dd className="font-semibold text-slate-800">{totalArea.toFixed(1)} sqft</dd>
          </div>
          <div className="flex items-center justify-between">
            <dt className="text-slate-500">Plot</dt>
            <dd className="font-semibold text-slate-800">
              {layout.plot_width_ft} x {layout.plot_depth_ft} ft
            </dd>
          </div>
          <div className="flex items-center justify-between">
            <dt className="text-slate-500">Last Edit</dt>
            <dd className="font-semibold text-slate-800">{lastEditAt}</dd>
          </div>
        </dl>
        <p className="mt-4 text-xs leading-relaxed text-slate-500">
          Drag rooms to reposition them. Use corner handles to resize while respecting minimum area
          checks per room type.
        </p>
      </aside>
    </div>
  );
}

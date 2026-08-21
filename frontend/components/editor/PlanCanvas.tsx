/**
 * PlanCanvas — Konva stage that draws a generated layout and hosts all
 * direct-manipulation editing (select, drag, resize rooms; move openings).
 */
"use client";

import { useMemo, useRef, useState } from "react";
import type Konva from "konva";
import { Group, Layer, Line, Rect, Stage, Text, Transformer } from "react-konva";

import type { LayoutData, MinAreaByRoomType, RoomPlacement } from "./types";
import { deriveWallSegments } from "./wallSegments";

const PX_PER_FT = 10;
const GRID_STEP_FT = 0.25;
const WALL_STROKE_EXTERNAL = "#1f2937";
const WALL_STROKE_INTERNAL = "#4b5563";

export interface PlanCanvasProps {
  initialLayout: LayoutData;
  minAreaByRoomType: MinAreaByRoomType;
  onEditComplete: (updatedLayout: LayoutData) => void;
}

interface WarningState {
  roomType: string;
  message: string;
  x_ft: number;
  y_ft: number;
}

function ftToPx(valueFt: number): number {
  return valueFt * PX_PER_FT;
}

function pxToFt(valuePx: number): number {
  return valuePx / PX_PER_FT;
}

function snapToGridFt(valueFt: number): number {
  return Math.round(valueFt / GRID_STEP_FT) * GRID_STEP_FT;
}

function roomAreaSqft(room: Pick<RoomPlacement, "width_ft" | "height_ft">): number {
  return room.width_ft * room.height_ft;
}

function formatDims(room: Pick<RoomPlacement, "width_ft" | "height_ft">): string {
  return `${room.width_ft.toFixed(2)}ft x ${room.height_ft.toFixed(2)}ft`;
}

export default function PlanCanvas({
  initialLayout,
  minAreaByRoomType,
  onEditComplete,
}: PlanCanvasProps) {
  const [rooms, setRooms] = useState<RoomPlacement[]>(initialLayout.rooms);
  const [selectedRoom, setSelectedRoom] = useState<number | null>(null);
  const [warning, setWarning] = useState<WarningState | null>(null);

  const roomRefs = useRef<Array<Konva.Rect | null>>([]);
  const transformerRef = useRef<Konva.Transformer | null>(null);

  const stageWidth = ftToPx(initialLayout.plot_width_ft);
  const stageHeight = ftToPx(initialLayout.plot_depth_ft);

  const walls = useMemo(() => deriveWallSegments(rooms), [rooms]);

  const updatedLayout = (updatedRooms: RoomPlacement[]): LayoutData => ({
    ...initialLayout,
    rooms: updatedRooms,
  });

  const commitRooms = (nextRooms: RoomPlacement[]) => {
    setRooms(nextRooms);
    onEditComplete(updatedLayout(nextRooms));
  };

  const bindTransformer = (index: number | null) => {
    if (index === null || !transformerRef.current) {
      return;
    }
    const node = roomRefs.current[index];
    if (!node) {
      return;
    }
    transformerRef.current.nodes([node]);
    transformerRef.current.getLayer()?.batchDraw();
  };

  return (
    <div className="relative inline-block border border-neutral-300 bg-white p-3" data-testid="plan-canvas">
      <Stage width={stageWidth} height={stageHeight}>
        <Layer>
          {walls.map((wall, index) => (
            <Line
              key={`${wall.x1_ft}:${wall.y1_ft}:${wall.x2_ft}:${wall.y2_ft}:${index}`}
              points={[
                ftToPx(wall.x1_ft),
                stageHeight - ftToPx(wall.y1_ft),
                ftToPx(wall.x2_ft),
                stageHeight - ftToPx(wall.y2_ft),
              ]}
              stroke={wall.wallType === "external" ? WALL_STROKE_EXTERNAL : WALL_STROKE_INTERNAL}
              strokeWidth={wall.wallType === "external" ? 3 : 2}
            />
          ))}

          {rooms.map((room, index) => (
            <Group key={`${room.room_type}-${index}`}>
              <Rect
                name={`room-${index}`}
                data-testid={`room-rect-${index}`}
                x={ftToPx(room.x_ft)}
                y={stageHeight - ftToPx(room.y_ft + room.height_ft)}
                width={ftToPx(room.width_ft)}
                height={ftToPx(room.height_ft)}
                fill="#e0f2fe"
                stroke={selectedRoom === index ? "#0c4a6e" : "#0369a1"}
                strokeWidth={selectedRoom === index ? 2 : 1}
                draggable
                ref={(node) => {
                  roomRefs.current[index] = node;
                  if (selectedRoom === index) {
                    bindTransformer(index);
                  }
                }}
                dragBoundFunc={(pos) => {
                  const snappedXFt = snapToGridFt(pxToFt(pos.x));
                  const snappedTopYFt = snapToGridFt(
                    initialLayout.plot_depth_ft - pxToFt(pos.y) - room.height_ft,
                  );
                  return {
                    x: ftToPx(snappedXFt),
                    y: stageHeight - ftToPx(snappedTopYFt + room.height_ft),
                  };
                }}
                onClick={() => {
                  setSelectedRoom(index);
                  bindTransformer(index);
                }}
                onDragEnd={(event) => {
                  const node = event.target;
                  const snappedXFt = snapToGridFt(pxToFt(node.x()));
                  const snappedTopYFt = snapToGridFt(
                    initialLayout.plot_depth_ft - pxToFt(node.y()) - room.height_ft,
                  );
                  const nextRoom: RoomPlacement = {
                    ...room,
                    x_ft: snappedXFt,
                    y_ft: snappedTopYFt,
                  };
                  const nextRooms = rooms.map((item, roomIndex) =>
                    roomIndex === index ? nextRoom : item,
                  );
                  setWarning(null);
                  commitRooms(nextRooms);
                }}
                onTransformEnd={(event) => {
                  const node = event.target;
                  const scaleX = node.scaleX();
                  const scaleY = node.scaleY();
                  node.scaleX(1);
                  node.scaleY(1);

                  const nextWidthFt = snapToGridFt(pxToFt(Math.max(1, node.width() * scaleX)));
                  const nextHeightFt = snapToGridFt(pxToFt(Math.max(1, node.height() * scaleY)));
                  const nextRoom: RoomPlacement = {
                    ...room,
                    width_ft: nextWidthFt,
                    height_ft: nextHeightFt,
                  };

                  const minArea = minAreaByRoomType[room.room_type];
                  const area = roomAreaSqft(nextRoom);
                  if (typeof minArea === "number" && area < minArea) {
                    setWarning({
                      roomType: room.room_type,
                      message: `Below minimum ${room.room_type} area - ${minArea} sqft required`,
                      x_ft: room.x_ft,
                      y_ft: room.y_ft + room.height_ft,
                    });
                    return;
                  }

                  const nextRooms = rooms.map((item, roomIndex) =>
                    roomIndex === index ? nextRoom : item,
                  );
                  setWarning(null);
                  commitRooms(nextRooms);
                }}
              />
              <Text
                x={ftToPx(room.x_ft) + 4}
                y={stageHeight - ftToPx(room.y_ft + room.height_ft) + 4}
                fontSize={12}
                fill="#0f172a"
                text={`${room.room_type}\n${formatDims(room)}`}
              />
            </Group>
          ))}
          <Transformer
            ref={transformerRef}
            rotateEnabled={false}
            enabledAnchors={["top-left", "top-right", "bottom-left", "bottom-right"]}
            boundBoxFunc={(oldBox, newBox) => {
              if (newBox.width < 10 || newBox.height < 10) {
                return oldBox;
              }
              return newBox;
            }}
          />
        </Layer>
      </Stage>

      {warning ? (
        <div
          className="pointer-events-none absolute rounded bg-amber-100 px-2 py-1 text-xs text-amber-800"
          data-testid="resize-warning"
          style={{
            left: `${ftToPx(warning.x_ft) + 18}px`,
            top: `${stageHeight - ftToPx(warning.y_ft) - 10}px`,
          }}
        >
          {warning.message}
        </div>
      ) : null}
    </div>
  );
}
